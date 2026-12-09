from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from types import MethodType, SimpleNamespace
from typing import Any

import torch
import torch.nn.functional as F
from huggingface_hub import snapshot_download
from PIL import Image
from scipy.stats import spearmanr
from torch.utils.data import DataLoader, Subset
from torchvision import transforms
from transformers import CLIPModel, CLIPProcessor


def _summary(values: list[float]) -> dict[str, float]:
    tensor = torch.tensor(values, dtype=torch.float64)
    quantiles = torch.quantile(tensor, torch.tensor([0.05, 0.25, 0.5, 0.75, 0.95], dtype=torch.float64))
    return {
        "mean": float(tensor.mean().item()),
        "std": float(tensor.std(unbiased=False).item()),
        "min": float(tensor.min().item()),
        "p05": float(quantiles[0].item()),
        "p25": float(quantiles[1].item()),
        "p50": float(quantiles[2].item()),
        "p75": float(quantiles[3].item()),
        "p95": float(quantiles[4].item()),
        "max": float(tensor.max().item()),
    }


def _load_entries(path: Path) -> list[dict[str, Any]]:
    return torch.load(path, map_location="cpu", weights_only=False)["entries"]


def _effective_text(entry: dict[str, Any]) -> str:
    return " ".join(entry["tokens"])


def _clip_download(repo_root: Path, model_id: str) -> Path:
    local_dir = repo_root / "data/.hf" / model_id.replace("/", "__")
    required_files = [
        "config.json",
        "model.safetensors",
        "preprocessor_config.json",
        "tokenizer.json",
        "tokenizer_config.json",
        "vocab.json",
        "merges.txt",
        "special_tokens_map.json",
    ]
    weight_path = local_dir / "model.safetensors"
    if all((local_dir / name).exists() for name in required_files) and weight_path.stat().st_size == 605157884:
        return local_dir
    return Path(
        snapshot_download(
            repo_id=model_id,
            local_dir=local_dir,
            max_workers=1,
            allow_patterns=[
                "config.json",
                "model.safetensors",
                "preprocessor_config.json",
                "tokenizer.json",
                "tokenizer_config.json",
                "vocab.json",
                "merges.txt",
                "special_tokens_map.json",
            ],
        )
    )


def _compute_rel_clip(
    repo_root: Path,
    entries: list[dict[str, Any]],
    model_id: str,
    batch_size: int,
) -> tuple[dict[str, float], dict[str, float | None], dict[str, Any]]:
    local_dir = _clip_download(repo_root, model_id)
    model = CLIPModel.from_pretrained(str(local_dir), local_files_only=True, use_safetensors=True).eval()
    processor = CLIPProcessor.from_pretrained(str(local_dir), local_files_only=True)
    image_root = repo_root / "data/NER_data/twitter2015_images"

    rel_clip: dict[str, float | None] = {}
    values: list[float] = []
    missing = 0
    damaged = 0
    start = time.perf_counter()
    batch_images: list[Image.Image] = []
    batch_texts: list[str] = []
    batch_ids: list[str] = []

    def flush() -> None:
        nonlocal batch_images, batch_texts, batch_ids
        if not batch_ids:
            return
        inputs = processor(
            text=batch_texts,
            images=batch_images,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=77,
        )
        with torch.no_grad():
            image_features = model.get_image_features(pixel_values=inputs["pixel_values"])
            text_features = model.get_text_features(
                input_ids=inputs["input_ids"],
                attention_mask=inputs["attention_mask"],
            )
            image_features = F.normalize(image_features, dim=-1)
            text_features = F.normalize(text_features, dim=-1)
            sims = (image_features * text_features).sum(dim=-1).cpu().tolist()
        for sample_id, sim in zip(batch_ids, sims):
            value = float(sim)
            rel_clip[sample_id] = value
            values.append(value)
        batch_images = []
        batch_texts = []
        batch_ids = []

    for entry in entries:
        image_path = image_root / entry["img_id"]
        if not image_path.exists():
            missing += 1
            rel_clip[entry["id"]] = None
            continue
        try:
            image = Image.open(image_path).convert("RGB")
        except Exception:
            damaged += 1
            rel_clip[entry["id"]] = None
            continue
        batch_images.append(image)
        batch_texts.append(_effective_text(entry))
        batch_ids.append(entry["id"])
        if len(batch_ids) >= batch_size:
            flush()
    flush()

    safetensors_path = local_dir / "model.safetensors"
    meta = {
        "model_id": model_id,
        "local_dir": str(local_dir),
        "weight_file": str(safetensors_path),
        "weight_bytes": safetensors_path.stat().st_size,
        "missing_images": missing,
        "damaged_images": damaged,
        "elapsed_seconds": time.perf_counter() - start,
    }
    return _summary(values), rel_clip, meta


def _build_hvpnet(repo_root: Path, checkpoint: Path, bert_path: Path) -> tuple[Any, Any]:
    hvpnet_root = repo_root / "HVPNeT"
    sys.path.insert(0, str(hvpnet_root))
    from models.bert_model import HMNeTNERModel
    from processor.dataset import MMPNERDataset, MMPNERProcessor

    data_path = {
        "dev": str(repo_root / "data/NER_data/twitter2015/valid.txt"),
        "dev_auximgs": str(repo_root / "data/NER_data/twitter2015/twitter2015_val_dict.pth"),
    }
    transform = transforms.Compose(
        [
            transforms.Resize(256),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )
    processor = MMPNERProcessor(data_path, str(bert_path))
    dataset = MMPNERDataset(
        processor=processor,
        transform=transform,
        img_path=str(repo_root / "data/NER_data/twitter2015_images"),
        aux_img_path={"dev": str(repo_root / "data/NER_data/twitter2015_aux_images/val/crops")},
        max_seq=80,
        sample_ratio=1.0,
        mode="dev",
        ignore_idx=0,
    )
    args = SimpleNamespace(bert_name=str(bert_path), use_prompt=True, prompt_dim=800, prompt_len=4, device="cpu")
    label_mapping = processor.get_label_mapping()
    model = HMNeTNERModel(list(label_mapping.keys()), args)
    model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=False))
    model.eval()
    return model, dataset


def _fold_path(path: list[int], first_positions: list[int]) -> list[str]:
    id_to_label = {
        0: "PAD",
        1: "O",
        2: "B-MISC",
        3: "I-MISC",
        4: "B-PER",
        5: "I-PER",
        6: "B-ORG",
        7: "I-ORG",
        8: "B-LOC",
        9: "I-LOC",
        10: "X",
        11: "[CLS]",
        12: "[SEP]",
    }
    labels = []
    for pos in first_positions:
        label = id_to_label[path[pos]]
        if label in {"X", "[CLS]", "[SEP]", "PAD"}:
            label = "O"
        labels.append(label)
    return labels


def _compute_rel_gate(
    repo_root: Path,
    entries: list[dict[str, Any]],
    checkpoint: Path,
    bert_path: Path,
    batch_size: int,
) -> tuple[dict[str, float], dict[str, float], dict[str, Any]]:
    model, dataset = _build_hvpnet(repo_root, checkpoint, bert_path)
    subset = Subset(dataset, list(range(len(entries))))
    dataloader = DataLoader(subset, batch_size=batch_size, shuffle=False, num_workers=0)
    rel_gate: dict[str, float] = {}
    concentration: dict[str, float] = {}
    examples = []
    top1_diff_count = 0
    start_total = time.perf_counter()
    offset = 0

    def run_with_capture(
        batch: tuple[Any, ...],
        capture_gate: bool,
    ) -> tuple[torch.Tensor, list[list[int]], torch.Tensor, torch.Tensor | None]:
        captured: list[torch.Tensor] = []
        gate_logits: dict[int, list[torch.Tensor]] = {idx: [] for idx in range(len(model.gates))}

        def fc_hook(_module: torch.nn.Module, _inputs: tuple[torch.Tensor, ...], output: torch.Tensor) -> None:
            captured.append(output.detach().cpu())

        def make_gate_hook(layer_idx: int):
            def gate_hook(_module: torch.nn.Module, _inputs: tuple[torch.Tensor, ...], output: torch.Tensor) -> None:
                gate_logits[layer_idx].append(output.detach().cpu())
            return gate_hook

        hooks = [model.fc.register_forward_hook(fc_hook)]
        hooks.extend(gate.register_forward_hook(make_gate_hook(idx)) for idx, gate in enumerate(model.gates))
        input_ids, token_type_ids, attention_mask, labels, images, aux_imgs = batch
        with torch.no_grad():
            output = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                token_type_ids=token_type_ids,
                labels=labels,
                images=images,
                aux_imgs=aux_imgs,
            )
        for hook in hooks:
            hook.remove()
        main_gate_max = []
        gate_conc = None
        if capture_gate:
            for idx in range(len(model.gates)):
                logits = gate_logits[idx][0]
                gate = F.softmax(F.leaky_relu(logits), dim=-1)
                main_gate_max.append(gate.max(dim=-1).values)
            gate_conc = torch.stack(main_gate_max, dim=0).mean(dim=0)
        return captured[-1], output.logits, attention_mask.detach().cpu(), gate_conc

    original_get_visual_prompt = model.get_visual_prompt

    def zero_get_visual_prompt(self: Any, images: torch.Tensor, aux_imgs: torch.Tensor) -> list[tuple[torch.Tensor, torch.Tensor]]:
        bsz = images.size(0)
        zero = torch.zeros((bsz, 12, 16, 64), dtype=images.dtype, device=images.device)
        return [(zero, zero.clone()) for _ in range(12)]

    for batch in dataloader:
        batch = tuple(item.cpu() if isinstance(item, torch.Tensor) else item for item in batch)
        with_emissions, with_paths, attention_mask, gate_conc = run_with_capture(batch, capture_gate=True)
        model.get_visual_prompt = MethodType(zero_get_visual_prompt, model)
        no_emissions, no_paths, _no_mask, _no_gate = run_with_capture(batch, capture_gate=False)
        model.get_visual_prompt = original_get_visual_prompt
        if gate_conc is None:
            raise RuntimeError("Expected gate concentration from the normal image forward pass.")

        for row in range(with_emissions.size(0)):
            entry = entries[offset + row]
            first_positions = entry["first_subtoken_positions"]
            if first_positions:
                diff = with_emissions[row, first_positions, :] - no_emissions[row, first_positions, :]
                value = float(torch.linalg.vector_norm(diff, ord=2, dim=-1).mean().item())
            else:
                value = 0.0
            rel_gate[entry["id"]] = value
            concentration[entry["id"]] = float(gate_conc[row].item())
            with_folded = _fold_path(with_paths[row], first_positions)
            zero_folded = _fold_path(no_paths[row], first_positions)
            if with_folded != zero_folded:
                top1_diff_count += 1
            if len(examples) < 2:
                examples.append(
                    {
                        "id": entry["id"],
                        "tokens": entry["tokens"],
                        "with_img_top1": with_folded,
                        "zero_img_top1": zero_folded,
                    }
                )
        offset += with_emissions.size(0)

    meta = {
        "elapsed_seconds": time.perf_counter() - start_total,
        "examples": examples,
        "top1_diff_count": top1_diff_count,
    }
    return rel_gate, concentration, meta


def _bins(name: str, values_by_id: dict[str, float | None]) -> dict[str, Any]:
    values = sorted(v for v in values_by_id.values() if v is not None)
    tensor = torch.tensor(values, dtype=torch.float64)
    q33 = float(torch.quantile(tensor, 1 / 3).item())
    q50 = float(torch.quantile(tensor, 0.5).item())
    q67 = float(torch.quantile(tensor, 2 / 3).item())

    def count2() -> dict[str, int]:
        return {
            "low": sum(1 for v in values if v <= q50),
            "high": sum(1 for v in values if v > q50),
        }

    def count3() -> dict[str, int]:
        return {
            "low": sum(1 for v in values if v <= q33),
            "mid": sum(1 for v in values if q33 < v <= q67),
            "high": sum(1 for v in values if v > q67),
        }

    return {
        "name": name,
        "n": len(values),
        "two_bins": {"q50": q50, "counts": count2()},
        "three_bins": {"q33": q33, "q67": q67, "counts": count3()},
    }


def _write_outputs(
    repo_root: Path,
    entries: list[dict[str, Any]],
    rel_clip: dict[str, float | None],
    rel_gate: dict[str, float],
    concentration: dict[str, float],
) -> tuple[Path, Path]:
    rel_path = repo_root / "cache/rel_hvpnet_t15_dev.jsonl"
    with rel_path.open("w", encoding="utf-8") as f:
        for entry in entries:
            row = {
                "id": entry["id"],
                "img_id": entry["img_id"],
                "rel_clip": rel_clip.get(entry["id"]),
                "rel_gate": rel_gate.get(entry["id"]),
                "gate_concentration": concentration.get(entry["id"]),
            }
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    bins = {"rel_clip": _bins("rel_clip", rel_clip), "rel_gate": _bins("rel_gate", rel_gate)}
    bins_path = repo_root / "cache/rel_bins_t15_dev.json"
    bins_path.write_text(json.dumps(bins, ensure_ascii=False, indent=2), encoding="utf-8")
    return rel_path, bins_path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo-root", default="/home/jyx/yixiao/UQ")
    parser.add_argument("--emissions-cache", default="cache/emissions_hvpnet_t15_dev.pt")
    parser.add_argument("--checkpoint", default="data/ckpt/hvpnet_t15/best_model.pth")
    parser.add_argument("--bert-path", default="data/.hf/bert-base-uncased")
    parser.add_argument("--clip-model-id", default="laion/CLIP-ViT-B-32-laion2B-s34B-b79K")
    parser.add_argument("--clip-batch-size", type=int, default=16)
    parser.add_argument("--gate-batch-size", type=int, default=8)
    args = parser.parse_args()

    repo_root = Path(args.repo_root).resolve()
    entries = _load_entries((repo_root / args.emissions_cache).resolve())
    clip_stats, rel_clip, clip_meta = _compute_rel_clip(repo_root, entries, args.clip_model_id, args.clip_batch_size)
    rel_gate, concentration, gate_meta = _compute_rel_gate(
        repo_root,
        entries,
        (repo_root / args.checkpoint).resolve(),
        (repo_root / args.bert_path).resolve(),
        args.gate_batch_size,
    )
    rel_path, bins_path = _write_outputs(repo_root, entries, rel_clip, rel_gate, concentration)

    common_ids = [entry["id"] for entry in entries if rel_clip.get(entry["id"]) is not None]
    clip_values = [rel_clip[sample_id] for sample_id in common_ids]
    gate_values = [rel_gate[sample_id] for sample_id in common_ids]
    rho, pvalue = spearmanr(clip_values, gate_values)
    gate_stats = _summary(list(rel_gate.values()))
    concentration_stats = _summary(list(concentration.values()))
    ids = [entry["id"] for entry in entries]
    rel_ids = set(rel_clip) | set(rel_gate)
    missing_rel = sorted(set(ids) - rel_ids)
    extra_rel = sorted(rel_ids - set(ids))

    print("clip_meta=" + json.dumps(clip_meta, ensure_ascii=False))
    print("clip_stats=" + json.dumps(clip_stats, ensure_ascii=False))
    print("gate_stats=" + json.dumps(gate_stats, ensure_ascii=False))
    print("gate_concentration_stats=" + json.dumps(concentration_stats, ensure_ascii=False))
    print("gate_examples=" + json.dumps(gate_meta["examples"], ensure_ascii=False))
    print(f"gate_top1_diff_count={gate_meta['top1_diff_count']}")
    print(f"gate_elapsed_seconds={gate_meta['elapsed_seconds']:.3f}")
    print(f"spearman_rel_clip_rel_gate={float(rho):.8f}")
    print(f"spearman_pvalue={float(pvalue):.8g}")
    print(f"missing_rel_ids={missing_rel}")
    print(f"extra_rel_ids={extra_rel}")
    print(f"rel_path={rel_path}")
    print(f"bins_path={bins_path}")
    sorted_non_null = sorted(
        (entry for entry in entries if rel_clip.get(entry["id"]) is not None),
        key=lambda item: rel_clip[item["id"]],
    )
    samples = [sorted_non_null[0], sorted_non_null[len(sorted_non_null) // 2], sorted_non_null[-1]]
    for item in samples:
        sample_id = item["id"]
        print(
            "sample="
            + json.dumps(
                {
                    "id": sample_id,
                    "tokens": item["tokens"],
                    "img_id": item["img_id"],
                    "rel_clip": rel_clip[sample_id],
                    "rel_gate": rel_gate[sample_id],
                    "gate_concentration": concentration[sample_id],
                },
                ensure_ascii=False,
            )
        )


if __name__ == "__main__":
    main()
