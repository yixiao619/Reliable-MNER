from __future__ import annotations

import argparse
import json
import math
import sys
import time
from collections import Counter
from pathlib import Path
from types import MethodType, SimpleNamespace
from typing import Any

import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Subset
from torchvision import transforms
from transformers import CLIPModel, CLIPProcessor

try:
    from cp.decode import topk_viterbi
    from cp.entities import extract_entities
except ModuleNotFoundError:
    from decode import topk_viterbi
    from entities import extract_entities


ID_TO_LABEL = {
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
CONTENT_IDS = [1, 2, 3, 4, 5, 6, 7, 8, 9]
ENTITY_TYPES = ["PER", "LOC", "ORG", "MISC"]
SPLIT_TO_FILE = {"train": "train.txt", "dev": "valid.txt", "test": "test.txt"}
SPLIT_TO_AUX = {"train": "train", "dev": "val", "test": "test"}


def _summary(values: list[float]) -> dict[str, float | None]:
    if not values:
        return {key: None for key in ["mean", "std", "min", "p05", "p25", "p50", "p75", "p95", "max"]}
    tensor = torch.tensor(values, dtype=torch.float64)
    qs = torch.quantile(tensor, torch.tensor([0.05, 0.25, 0.5, 0.75, 0.95], dtype=torch.float64))
    return {
        "mean": float(tensor.mean().item()),
        "std": float(tensor.std(unbiased=False).item()),
        "min": float(tensor.min().item()),
        "p05": float(qs[0].item()),
        "p25": float(qs[1].item()),
        "p50": float(qs[2].item()),
        "p75": float(qs[3].item()),
        "p95": float(qs[4].item()),
        "max": float(tensor.max().item()),
    }


def _strict_iob2_legal(labels: list[str]) -> bool:
    prev_type: str | None = None
    for label in labels:
        if label == "O":
            prev_type = None
        elif label.startswith("B-"):
            prev_type = label[2:]
        elif label.startswith("I-"):
            cur_type = label[2:]
            if prev_type != cur_type:
                return False
        else:
            return False
    return True


def _effective_word_alignment(
    words: list[str],
    gold: list[str],
    tokenizer: Any,
    max_seq: int,
) -> tuple[list[str], list[str], list[int], list[list[int]]]:
    tokens: list[str] = []
    labels: list[str] = []
    first_positions: list[int] = []
    subword_positions: list[list[int]] = []
    cursor = 1
    used = 0
    budget = max_seq - 2
    for word, label in zip(words, gold):
        pieces = tokenizer.tokenize(word)
        if not pieces:
            continue
        if used >= budget:
            break
        retained = min(len(pieces), budget - used)
        positions = list(range(cursor, cursor + retained))
        tokens.append(word)
        labels.append(label)
        first_positions.append(cursor)
        subword_positions.append(positions)
        cursor += retained
        used += retained
        if retained < len(pieces):
            break
    return tokens, labels, first_positions, subword_positions


def _allowed_mask(entry: dict[str, Any], emissions: torch.Tensor) -> torch.Tensor:
    mask = torch.zeros_like(emissions, dtype=torch.bool)
    valid_len = emissions.size(0)
    mask[0, 11] = True
    mask[valid_len - 1, 12] = True
    for pos in entry["first_subtoken_positions"]:
        mask[pos, CONTENT_IDS] = True
    for positions in entry["subword_positions"]:
        for pos in positions[1:]:
            mask[pos, 10] = True
    return mask


def _fold_path(path: list[int], first_positions: list[int]) -> list[str]:
    return [ID_TO_LABEL[path[pos]] for pos in first_positions]


def _topk_word_distribution(
    emissions: torch.Tensor,
    crf: dict[str, torch.Tensor],
    entry: dict[str, Any],
    k: int,
) -> list[dict[str, Any]]:
    top_paths = topk_viterbi(
        emissions,
        crf["start_transitions"],
        crf["end_transitions"],
        crf["transitions"],
        k,
        allowed_mask=_allowed_mask(entry, emissions),
    )
    scores = torch.tensor([score for _path, score in top_paths], dtype=torch.float64)
    probs = torch.exp(scores - torch.logsumexp(scores, dim=0))
    out = []
    seen: set[tuple[str, ...]] = set()
    for (path, score), prob in zip(top_paths, probs.tolist()):
        seq = tuple(_fold_path(path, entry["first_subtoken_positions"]))
        if seq in seen:
            continue
        seen.add(seq)
        out.append({"seq": list(seq), "logp": float(score), "p": float(prob)})
    return out


def _gold_rank(gold: list[str], topk: list[dict[str, Any]]) -> int:
    for idx, item in enumerate(topk, start=1):
        if item["seq"] == gold:
            return idx
    return -1


def _entity_reach(gold_entities: list[tuple[int, int, str]], topk: list[dict[str, Any]]) -> tuple[int, Counter[str]]:
    candidate_entities: set[tuple[int, int, str]] = set()
    for item in topk:
        candidate_entities.update(extract_entities(item["seq"]))
    hit_by_type: Counter[str] = Counter()
    hits = 0
    for ent in gold_entities:
        if ent in candidate_entities:
            hits += 1
            hit_by_type[ent[2]] += 1
    return hits, hit_by_type


def _kl_on_shared(text_topk: list[dict[str, Any]], mm_topk: list[dict[str, Any]]) -> tuple[float, float, float, int]:
    text = {tuple(item["seq"]): item for item in text_topk}
    mm = {tuple(item["seq"]): item for item in mm_topk}
    shared = sorted(set(text) & set(mm))
    if not shared:
        return float("nan"), 0.0, 0.0, 0
    text_mass = sum(text[key]["p"] for key in shared)
    mm_mass = sum(mm[key]["p"] for key in shared)
    text_scores = torch.tensor([text[key]["logp"] for key in shared], dtype=torch.float64)
    mm_scores = torch.tensor([mm[key]["logp"] for key in shared], dtype=torch.float64)
    text_log_probs = text_scores - torch.logsumexp(text_scores, dim=0)
    mm_log_probs = mm_scores - torch.logsumexp(mm_scores, dim=0)
    text_probs = torch.exp(text_log_probs)
    kl = torch.sum(text_probs * (text_log_probs - mm_log_probs)).item()
    return kl, text_mass, mm_mass, len(shared)


def _validate_topk(topk: list[dict[str, Any]], gold: list[str], gold_rank: int) -> bool:
    probs = [item["p"] for item in topk]
    monotonic = all(left >= right for left, right in zip(probs, probs[1:]))
    prob_sum = sum(probs)
    expected_rank = _gold_rank(gold, topk)
    return monotonic and 0.99 <= prob_sum <= 1.01 and expected_rank == gold_rank


def _build_components(
    repo_root: Path,
    checkpoint: Path,
    bert_path: Path,
    data_name: str,
    data_root_name: str,
    image_root_name: str,
    aux_root_name: str,
    device: str,
    max_seq: int,
) -> tuple[Any, Any, dict[str, Any]]:
    hvpnet_root = repo_root / "HVPNeT"
    sys.path.insert(0, str(hvpnet_root))
    from models.bert_model import HMNeTNERModel
    from processor.dataset import MMPNERDataset, MMPNERProcessor

    data_root = repo_root / "data/NER_data" / data_root_name
    data_path: dict[str, str] = {}
    for split, filename in SPLIT_TO_FILE.items():
        data_path[split] = str(data_root / filename)
        aux_split = SPLIT_TO_AUX[split] if split == "dev" else split
        data_path[f"{split}_auximgs"] = str(data_root / f"{data_name}_{aux_split}_dict.pth")
    data_path["dev_auximgs"] = str(data_root / f"{data_name}_val_dict.pth")

    transform = transforms.Compose(
        [
            transforms.Resize(256),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )
    processor = MMPNERProcessor(data_path, str(bert_path))
    label_mapping = processor.get_label_mapping()
    args = SimpleNamespace(bert_name=str(bert_path), use_prompt=True, prompt_dim=800, prompt_len=4, device=device)
    model = HMNeTNERModel(list(label_mapping.keys()), args)
    model.load_state_dict(torch.load(checkpoint, map_location=device, weights_only=False))
    model.to(device)
    model.eval()

    def make_dataset(split: str) -> Any:
        return MMPNERDataset(
            processor=processor,
            transform=transform,
            img_path=str(repo_root / "data/NER_data" / image_root_name),
            aux_img_path={
                "train": str(repo_root / "data/NER_data" / aux_root_name / "train/crops"),
                "dev": str(repo_root / "data/NER_data" / aux_root_name / "val/crops"),
                "test": str(repo_root / "data/NER_data" / aux_root_name / "test/crops"),
            },
            max_seq=max_seq,
            sample_ratio=1.0,
            mode=split,
            ignore_idx=0,
        )

    return model, processor, {split: make_dataset(split) for split in SPLIT_TO_FILE}


def _run_forward_pair(model: Any, batch: tuple[Any, ...]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    captured: list[torch.Tensor] = []
    gate_logits: dict[int, list[torch.Tensor]] = {idx: [] for idx in range(len(model.gates))}

    def fc_hook(_module: torch.nn.Module, _inputs: tuple[torch.Tensor, ...], output: torch.Tensor) -> None:
        captured.append(output.detach().cpu())

    def make_gate_hook(layer_idx: int) -> Any:
        def gate_hook(_module: torch.nn.Module, _inputs: tuple[torch.Tensor, ...], output: torch.Tensor) -> None:
            gate_logits[layer_idx].append(output.detach().cpu())
        return gate_hook

    device = next(model.parameters()).device
    input_ids, token_type_ids, attention_mask, labels, images, aux_imgs = (
        item.to(device) if isinstance(item, torch.Tensor) else item for item in batch
    )
    fc_handle = model.fc.register_forward_hook(fc_hook)
    gate_handles = [gate.register_forward_hook(make_gate_hook(idx)) for idx, gate in enumerate(model.gates)]
    with torch.no_grad():
        model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids,
            labels=labels,
            images=images,
            aux_imgs=aux_imgs,
        )
    for handle in gate_handles:
        handle.remove()
    mm_emissions = captured[-1]
    gate_max = []
    for idx in range(len(model.gates)):
        gate = F.softmax(F.leaky_relu(gate_logits[idx][0]), dim=-1)
        gate_max.append(gate.max(dim=-1).values)
    gate_concentration = torch.stack(gate_max, dim=0).mean(dim=0)

    original_get_visual_prompt = model.get_visual_prompt

    def zero_get_visual_prompt(self: Any, images_arg: torch.Tensor, aux_imgs_arg: torch.Tensor) -> list[tuple[torch.Tensor, torch.Tensor]]:
        bsz = images_arg.size(0)
        zero = torch.zeros((bsz, 12, 16, 64), dtype=images_arg.dtype, device=images_arg.device)
        return [(zero, zero.clone()) for _ in range(12)]

    model.get_visual_prompt = MethodType(zero_get_visual_prompt, model)
    with torch.no_grad():
        model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids,
            labels=labels,
            images=images,
            aux_imgs=aux_imgs,
        )
    model.get_visual_prompt = original_get_visual_prompt
    fc_handle.remove()
    text_emissions = captured[-1]
    return mm_emissions, text_emissions, attention_mask.detach().cpu(), gate_concentration


def _load_dev_rel(repo_root: Path) -> dict[str, float | None]:
    rel_path = repo_root / "cache/rel_hvpnet_t15_dev.jsonl"
    if not rel_path.exists():
        return {}
    rel = {}
    for line in rel_path.read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        rel[row["id"]] = row["rel_clip"]
    return rel


def _load_clip(repo_root: Path, model_id: str) -> tuple[CLIPModel, CLIPProcessor, Path]:
    local_dir = repo_root / "data/.hf" / model_id.replace("/", "__")
    model = CLIPModel.from_pretrained(str(local_dir), local_files_only=True, use_safetensors=True).eval()
    processor = CLIPProcessor.from_pretrained(str(local_dir), local_files_only=True)
    return model, processor, local_dir / "model.safetensors"


def _compute_rel_clip(
    repo_root: Path,
    image_root_name: str,
    split: str,
    entries: list[dict[str, Any]],
    clip_model: CLIPModel | None,
    clip_processor: CLIPProcessor | None,
    batch_size: int,
    dev_rel: dict[str, float | None],
) -> tuple[dict[str, float | None], dict[str, int], float]:
    if clip_model is None or clip_processor is None:
        return {entry["id"]: None for entry in entries}, {"missing": 0, "damaged": 0}, 0.0
    if split == "dev" and dev_rel:
        return {entry["id"]: dev_rel.get(entry["id"]) for entry in entries}, {"missing": 0, "damaged": 0}, 0.0

    image_root = repo_root / "data/NER_data" / image_root_name
    rel: dict[str, float | None] = {}
    counts = {"missing": 0, "damaged": 0}
    batch_images: list[Image.Image] = []
    batch_texts: list[str] = []
    batch_ids: list[str] = []
    start = time.perf_counter()

    def flush() -> None:
        nonlocal batch_images, batch_texts, batch_ids
        if not batch_ids:
            return
        inputs = clip_processor(
            text=batch_texts,
            images=batch_images,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=77,
        )
        with torch.no_grad():
            image_features = F.normalize(clip_model.get_image_features(pixel_values=inputs["pixel_values"]), dim=-1)
            text_features = F.normalize(
                clip_model.get_text_features(input_ids=inputs["input_ids"], attention_mask=inputs["attention_mask"]),
                dim=-1,
            )
        sims = (image_features * text_features).sum(dim=-1).cpu().tolist()
        for sample_id, sim in zip(batch_ids, sims):
            rel[sample_id] = float(sim)
        batch_images = []
        batch_texts = []
        batch_ids = []

    for entry in entries:
        image_path = image_root / entry["img_id"]
        if not image_path.exists():
            counts["missing"] += 1
            rel[entry["id"]] = None
            continue
        try:
            image = Image.open(image_path).convert("RGB")
        except Exception:
            counts["damaged"] += 1
            rel[entry["id"]] = None
            continue
        batch_images.append(image)
        batch_texts.append(" ".join(entry["tokens"]))
        batch_ids.append(entry["id"])
        if len(batch_ids) >= batch_size:
            flush()
    flush()
    return rel, counts, time.perf_counter() - start


def _make_emission_payload(
    split: str,
    entries: list[dict[str, Any]],
    crf: dict[str, torch.Tensor],
    kind: str,
    max_seq: int,
    dataset_name: str,
    backbone_name: str,
) -> dict[str, Any]:
    payload_entries = []
    for entry in entries:
        payload_entries.append(
            {
                key: value
                for key, value in entry.items()
                if key
                in {
                    "id",
                    "dataset",
                    "split",
                    "backbone",
                    "tokens",
                    "gold",
                    "len",
                    "img_id",
                    "valid_len",
                    "first_subtoken_positions",
                    "subword_positions",
                    "emissions",
                }
            }
        )
    return {
        "meta": {
            "dataset": dataset_name,
            "split": split,
            "backbone": backbone_name,
            "distribution": kind,
            "max_seq": max_seq,
            "num_tags": len(ID_TO_LABEL),
            "count": len(entries),
        },
        "crf": crf,
        "entries": payload_entries,
    }


def _process_split(
    repo_root: Path,
    split: str,
    model: Any,
    processor: Any,
    dataset: Any,
    crf: dict[str, torch.Tensor],
    args: argparse.Namespace,
    rel_clip: dict[str, float | None],
    image_counts: dict[str, int],
    rel_clip_seconds: float,
) -> dict[str, Any]:
    limit = len(dataset) if args.limit is None else min(args.limit, len(dataset))
    dataloader = DataLoader(Subset(dataset, list(range(limit))), batch_size=args.batch_size, shuffle=False, num_workers=0)
    mm_entries: list[dict[str, Any]] = []
    text_entries: list[dict[str, Any]] = []
    rows: list[dict[str, Any]] = []
    stats: dict[str, Any] = {
        "split": split,
        "count": limit,
        "clip_seconds": rel_clip_seconds,
        "forward_seconds": 0.0,
        "decode_seconds": 0.0,
        "image_counts": image_counts,
        "v_delta_values": [],
        "v_kl_values": [],
        "shared_text_mass": [],
        "shared_mm_mass": [],
        "shared_count": [],
        "top1_changed": 0,
        "entity_top1_changed": 0,
        "seq_hits_mm": 0,
        "seq_hits_text": 0,
        "entity_total_all": 0,
        "entity_hits_mm_all": 0,
        "entity_hits_text_all": 0,
        "entity_totals": Counter(),
        "entity_hits_mm": Counter(),
        "entity_hits_text": Counter(),
        "strict_iob2_violations": 0,
        "lengths": [],
        "entity_counts": Counter(),
        "class_counts": Counter(),
        "validation_bad": 0,
        "emission_diff_examples": [],
        "sample_records": [],
    }
    start_forward = time.perf_counter()
    offset = 0
    for batch in dataloader:
        batch = tuple(item for item in batch)
        mm_batch, text_batch, attention_mask, gate_conc = _run_forward_pair(model, batch)
        for row_idx in range(mm_batch.size(0)):
            sample_idx = offset + row_idx
            valid_len = int(attention_mask[row_idx].sum().item())
            tokens, gold, first_positions, subword_positions = _effective_word_alignment(
                dataset.data_dict["words"][sample_idx],
                dataset.data_dict["targets"][sample_idx],
                processor.tokenizer,
                args.max_seq,
            )
            base = {
                "id": f"{args.dataset_name}_{split}_{sample_idx}",
                "dataset": args.dataset_name,
                "split": split,
                "backbone": args.backbone_name,
                "tokens": tokens,
                "gold": gold,
                "len": len(tokens),
                "img_id": dataset.data_dict["imgs"][sample_idx],
                "valid_len": valid_len,
                "first_subtoken_positions": first_positions,
                "subword_positions": subword_positions,
            }
            mm_emissions = mm_batch[row_idx, :valid_len, :].contiguous()
            text_emissions = text_batch[row_idx, :valid_len, :].contiguous()
            if first_positions:
                diff = mm_emissions[first_positions, :] - text_emissions[first_positions, :]
                v_delta = float(torch.linalg.vector_norm(diff, ord=2, dim=-1).mean().item())
            else:
                v_delta = 0.0
            if len(stats["emission_diff_examples"]) < 2:
                stats["emission_diff_examples"].append({"id": base["id"], "v_delta": v_delta})
            stats["v_delta_values"].append(v_delta)
            base["v_delta"] = v_delta
            base["gate_concentration"] = float(gate_conc[row_idx].item())
            mm_entries.append({**base, "emissions": mm_emissions})
            text_entries.append({**base, "emissions": text_emissions})
        offset += mm_batch.size(0)
    stats["forward_seconds"] = time.perf_counter() - start_forward

    start_decode = time.perf_counter()
    for mm_entry, text_entry in zip(mm_entries, text_entries):
        topk_mm = _topk_word_distribution(mm_entry["emissions"], crf, mm_entry, args.k)
        topk_text = _topk_word_distribution(text_entry["emissions"], crf, text_entry, args.k)
        gold = mm_entry["gold"]
        gold_rank_mm = _gold_rank(gold, topk_mm)
        gold_rank_text = _gold_rank(gold, topk_text)
        gold_entities = extract_entities(gold)
        top1_mm_entities = set(extract_entities(topk_mm[0]["seq"]))
        top1_text_entities = set(extract_entities(topk_text[0]["seq"]))
        kl, text_mass, mm_mass, shared_count = _kl_on_shared(topk_text, topk_mm)
        row = {
            "id": mm_entry["id"],
            "tokens": mm_entry["tokens"],
            "gold": gold,
            "img_id": mm_entry["img_id"],
            "sent_len": mm_entry["len"],
            "topk_mm": topk_mm,
            "gold_rank_mm": gold_rank_mm,
            "topk_text": topk_text,
            "gold_rank_text": gold_rank_text,
            "n_ent_gold": len(gold_entities),
            "n_ent_pred": len(extract_entities(topk_mm[0]["seq"])),
            "gold_entities": [list(item) for item in gold_entities],
            "rel_clip": rel_clip.get(mm_entry["id"]),
            "v_delta": mm_entry["v_delta"],
            "gate_concentration": mm_entry["gate_concentration"],
        }
        rows.append(row)

        stats["seq_hits_mm"] += int(gold_rank_mm != -1)
        stats["seq_hits_text"] += int(gold_rank_text != -1)
        ent_hits_mm, ent_hits_by_type_mm = _entity_reach(gold_entities, topk_mm)
        ent_hits_text, ent_hits_by_type_text = _entity_reach(gold_entities, topk_text)
        stats["entity_total_all"] += len(gold_entities)
        stats["entity_hits_mm_all"] += ent_hits_mm
        stats["entity_hits_text_all"] += ent_hits_text
        for ent in gold_entities:
            stats["entity_totals"][ent[2]] += 1
            stats["class_counts"][ent[2]] += 1
        stats["entity_hits_mm"].update(ent_hits_by_type_mm)
        stats["entity_hits_text"].update(ent_hits_by_type_text)
        stats["top1_changed"] += int(topk_mm[0]["seq"] != topk_text[0]["seq"])
        stats["entity_top1_changed"] += int(top1_mm_entities != top1_text_entities)
        stats["v_kl_values"].append(kl)
        stats["shared_text_mass"].append(text_mass)
        stats["shared_mm_mass"].append(mm_mass)
        stats["shared_count"].append(shared_count)
        stats["strict_iob2_violations"] += int(not _strict_iob2_legal(gold))
        stats["lengths"].append(mm_entry["len"])
        stats["entity_counts"][len(gold_entities)] += 1
        if not (
            len(gold) == len(mm_entry["tokens"])
            and _validate_topk(topk_mm, gold, gold_rank_mm)
            and _validate_topk(topk_text, gold, gold_rank_text)
        ):
            stats["validation_bad"] += 1
        if len(stats["sample_records"]) < 2:
            stats["sample_records"].append(
                {
                    "id": row["id"],
                    "tokens": row["tokens"],
                    "gold": row["gold"],
                    "img_id": row["img_id"],
                    "gold_rank_mm": gold_rank_mm,
                    "gold_rank_text": gold_rank_text,
                    "top3_mm": topk_mm[:3],
                    "top3_text": topk_text[:3],
                }
            )
    stats["decode_seconds"] = time.perf_counter() - start_decode

    cache_dir = repo_root / "cache"
    suffix = args.suffix
    mm_path = cache_dir / f"emissions_mm_{args.output_prefix}_{split}{suffix}.pt"
    text_path = cache_dir / f"emissions_text_{args.output_prefix}_{split}{suffix}.pt"
    jsonl_path = cache_dir / f"{args.output_prefix}_{split}{suffix}.jsonl"
    torch.save(_make_emission_payload(split, mm_entries, crf, "mm", args.max_seq, args.dataset_name, args.backbone_name), mm_path)
    torch.save(_make_emission_payload(split, text_entries, crf, "text", args.max_seq, args.dataset_name, args.backbone_name), text_path)
    with jsonl_path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    stats["files"] = {
        "jsonl": {"path": str(jsonl_path), "bytes": jsonl_path.stat().st_size},
        "emissions_mm": {"path": str(mm_path), "bytes": mm_path.stat().st_size},
        "emissions_text": {"path": str(text_path), "bytes": text_path.stat().st_size},
    }
    return stats


def _finalize_stats(stats: dict[str, Any]) -> dict[str, Any]:
    count = stats["count"]
    entity_total = stats["entity_total_all"]
    out = {
        "split": stats["split"],
        "count": count,
        "seconds": {
            "clip": stats["clip_seconds"],
            "forward": stats["forward_seconds"],
            "decode": stats["decode_seconds"],
            "total": stats["clip_seconds"] + stats["forward_seconds"] + stats["decode_seconds"],
        },
        "files": stats["files"],
        "image_counts": stats["image_counts"],
        "v_delta": _summary(stats["v_delta_values"]),
        "v_kl_shared_renormalized": _summary([v for v in stats["v_kl_values"] if math.isfinite(v)]),
        "shared_mass": {
            "text": _summary(stats["shared_text_mass"]),
            "mm": _summary(stats["shared_mm_mass"]),
            "count": _summary([float(v) for v in stats["shared_count"]]),
        },
        "top1_changed_ratio": stats["top1_changed"] / count if count else 0.0,
        "entity_top1_changed_ratio": stats["entity_top1_changed"] / count if count else 0.0,
        "sequence_reachability": {
            "mm": stats["seq_hits_mm"] / count if count else 0.0,
            "text": stats["seq_hits_text"] / count if count else 0.0,
        },
        "entity_reachability": {
            "ALL": {
                "mm": stats["entity_hits_mm_all"] / entity_total if entity_total else 0.0,
                "text": stats["entity_hits_text_all"] / entity_total if entity_total else 0.0,
            }
        },
        "strict_iob2_violations": {
            "count": stats["strict_iob2_violations"],
            "ratio": stats["strict_iob2_violations"] / count if count else 0.0,
        },
        "length_distribution": {
            "summary": _summary([float(v) for v in stats["lengths"]]),
            "bins": {
                "1-10": sum(1 for v in stats["lengths"] if v <= 10),
                "11-20": sum(1 for v in stats["lengths"] if 10 < v <= 20),
                "21-30": sum(1 for v in stats["lengths"] if 20 < v <= 30),
                "31+": sum(1 for v in stats["lengths"] if v > 30),
            },
        },
        "entity_count_distribution": dict(sorted(stats["entity_counts"].items())),
        "class_entity_counts": {key: stats["class_counts"][key] for key in ENTITY_TYPES},
        "validation_bad": stats["validation_bad"],
        "emission_diff_examples": stats["emission_diff_examples"],
        "sample_records": stats["sample_records"],
    }
    for ent_type in ENTITY_TYPES:
        total = stats["entity_totals"][ent_type]
        out["entity_reachability"][ent_type] = {
            "mm": stats["entity_hits_mm"][ent_type] / total if total else 0.0,
            "text": stats["entity_hits_text"][ent_type] / total if total else 0.0,
        }
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo-root", default="/home/jyx/yixiao/UQ")
    parser.add_argument("--checkpoint", default="data/ckpt/hvpnet_t15/best_model.pth")
    parser.add_argument("--bert-path", default="data/.hf/bert-base-uncased")
    parser.add_argument("--dataset-name", default="twitter2015")
    parser.add_argument("--data-root-name", default="twitter2015")
    parser.add_argument("--image-root-name", default="twitter2015_images")
    parser.add_argument("--aux-root-name", default="twitter2015_aux_images")
    parser.add_argument("--backbone-name", default="HVPNeT")
    parser.add_argument("--output-prefix", default="hvpnet_t15")
    parser.add_argument("--clip-model-id", default="laion/CLIP-ViT-B-32-laion2B-s34B-b79K")
    parser.add_argument("--skip-clip", action="store_true")
    parser.add_argument("--splits", default="train,dev,test")
    parser.add_argument("--k", type=int, default=500)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--clip-batch-size", type=int, default=16)
    parser.add_argument("--max-seq", type=int, default=80)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--suffix", default="")
    args = parser.parse_args()

    repo_root = Path(args.repo_root).resolve()
    cache_dir = repo_root / "cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    checkpoint = (repo_root / args.checkpoint).resolve()
    bert_path = (repo_root / args.bert_path).resolve()
    model, processor, datasets = _build_components(
        repo_root,
        checkpoint,
        bert_path,
        args.dataset_name,
        args.data_root_name,
        args.image_root_name,
        args.aux_root_name,
        args.device,
        args.max_seq,
    )
    crf = {
        "start_transitions": model.crf.start_transitions.detach().cpu(),
        "end_transitions": model.crf.end_transitions.detach().cpu(),
        "transitions": model.crf.transitions.detach().cpu(),
    }
    if args.skip_clip:
        clip_model = None
        clip_processor = None
        clip_weight = None
        dev_rel = {}
    else:
        clip_model, clip_processor, clip_weight = _load_clip(repo_root, args.clip_model_id)
        dev_rel = _load_dev_rel(repo_root)
    split_summaries = []
    for split in [item.strip() for item in args.splits.split(",") if item.strip()]:
        base_entries = []
        dataset = datasets[split]
        limit = len(dataset) if args.limit is None else min(args.limit, len(dataset))
        for idx in range(limit):
            tokens, gold, _first, _subwords = _effective_word_alignment(
                dataset.data_dict["words"][idx],
                dataset.data_dict["targets"][idx],
                processor.tokenizer,
                args.max_seq,
            )
            base_entries.append(
                {
                    "id": f"{args.dataset_name}_{split}_{idx}",
                    "tokens": tokens,
                    "img_id": dataset.data_dict["imgs"][idx],
                    "gold": gold,
                }
            )
        rel_clip, image_counts, clip_seconds = _compute_rel_clip(
            repo_root,
            args.image_root_name,
            split,
            base_entries,
            clip_model,
            clip_processor,
            args.clip_batch_size,
            dev_rel,
        )
        stats = _process_split(
            repo_root,
            split,
            model,
            processor,
            dataset,
            crf,
            args,
            rel_clip,
            image_counts,
            clip_seconds,
        )
        split_summaries.append(_finalize_stats(stats))
        print("split_summary=" + json.dumps(split_summaries[-1], ensure_ascii=False))

    all_ids = []
    for summary in split_summaries:
        path = Path(summary["files"]["jsonl"]["path"])
        for line in path.read_text(encoding="utf-8").splitlines():
            all_ids.append(json.loads(line)["id"])
    id_ok = len(all_ids) == len(set(all_ids))
    clip_ok = True
    for summary in split_summaries:
        path = Path(summary["files"]["jsonl"]["path"])
        for line in path.read_text(encoding="utf-8").splitlines():
            value = json.loads(line)["rel_clip"]
            if value is not None and not (-1.0 <= value <= 1.0 and math.isfinite(value)):
                clip_ok = False
                break
    print(
        "run_summary="
        + json.dumps(
            {
                "clip_model_id": args.clip_model_id,
                "clip_weight_file": str(clip_weight) if clip_weight is not None else None,
                "clip_weight_bytes": clip_weight.stat().st_size if clip_weight is not None else None,
                "splits": [summary["split"] for summary in split_summaries],
                "total_records": sum(summary["count"] for summary in split_summaries),
                "id_unique_across_splits": id_ok,
                "rel_clip_range_ok": clip_ok,
            },
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
