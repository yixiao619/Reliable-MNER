from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import torch
from torch.utils.data import DataLoader, Subset
from torchvision import transforms


def _count_entities(labels: list[str]) -> int:
    return sum(1 for label in labels if label.startswith("B-"))


def _effective_word_alignment(
    words: list[str],
    gold: list[str],
    tokenizer: Any,
    max_seq: int,
) -> tuple[list[str], list[str], list[int], list[list[int]]]:
    effective_words: list[str] = []
    effective_gold: list[str] = []
    first_positions: list[int] = []
    subword_positions: list[list[int]] = []
    cursor = 1
    used = 0
    budget = max_seq - 2
    for word, label in zip(words, gold):
        pieces = tokenizer.tokenize(word)
        if not pieces:
            pieces = [tokenizer.unk_token]
        if used + len(pieces) > budget:
            break
        positions = list(range(cursor, cursor + len(pieces)))
        effective_words.append(word)
        effective_gold.append(label)
        first_positions.append(cursor)
        subword_positions.append(positions)
        cursor += len(pieces)
        used += len(pieces)
    return effective_words, effective_gold, first_positions, subword_positions


def _build_components(repo_root: Path, args: argparse.Namespace) -> tuple[Any, Any, Any]:
    hvpnet_root = repo_root / "HVPNeT"
    sys.path.insert(0, str(hvpnet_root))

    from models.bert_model import HMNeTNERModel
    from processor.dataset import MMPNERDataset, MMPNERProcessor

    bert_path = (repo_root / args.bert_path).resolve()
    data_path = {
        "dev": str(repo_root / "data/NER_data/twitter2015/valid.txt"),
        "dev_auximgs": str(repo_root / "data/NER_data/twitter2015/twitter2015_val_dict.pth"),
    }
    img_path = str(repo_root / "data/NER_data/twitter2015_images")
    aux_path = {"dev": str(repo_root / "data/NER_data/twitter2015_aux_images/val/crops")}
    transform = transforms.Compose(
        [
            transforms.Resize(256),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )
    model_args = SimpleNamespace(
        bert_name=str(bert_path),
        use_prompt=True,
        prompt_dim=800,
        prompt_len=4,
        device="cpu",
    )
    processor = MMPNERProcessor(data_path, str(bert_path))
    dataset = MMPNERDataset(
        processor=processor,
        transform=transform,
        img_path=img_path,
        aux_img_path=aux_path,
        max_seq=args.max_seq,
        sample_ratio=1.0,
        mode="dev",
        ignore_idx=0,
    )
    label_mapping = processor.get_label_mapping()
    model = HMNeTNERModel(list(label_mapping.keys()), model_args)
    state_dict = torch.load((repo_root / args.checkpoint).resolve(), map_location="cpu")
    model.load_state_dict(state_dict)
    model.eval()
    return model, processor, dataset


def _forward_emissions(model: Any, batch: tuple[Any, ...]) -> tuple[torch.Tensor, torch.Tensor]:
    captured: list[torch.Tensor] = []

    def hook(_module: torch.nn.Module, _inputs: tuple[torch.Tensor, ...], output: torch.Tensor) -> None:
        captured.append(output.detach().cpu())

    handle = model.fc.register_forward_hook(hook)
    input_ids, token_type_ids, attention_mask, labels, images, aux_imgs = batch
    with torch.no_grad():
        model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids,
            labels=labels,
            images=images,
            aux_imgs=aux_imgs,
        )
    handle.remove()
    return captured[-1], attention_mask.detach().cpu()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo-root", default="/home/jyx/yixiao/UQ")
    parser.add_argument("--checkpoint", default="data/ckpt/hvpnet_t15/best_model.pth")
    parser.add_argument("--bert-path", default="data/.hf/bert-base-uncased")
    parser.add_argument("--output", default="cache/emissions_hvpnet_t15_dev.pt")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--max-seq", type=int, default=80)
    args = parser.parse_args()

    repo_root = Path(args.repo_root).resolve()
    model, processor, dataset = _build_components(repo_root, args)
    limit = len(dataset) if args.limit is None else min(args.limit, len(dataset))
    subset = Subset(dataset, list(range(limit)))
    dataloader = DataLoader(subset, batch_size=args.batch_size, shuffle=False, num_workers=0)
    entries: list[dict[str, Any]] = []

    start = time.perf_counter()
    offset = 0
    for batch in dataloader:
        batch = tuple(item.cpu() if isinstance(item, torch.Tensor) else item for item in batch)
        emissions_batch, attention_mask = _forward_emissions(model, batch)
        for row in range(emissions_batch.size(0)):
            sample_idx = offset + row
            valid_len = int(attention_mask[row].sum().item())
            words = dataset.data_dict["words"][sample_idx]
            gold = dataset.data_dict["targets"][sample_idx]
            tokens, effective_gold, first_positions, subword_positions = _effective_word_alignment(
                words,
                gold,
                processor.tokenizer,
                args.max_seq,
            )
            entries.append(
                {
                    "id": f"twitter2015_dev_{sample_idx}",
                    "dataset": "twitter2015",
                    "split": "dev",
                    "backbone": "HVPNeT",
                    "tokens": tokens,
                    "gold": effective_gold,
                    "len": len(tokens),
                    "n_ent_gold": _count_entities(effective_gold),
                    "img_id": dataset.data_dict["imgs"][sample_idx],
                    "valid_len": valid_len,
                    "first_subtoken_positions": first_positions,
                    "subword_positions": subword_positions,
                    "emissions": emissions_batch[row, :valid_len, :].contiguous(),
                }
            )
        offset += emissions_batch.size(0)

    payload = {
        "meta": {
            "dataset": "twitter2015",
            "split": "dev",
            "backbone": "HVPNeT",
            "max_seq": args.max_seq,
            "num_tags": model.num_labels,
            "count": len(entries),
        },
        "crf": {
            "start_transitions": model.crf.start_transitions.detach().cpu(),
            "end_transitions": model.crf.end_transitions.detach().cpu(),
            "transitions": model.crf.transitions.detach().cpu(),
        },
        "entries": entries,
    }
    output_path = (repo_root / args.output).resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, output_path)
    elapsed = time.perf_counter() - start
    size_mb = output_path.stat().st_size / (1024 * 1024)
    print(f"output={output_path}")
    print(f"count={len(entries)}")
    print(f"size_mb={size_mb:.3f}")
    print(f"elapsed_seconds={elapsed:.3f}")


if __name__ == "__main__":
    main()
