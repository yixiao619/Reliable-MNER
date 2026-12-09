from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Any

import open_clip
import torch
from PIL import Image


def _quantile(values: list[float], q: float) -> float:
    if not values:
        return math.nan
    sorted_values = sorted(values)
    pos = (len(sorted_values) - 1) * q
    lower = int(math.floor(pos))
    upper = int(math.ceil(pos))
    if lower == upper:
        return sorted_values[lower]
    weight = pos - lower
    return sorted_values[lower] * (1 - weight) + sorted_values[upper] * weight


def _summary(values: list[float]) -> dict[str, float]:
    tensor = torch.tensor(values, dtype=torch.float64)
    return {
        "mean": float(tensor.mean().item()),
        "std": float(tensor.std(unbiased=False).item()),
        "min": float(tensor.min().item()),
        "p05": _quantile(values, 0.05),
        "p25": _quantile(values, 0.25),
        "p50": _quantile(values, 0.50),
        "p75": _quantile(values, 0.75),
        "p95": _quantile(values, 0.95),
        "max": float(tensor.max().item()),
    }


def _load_entries(path: Path) -> list[dict[str, Any]]:
    payload = torch.load(path, map_location="cpu", weights_only=False)
    return payload["entries"]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo-root", default="/home/jyx/yixiao/UQ")
    parser.add_argument("--emissions-cache", default="cache/emissions_hvpnet_t15_dev.pt")
    parser.add_argument("--output", default="cache/rel_clip_hvpnet_t15_dev.jsonl")
    parser.add_argument("--model", default="ViT-B-32")
    parser.add_argument("--pretrained", default="openai")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--clip-cache", default="data/.hf/open_clip")
    args = parser.parse_args()

    repo_root = Path(args.repo_root).resolve()
    image_root = repo_root / "data/NER_data/twitter2015_images"
    entries = _load_entries((repo_root / args.emissions_cache).resolve())

    model, _train_preprocess, preprocess = open_clip.create_model_and_transforms(
        args.model,
        pretrained=args.pretrained,
        device="cpu",
        cache_dir=str((repo_root / args.clip_cache).resolve()),
    )
    tokenizer = open_clip.get_tokenizer(args.model)
    model.eval()

    rows: list[dict[str, Any]] = []
    values: list[float] = []
    missing = 0
    damaged = 0
    start = time.perf_counter()

    pending_images = []
    pending_texts = []
    pending_entries = []

    def flush() -> None:
        nonlocal pending_images, pending_texts, pending_entries
        if not pending_entries:
            return
        image_tensor = torch.stack(pending_images, dim=0)
        text_tensor = tokenizer(pending_texts)
        with torch.no_grad():
            image_features = model.encode_image(image_tensor)
            text_features = model.encode_text(text_tensor)
            image_features = image_features / image_features.norm(dim=-1, keepdim=True)
            text_features = text_features / text_features.norm(dim=-1, keepdim=True)
            sims = (image_features * text_features).sum(dim=-1).detach().cpu().tolist()
        for entry, sim in zip(pending_entries, sims):
            value = float(sim)
            values.append(value)
            rows.append(
                {
                    "id": entry["id"],
                    "img_id": entry["img_id"],
                    "rel_clip": value,
                    "rel_gate": None,
                }
            )
        pending_images = []
        pending_texts = []
        pending_entries = []

    for entry in entries:
        image_path = image_root / entry["img_id"]
        if not image_path.exists():
            missing += 1
            rows.append({"id": entry["id"], "img_id": entry["img_id"], "rel_clip": None, "rel_gate": None})
            continue
        try:
            image = Image.open(image_path).convert("RGB")
            pending_images.append(preprocess(image))
        except Exception:
            damaged += 1
            rows.append({"id": entry["id"], "img_id": entry["img_id"], "rel_clip": None, "rel_gate": None})
            continue
        pending_texts.append(" ".join(entry["tokens"]))
        pending_entries.append(entry)
        if len(pending_entries) >= args.batch_size:
            flush()
    flush()

    output_path = (repo_root / args.output).resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    elapsed = time.perf_counter() - start
    stats = _summary(values)
    print(f"open_clip_version={open_clip.__version__}")
    print(f"model={args.model}")
    print(f"pretrained={args.pretrained}")
    print(f"records={len(entries)}")
    print(f"output={output_path}")
    print(f"missing_images={missing}")
    print(f"damaged_images={damaged}")
    print(f"non_null_rel_clip={len(values)}")
    print(f"elapsed_seconds={elapsed:.3f}")
    for key, value in stats.items():
        print(f"rel_clip_{key}={value:.8f}")


if __name__ == "__main__":
    main()
