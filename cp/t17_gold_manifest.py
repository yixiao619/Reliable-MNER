from __future__ import annotations

import csv
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def read_conll(path: Path) -> list[dict[str, object]]:
    samples: list[dict[str, object]] = []
    img_id: str | None = None
    tokens: list[str] = []
    labels: list[str] = []
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line:
            if img_id is not None or tokens:
                samples.append({"img_id": img_id or "", "tokens": tokens, "gold": labels})
            img_id = None
            tokens = []
            labels = []
            continue
        if line.startswith("IMGID:"):
            img_id = line.split(":", 1)[1]
            continue
        parts = line.split()
        if len(parts) < 2:
            raise ValueError(f"Bad line in {path}: {raw!r}")
        tokens.append(parts[0])
        labels.append(parts[-1])
    if img_id is not None or tokens:
        samples.append({"img_id": img_id or "", "tokens": tokens, "gold": labels})
    return samples


def compare_split(split: str, hvp_path: Path, umt_path: Path) -> dict[str, int | str]:
    hvp = read_conll(hvp_path)
    umt = read_conll(umt_path)
    n = min(len(hvp), len(umt))
    img_diff = 0
    token_diff = 0
    gold_diff = 0
    both_same = 0
    for i in range(n):
        same_img = hvp[i]["img_id"] == umt[i]["img_id"]
        same_tokens = hvp[i]["tokens"] == umt[i]["tokens"]
        same_gold = hvp[i]["gold"] == umt[i]["gold"]
        img_diff += int(not same_img)
        token_diff += int(not same_tokens)
        gold_diff += int(not same_gold)
        both_same += int(same_tokens and same_gold)
    return {
        "split": split,
        "hvp_n": len(hvp),
        "umt_n": len(umt),
        "common_by_order": n,
        "img_id_diff": img_diff,
        "tokens_diff": token_diff,
        "gold_diff": gold_diff,
        "tokens_gold_same": both_same,
    }


def main() -> None:
    pairs = {
        "train": (
            ROOT / "data/NER_data/twitter2017/train.txt",
            ROOT / "UMT/data/twitter2017/train.txt",
        ),
        "dev": (
            ROOT / "data/NER_data/twitter2017/valid.txt",
            ROOT / "UMT/data/twitter2017/valid.txt",
        ),
        "test": (
            ROOT / "data/NER_data/twitter2017/test.txt",
            ROOT / "UMT/data/twitter2017/test.txt",
        ),
    }
    rows = [compare_split(split, *paths) for split, paths in pairs.items()]
    out = ROOT / "cache/t17_gold_manifest.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    for row in rows:
        print(row)


if __name__ == "__main__":
    main()
