from __future__ import annotations

import json
import math
import statistics
import sys
from collections import Counter
from pathlib import Path
from typing import Any

from PIL import Image

ROOT = Path("/home/jyx/yixiao/UQ")
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from cp.entities import extract_entities


ENTITY_TYPES = ["PER", "LOC", "ORG", "MISC"]


def summary(values: list[float]) -> dict[str, float]:
    values = sorted(float(v) for v in values)
    if not values:
        return {}

    def q(pos: float) -> float:
        idx = min(len(values) - 1, max(0, round(pos * (len(values) - 1))))
        return values[idx]

    return {
        "mean": float(statistics.fmean(values)),
        "std": float(statistics.pstdev(values)) if len(values) > 1 else 0.0,
        "min": values[0],
        "p25": q(0.25),
        "median": q(0.50),
        "p75": q(0.75),
        "p95": q(0.95),
        "max": values[-1],
    }


def strict_iob2_legal(labels: list[str]) -> bool:
    prev_type = None
    prev_inside = False
    for label in labels:
        if label == "O":
            prev_type = None
            prev_inside = False
            continue
        prefix, ent_type = label.split("-", 1)
        if prefix == "B":
            prev_type = ent_type
            prev_inside = True
        elif prefix == "I" and prev_inside and prev_type == ent_type:
            continue
        else:
            return False
    return True


def gold_rank(gold: list[str], topk: list[dict[str, Any]]) -> int:
    for idx, item in enumerate(topk, start=1):
        if item["seq"] == gold:
            return idx
    return -1


def validate_topk(topk: list[dict[str, Any]], gold: list[str], rank: int) -> bool:
    probs = [float(item["p"]) for item in topk]
    if not probs:
        return False
    return (
        all(left >= right for left, right in zip(probs, probs[1:]))
        and 0.99 <= sum(probs) <= 1.01
        and gold_rank(gold, topk) == rank
        and all(tag not in {"PAD", "X", "[CLS]", "[SEP]"} for item in topk for tag in item["seq"])
    )


def kl_shared(text_topk: list[dict[str, Any]], mm_topk: list[dict[str, Any]]) -> tuple[float, float, float, int]:
    text = {tuple(item["seq"]): item for item in text_topk}
    mm = {tuple(item["seq"]): item for item in mm_topk}
    shared = sorted(set(text) & set(mm))
    if not shared:
        return float("nan"), 0.0, 0.0, 0
    text_mass = sum(float(text[key]["p"]) for key in shared)
    mm_mass = sum(float(mm[key]["p"]) for key in shared)
    text_logs = [float(text[key]["logp"]) for key in shared]
    mm_logs = [float(mm[key]["logp"]) for key in shared]
    text_den = math.log(sum(math.exp(v - max(text_logs)) for v in text_logs)) + max(text_logs)
    mm_den = math.log(sum(math.exp(v - max(mm_logs)) for v in mm_logs)) + max(mm_logs)
    kl = 0.0
    for text_log, mm_log in zip(text_logs, mm_logs):
        tq = text_log - text_den
        mp = mm_log - mm_den
        q = math.exp(tq)
        kl += q * (tq - mp)
    return float(kl), float(text_mass), float(mm_mass), len(shared)


def entity_reach(gold_entities: list[tuple[int, int, str]], topk: list[dict[str, Any]]) -> tuple[int, Counter[str]]:
    candidates = set()
    for item in topk:
        candidates.update(extract_entities(item["seq"]))
    hits = 0
    by_type: Counter[str] = Counter()
    for ent in gold_entities:
        if ent in candidates:
            hits += 1
            by_type[ent[2]] += 1
    return hits, by_type


def image_status(img_id: str) -> tuple[bool, bool]:
    path = ROOT / "pytorch-pretrained-BERT/twitter15_images" / img_id
    if not path.exists():
        return False, False
    try:
        with Image.open(path) as img:
            img.verify()
        return True, True
    except Exception:
        return True, False


def load_rows(split: str) -> list[dict[str, Any]]:
    path = ROOT / "cache" / f"umt_t15_{split}.jsonl"
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def summarize_split(split: str) -> dict[str, Any]:
    rows = load_rows(split)
    seq_hits_mm = seq_hits_text = 0
    ent_total = ent_hits_mm = ent_hits_text = 0
    ent_totals: Counter[str] = Counter()
    ent_hits_by_type_mm: Counter[str] = Counter()
    ent_hits_by_type_text: Counter[str] = Counter()
    class_counts: Counter[str] = Counter()
    ent_counts: Counter[int] = Counter()
    lengths: list[int] = []
    v_delta: list[float] = []
    rel_gate: list[float] = []
    kls: list[float] = []
    text_masses: list[float] = []
    mm_masses: list[float] = []
    shared_counts: list[float] = []
    top1_changed = entity_changed = strict_bad = validation_bad = rel_bad = missing = bad = 0
    changed_examples = []
    sample_records = []
    ids = []

    for row in rows:
        ids.append(row["id"])
        gold = row["gold"]
        topk_mm = row["topk_mm"]
        topk_text = row["topk_text"]
        seq_hits_mm += int(row["gold_rank_mm"] != -1)
        seq_hits_text += int(row["gold_rank_text"] != -1)
        gold_entities = [tuple(item) for item in row["gold_entities"]]
        mm_hits, mm_by_type = entity_reach(gold_entities, topk_mm)
        text_hits, text_by_type = entity_reach(gold_entities, topk_text)
        ent_total += len(gold_entities)
        ent_hits_mm += mm_hits
        ent_hits_text += text_hits
        ent_hits_by_type_mm.update(mm_by_type)
        ent_hits_by_type_text.update(text_by_type)
        for ent in gold_entities:
            ent_totals[ent[2]] += 1
            class_counts[ent[2]] += 1
        ent_counts[len(gold_entities)] += 1
        lengths.append(int(row["sent_len"]))
        v_delta.append(float(row["v_delta"]))
        rel_gate.append(float(row["rel_gate_umt"]))
        kl, text_mass, mm_mass, shared_count = kl_shared(topk_text, topk_mm)
        if math.isfinite(kl):
            kls.append(kl)
        text_masses.append(text_mass)
        mm_masses.append(mm_mass)
        shared_counts.append(float(shared_count))
        top1_changed += int(topk_mm[0]["seq"] != topk_text[0]["seq"])
        entity_changed += int(set(extract_entities(topk_mm[0]["seq"])) != set(extract_entities(topk_text[0]["seq"])))
        strict_bad += int(not strict_iob2_legal(gold))
        if not (len(gold) == len(row["tokens"]) and validate_topk(topk_mm, gold, row["gold_rank_mm"]) and validate_topk(topk_text, gold, row["gold_rank_text"])):
            validation_bad += 1
        rel = row.get("rel_clip")
        if rel is None or not (-1.0 <= float(rel) <= 1.0):
            rel_bad += 1
        exists, ok = image_status(row["img_id"])
        missing += int(not exists)
        bad += int(exists and not ok)
        if topk_mm[0]["seq"] != topk_text[0]["seq"] and len(changed_examples) < 2:
            changed_examples.append({
                "id": row["id"],
                "tokens": row["tokens"],
                "img_id": row["img_id"],
                "rel_clip": row["rel_clip"],
                "v_delta": row["v_delta"],
                "rel_gate_umt": row["rel_gate_umt"],
                "top1_mm": topk_mm[0]["seq"],
                "top1_text": topk_text[0]["seq"],
            })
        if len(sample_records) < 2:
            sample_records.append({
                "id": row["id"],
                "tokens": row["tokens"],
                "gold": row["gold"],
                "img_id": row["img_id"],
                "gold_rank_mm": row["gold_rank_mm"],
                "gold_rank_text": row["gold_rank_text"],
                "top3_mm": row["topk_mm"][:3],
                "top3_text": row["topk_text"][:3],
            })

    reach = {
        "ALL": {"mm": ent_hits_mm / ent_total if ent_total else 0.0, "text": ent_hits_text / ent_total if ent_total else 0.0}
    }
    for ent_type in ENTITY_TYPES:
        total = ent_totals[ent_type]
        reach[ent_type] = {
            "mm": ent_hits_by_type_mm[ent_type] / total if total else 0.0,
            "text": ent_hits_by_type_text[ent_type] / total if total else 0.0,
        }

    path = ROOT / "cache" / f"umt_t15_{split}.jsonl"
    return {
        "split": split,
        "count": len(rows),
        "file_bytes": path.stat().st_size,
        "emissions_mm_bytes": (ROOT / "cache" / f"emissions_umt_mm_t15_{split}.pt").stat().st_size,
        "emissions_text_bytes": (ROOT / "cache" / f"emissions_umt_text_t15_{split}.pt").stat().st_size,
        "ids_unique": len(set(ids)) == len(ids),
        "sequence_reachability": {"mm": seq_hits_mm / len(rows), "text": seq_hits_text / len(rows)},
        "entity_reachability": reach,
        "v_delta": summary(v_delta),
        "rel_gate_umt": summary(rel_gate),
        "kl_shared_renormalized": summary(kls),
        "shared_mass": {"text": summary(text_masses), "mm": summary(mm_masses), "count": summary(shared_counts)},
        "top1_changed_ratio": top1_changed / len(rows),
        "entity_top1_changed_ratio": entity_changed / len(rows),
        "strict_iob2_violations": {"count": strict_bad, "ratio": strict_bad / len(rows)},
        "image_counts": {"missing": missing, "bad": bad},
        "rel_clip_bad": rel_bad,
        "length_distribution": {
            "summary": summary([float(v) for v in lengths]),
            "bins": {
                "1-10": sum(1 for v in lengths if v <= 10),
                "11-20": sum(1 for v in lengths if 10 < v <= 20),
                "21-30": sum(1 for v in lengths if 20 < v <= 30),
                "31+": sum(1 for v in lengths if v > 30),
            },
        },
        "entity_count_distribution": dict(sorted(ent_counts.items())),
        "class_entity_counts": {key: class_counts[key] for key in ENTITY_TYPES},
        "validation_bad": validation_bad,
        "changed_examples": changed_examples,
        "sample_records": sample_records,
        "schema": {key: type(value).__name__ for key, value in rows[0].items()},
    }


def main() -> None:
    splits = [summarize_split(split) for split in ["train", "dev", "test"]]
    id_sets = {}
    for split in ["train", "dev", "test"]:
        id_sets[split] = {row["id"] for row in load_rows(split)}
    overlaps = {
        "train_dev": len(id_sets["train"] & id_sets["dev"]),
        "train_test": len(id_sets["train"] & id_sets["test"]),
        "dev_test": len(id_sets["dev"] & id_sets["test"]),
    }
    hvp_schema = {}
    for split in ["train", "dev", "test"]:
        with (ROOT / "cache" / f"hvpnet_t15_{split}.jsonl").open(encoding="utf-8") as f:
            row = json.loads(next(f))
        hvp_schema[split] = {key: type(value).__name__ for key, value in row.items()}
    payload = {
        "splits": splits,
        "id_overlaps": overlaps,
        "schema_check": {
            split["split"]: {"hvpnet": hvp_schema[split["split"]], "umt": split["schema"]} for split in splits
        },
    }
    print(json.dumps(payload, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
