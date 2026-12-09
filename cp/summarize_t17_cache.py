from __future__ import annotations

import json
import math
import statistics
import sys
import argparse
from collections import Counter
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from cp.entities import extract_entities


ENTITY_TYPES = ["PER", "LOC", "ORG", "MISC"]


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def summary(values: list[float]) -> dict[str, float]:
    values = sorted(float(v) for v in values)
    if not values:
        return {}

    def q(p: float) -> float:
        return values[min(len(values) - 1, max(0, round(p * (len(values) - 1))))]

    return {
        "mean": statistics.fmean(values),
        "std": statistics.pstdev(values) if len(values) > 1 else 0.0,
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


def validate_topk(topk: list[dict[str, Any]], gold: list[str], rank: int) -> bool:
    probs = [float(item["p"]) for item in topk]
    found = next((idx for idx, item in enumerate(topk, start=1) if item["seq"] == gold), -1)
    return (
        bool(probs)
        and all(left >= right for left, right in zip(probs, probs[1:]))
        and 0.99 <= sum(probs) <= 1.01
        and found == rank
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
    text_den = math.logsumexp(text_logs) if hasattr(math, "logsumexp") else _logsumexp(text_logs)
    mm_den = _logsumexp(mm_logs)
    kl = 0.0
    for text_log, mm_log in zip(text_logs, mm_logs):
        tq = text_log - text_den
        mp = mm_log - mm_den
        q = math.exp(tq)
        kl += q * (tq - mp)
    return kl, text_mass, mm_mass, len(shared)


def _logsumexp(values: list[float]) -> float:
    m = max(values)
    return m + math.log(sum(math.exp(v - m) for v in values))


def entity_reach(gold_entities: list[tuple[int, int, str]], topk: list[dict[str, Any]]) -> tuple[int, Counter[str]]:
    candidates = set()
    for item in topk:
        candidates.update(extract_entities(item["seq"]))
    hits = 0
    by_type: Counter[str] = Counter()
    for ent in gold_entities:
        ent_t = tuple(ent)
        if ent_t in candidates:
            hits += 1
            by_type[ent_t[2]] += 1
    return hits, by_type


def summarize_split(prefix: str, split: str) -> dict[str, Any]:
    rows = load_jsonl(ROOT / "cache" / f"{prefix}_{split}.jsonl")
    seq_hits_mm = seq_hits_text = 0
    ent_total = ent_hits_mm = ent_hits_text = 0
    ent_totals: Counter[str] = Counter()
    ent_hits_type_mm: Counter[str] = Counter()
    ent_hits_type_text: Counter[str] = Counter()
    class_counts: Counter[str] = Counter()
    ent_counts: Counter[int] = Counter()
    lengths: list[float] = []
    v_delta: list[float] = []
    rel_gate: list[float] = []
    kls: list[float] = []
    text_masses: list[float] = []
    mm_masses: list[float] = []
    shared_counts: list[float] = []
    top1_changed = entity_changed = strict_bad = validation_bad = 0

    for row in rows:
        gold = row["gold"]
        topk_mm = row["topk_mm"]
        topk_text = row["topk_text"]
        seq_hits_mm += int(row["gold_rank_mm"] != -1)
        seq_hits_text += int(row["gold_rank_text"] != -1)
        gold_entities = [tuple(ent) for ent in row["gold_entities"]]
        ent_total += len(gold_entities)
        for ent in gold_entities:
            ent_totals[ent[2]] += 1
            class_counts[ent[2]] += 1
        mm_hits, mm_by_type = entity_reach(gold_entities, topk_mm)
        text_hits, text_by_type = entity_reach(gold_entities, topk_text)
        ent_hits_mm += mm_hits
        ent_hits_text += text_hits
        ent_hits_type_mm.update(mm_by_type)
        ent_hits_type_text.update(text_by_type)
        ent_counts[len(gold_entities)] += 1
        lengths.append(float(len(gold)))
        strict_bad += int(not strict_iob2_legal(gold))
        validation_bad += int(
            not validate_topk(topk_mm, gold, row["gold_rank_mm"])
            or not validate_topk(topk_text, gold, row["gold_rank_text"])
        )
        v_delta.append(float(row["v_delta"]))
        if "rel_gate_umt" in row:
            rel_gate.append(float(row["rel_gate_umt"]))
        elif "gate_concentration" in row and row["gate_concentration"] is not None:
            rel_gate.append(float(row["gate_concentration"]))
        kl, text_mass, mm_mass, shared_count = kl_shared(topk_text, topk_mm)
        if not math.isnan(kl):
            kls.append(kl)
        text_masses.append(text_mass)
        mm_masses.append(mm_mass)
        shared_counts.append(float(shared_count))
        top1_changed += int(topk_mm[0]["seq"] != topk_text[0]["seq"])
        entity_changed += int(set(extract_entities(topk_mm[0]["seq"])) != set(extract_entities(topk_text[0]["seq"])))

    n = len(rows)
    return {
        "n": n,
        "sequence_reachability": {
            "mm": seq_hits_mm / n,
            "text": seq_hits_text / n,
        },
        "entity_reachability": {
            "ALL": {
                "mm": ent_hits_mm / ent_total if ent_total else 0.0,
                "text": ent_hits_text / ent_total if ent_total else 0.0,
            },
            **{
                ent_type: {
                    "mm": ent_hits_type_mm[ent_type] / ent_totals[ent_type] if ent_totals[ent_type] else 0.0,
                    "text": ent_hits_type_text[ent_type] / ent_totals[ent_type] if ent_totals[ent_type] else 0.0,
                }
                for ent_type in ENTITY_TYPES
            },
        },
        "top1_changed_ratio": top1_changed / n,
        "entity_changed_ratio": entity_changed / n,
        "v_delta": summary(v_delta),
        "kl_text_to_mm": summary(kls),
        "shared_text_mass": summary(text_masses),
        "shared_mm_mass": summary(mm_masses),
        "shared_count": summary(shared_counts),
        "rel_gate": summary(rel_gate),
        "strict_iob_bad": strict_bad,
        "validation_bad": validation_bad,
        "lengths": summary(lengths),
        "entity_count_distribution": dict(sorted(ent_counts.items())),
        "class_entity_counts": {key: class_counts[key] for key in ENTITY_TYPES},
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--prefix", default="umt_t17")
    parser.add_argument("--output", default=None)
    args = parser.parse_args()
    out = {split: summarize_split(args.prefix, split) for split in ["train", "dev", "test"]}
    path = ROOT / "cache" / (args.output or f"{args.prefix}_summary.out")
    path.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(path)
    print(json.dumps(out, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
