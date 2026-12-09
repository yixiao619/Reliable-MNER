from __future__ import annotations

import csv
import json
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable

import numpy as np

try:
    from cp.entity_cp import class_probabilities, entity_nc, entity_probability_map
except ModuleNotFoundError:
    from entity_cp import class_probabilities, entity_nc, entity_probability_map


ROOT = Path(__file__).resolve().parents[1]
SEEDS = [20260701 + idx for idx in range(20)]
BACKBONES = {
    "umt": ROOT / "cache/umt_t15_test.jsonl",
    "hvpnet": ROOT / "cache/hvpnet_t15_test.jsonl",
}
AXES = ["random", "rel_clip", "sent_len", "v_delta", "msp"]


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def ks_2sample(xs: Iterable[float], ys: Iterable[float]) -> float:
    a = np.sort(np.asarray(list(xs), dtype=np.float64))
    b = np.sort(np.asarray(list(ys), dtype=np.float64))
    if a.size == 0 or b.size == 0:
        return float("nan")
    values = np.sort(np.concatenate([a, b]))
    cdf_a = np.searchsorted(a, values, side="right") / a.size
    cdf_b = np.searchsorted(b, values, side="right") / b.size
    return float(np.max(np.abs(cdf_a - cdf_b)))


def quantile_bounds(values: list[float], n_bins: int = 3) -> list[float]:
    arr = np.asarray(values, dtype=np.float64)
    return [float(np.quantile(arr, q / n_bins)) for q in range(1, n_bins)]


def assign_quantile(value: float, bounds: list[float]) -> str:
    for idx, bound in enumerate(bounds):
        if value <= bound:
            return f"q{idx + 1}"
    return f"q{len(bounds) + 1}"


def sent_len_bin(value: float) -> str:
    if value <= 10:
        return "1-10"
    if value <= 20:
        return "11-20"
    return "21+"


def random_labels_like(labels: list[str], seed: int) -> list[str]:
    counts = {label: labels.count(label) for label in sorted(set(labels))}
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(labels))
    out = [""] * len(labels)
    cursor = 0
    for label, count in counts.items():
        for idx in order[cursor : cursor + count]:
            out[int(idx)] = label
        cursor += count
    return out


def prepare_rows(rows: list[dict[str, Any]]) -> None:
    for row in rows:
        row["_gold_entities"] = [tuple(item) for item in row["gold_entities"]]
        row["_mm_ent_probs"] = entity_probability_map(row["topk_mm"])


def entity_records(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for row_idx, row in enumerate(rows):
        for start, end, ent_type in row["_gold_entities"]:
            probs = class_probabilities(row["_mm_ent_probs"], (int(start), int(end)))
            records.append(
                {
                    "row_idx": row_idx,
                    "score": entity_nc(probs, str(ent_type), "nc1"),
                    "rel_clip": float(row.get("rel_clip") or 0.0),
                    "sent_len": float(row["sent_len"]),
                    "v_delta": float(row["v_delta"]),
                    "msp": 1.0 - max(probs.values()) if probs else 1.0,
                }
            )
    return records


def axis_labels(records: list[dict[str, Any]], indices: np.ndarray, axis: str) -> tuple[list[str], list[float]]:
    if axis == "sent_len":
        labels = [sent_len_bin(records[int(idx)]["sent_len"]) for idx in indices]
        return labels, []
    values = [float(records[int(idx)][axis]) for idx in indices]
    bounds = quantile_bounds(values, 3)
    labels = [assign_quantile(value, bounds) for value in values]
    return labels, bounds


def max_pairwise_ks(scores_by_label: dict[str, list[float]]) -> float:
    labels = sorted(scores_by_label)
    best = 0.0
    for i, left in enumerate(labels):
        for right in labels[i + 1 :]:
            best = max(best, ks_2sample(scores_by_label[left], scores_by_label[right]))
    return best


def fold_drift(records: list[dict[str, Any]], cal_indices: np.ndarray, axis: str, seed: int) -> tuple[float, dict[str, int], list[float]]:
    if axis == "random":
        reference, bounds = axis_labels(records, cal_indices, "v_delta")
        labels = random_labels_like(reference, seed)
    else:
        labels, bounds = axis_labels(records, cal_indices, axis)
    scores_by_label: dict[str, list[float]] = defaultdict(list)
    for idx, label in zip(cal_indices, labels):
        scores_by_label[label].append(float(records[int(idx)]["score"]))
    counts = {label: len(values) for label, values in scores_by_label.items()}
    return max_pairwise_ks(scores_by_label), counts, bounds


def run() -> None:
    out_rows: list[dict[str, Any]] = []
    summary_lines = [
        "Calibration-score KS drift, entity level, topk_mm nc1.",
        "Each fold uses only the calibration half, with equal-count tertiles recomputed inside that half.",
        "",
    ]
    for backbone, path in BACKBONES.items():
        rows = load_jsonl(path)
        prepare_rows(rows)
        records = entity_records(rows)
        indices = np.arange(len(records), dtype=np.int64)
        summary_lines.append(f"{backbone}: n_entities={len(records)}")
        per_axis_mean: dict[str, float] = {}
        for axis in AXES:
            drifts: list[float] = []
            count_payloads: list[dict[str, int]] = []
            bound_payloads: list[list[float]] = []
            for seed in SEEDS:
                rng = np.random.default_rng(seed)
                perm = rng.permutation(indices)
                cal_indices = perm[: len(indices) // 2]
                drift, counts, bounds = fold_drift(records, cal_indices, axis, seed)
                drifts.append(drift)
                count_payloads.append(counts)
                bound_payloads.append(bounds)
            mean = float(np.mean(drifts))
            std = float(np.std(drifts, ddof=1))
            per_axis_mean[axis] = mean
            out_rows.append(
                {
                    "backbone": backbone,
                    "axis": axis,
                    "ks_mean": mean,
                    "ks_std": std,
                    "rel_to_random": "",
                    "fold_drifts": json.dumps(drifts),
                    "mean_counts": json.dumps(
                        {
                            label: float(np.mean([counts.get(label, 0) for counts in count_payloads]))
                            for label in sorted({key for counts in count_payloads for key in counts})
                        },
                        sort_keys=True,
                    ),
                    "mean_bounds": json.dumps(
                        [float(np.mean([bounds[i] for bounds in bound_payloads if len(bounds) > i])) for i in range(2)]
                        if axis not in {"random", "sent_len"}
                        else []
                    ),
                }
            )
        floor = per_axis_mean["random"]
        summary_lines.append("axis\tKS mean±std\trelative")
        for axis in AXES:
            rel = per_axis_mean[axis] / floor if floor > 0 else float("inf")
            summary_lines.append(f"{axis}\t{per_axis_mean[axis]:.4f}±{next(row['ks_std'] for row in out_rows if row['backbone']==backbone and row['axis']==axis):.4f}\t{rel:.1f}x")
            for row in out_rows:
                if row["backbone"] == backbone and row["axis"] == axis:
                    row["rel_to_random"] = rel
                    break
        summary_lines.append("")

    out_csv = ROOT / "cache/score_drift_ks.csv"
    out_summary = ROOT / "cache/score_drift_ks_summary.out"
    with out_csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["backbone", "axis", "ks_mean", "ks_std", "rel_to_random", "fold_drifts", "mean_counts", "mean_bounds"])
        writer.writeheader()
        writer.writerows(out_rows)
    out_summary.write_text("\n".join(summary_lines), encoding="utf-8")
    print(out_summary.read_text(encoding="utf-8"))


if __name__ == "__main__":
    run()
