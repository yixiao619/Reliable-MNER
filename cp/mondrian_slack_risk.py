from __future__ import annotations

import csv
import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

try:
    from cp.cp_core import conformal_quantile
    from cp.entities import extract_entities
except ModuleNotFoundError:
    from cp_core import conformal_quantile
    from entities import extract_entities


ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "cache"
ENTITY_TYPES = ["PER", "LOC", "ORG", "MISC"]
SEEDS = [20260701 + idx for idx in range(20)]
RETENTIONS = [1.0, 0.9, 0.8, 0.7, 0.5]
TARGET = 0.95
BOOT_SEED = 20260716


def load_rows(path: Path) -> list[dict[str, Any]]:
    rows = []
    with path.open("r", encoding="utf-8") as handle:
        for idx, line in enumerate(handle):
            row = json.loads(line)
            row["_idx"] = idx
            row["_gold_set"] = set(tuple(item) for item in row["gold_entities"])
            row["_top1_set"] = set(extract_entities(row["topk_mm"][0]["seq"]))
            row["_ent_probs"] = entity_probability_map(row["topk_mm"])
            rows.append(row)
    return rows


def entity_probability_map(topk: list[dict[str, Any]]) -> dict[tuple[int, int, str], float]:
    probs: dict[tuple[int, int, str], float] = defaultdict(float)
    for item in topk:
        p = float(item["p"])
        for ent in set(extract_entities(item["seq"])):
            probs[ent] += p
    return dict(probs)


def class_probs(ent_probs: dict[tuple[int, int, str], float], span: tuple[int, int]) -> dict[str, float]:
    return {label: float(ent_probs.get((span[0], span[1], label), 0.0)) for label in ENTITY_TYPES}


def make_pred_units(rows: list[dict[str, Any]], idxs: np.ndarray) -> list[dict[str, Any]]:
    units = []
    for idx in idxs:
        row = rows[int(idx)]
        for start, end, pred_type in sorted(row["_top1_set"]):
            probs = class_probs(row["_ent_probs"], (int(start), int(end)))
            pred_prob = probs[str(pred_type)]
            units.append(
                {
                    "row_idx": int(idx),
                    "pred_type": str(pred_type),
                    "score_top1": 1.0 - pred_prob,
                    "msp_score": 1.0 - pred_prob,
                    "entropy_score": entropy(probs.values()),
                    "v_delta": float(row["v_delta"]),
                    "rel_clip": row.get("rel_clip", None),
                    "sent_len": float(row["sent_len"]),
                    "correct": (int(start), int(end), str(pred_type)) in row["_gold_set"],
                }
            )
    return units


def make_gold_scores(rows: list[dict[str, Any]], idxs: np.ndarray) -> list[dict[str, Any]]:
    out = []
    for idx in idxs:
        row = rows[int(idx)]
        for start, end, label in row["_gold_set"]:
            probs = class_probs(row["_ent_probs"], (int(start), int(end)))
            out.append(
                {
                    "score": 1.0 - probs[str(label)],
                    "v_delta": float(row["v_delta"]),
                    "rel_clip": row.get("rel_clip", None),
                    "sent_len": float(row["sent_len"]),
                }
            )
    return out


def entropy(values: Any) -> float:
    arr = np.array(list(values), dtype=np.float64)
    total = float(arr.sum())
    if total <= 0.0:
        return math.log(len(ENTITY_TYPES))
    p = arr / total
    p = p[p > 0.0]
    return float(-np.sum(p * np.log(p)))


def quantile_bounds(values: list[float], n_bins: int = 3) -> list[float]:
    arr = np.array(values, dtype=np.float64)
    return [float(np.quantile(arr, q / n_bins)) for q in range(1, n_bins)]


def assign_bin(value: float, bounds: list[float]) -> int:
    return int(np.searchsorted(np.array(bounds, dtype=np.float64), value, side="right"))


def random_bins_like(values: list[float], seed: int) -> tuple[list[int], list[float]]:
    bounds = quantile_bounds(values, 3)
    labels = [assign_bin(value, bounds) for value in values]
    counts = [labels.count(i) for i in range(3)]
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(values))
    out = [0] * len(values)
    cursor = 0
    for label, count in enumerate(counts):
        for idx in order[cursor : cursor + count]:
            out[int(idx)] = label
        cursor += count
    return out, bounds


def axis_value(unit: dict[str, Any], axis: str) -> float:
    if axis == "v_delta":
        return float(unit["v_delta"])
    if axis == "rel_clip":
        value = unit.get("rel_clip", None)
        return float(value) if value is not None else 0.0
    if axis == "sent_len":
        return float(unit["sent_len"])
    raise ValueError(axis)


def axis_bins(units: list[dict[str, Any]], axis: str, seed: int | None = None) -> tuple[list[int], list[float]]:
    if axis == "random":
        values = [axis_value(unit, "v_delta") for unit in units]
        return random_bins_like(values, BOOT_SEED if seed is None else seed)
    values = [axis_value(unit, axis) for unit in units]
    bounds = quantile_bounds(values, 3)
    return [assign_bin(value, bounds) for value in values], bounds


def tau_by_axis(cal_gold: list[dict[str, Any]], axis: str, seed: int) -> tuple[dict[int, float], list[float]]:
    if axis == "none":
        tau = conformal_quantile([unit["score"] for unit in cal_gold], TARGET)
        return {0: tau}, []
    labels, bounds = axis_bins(cal_gold, axis, seed)
    scores: dict[int, list[float]] = defaultdict(list)
    for unit, label in zip(cal_gold, labels):
        scores[label].append(float(unit["score"]))
    return {label: conformal_quantile(vals, TARGET) for label, vals in scores.items()}, bounds


def selector_scores(eval_units: list[dict[str, Any]], axis: str, tau_map: dict[int, float], bounds: list[float], seed: int) -> list[float]:
    if axis == "msp":
        return [float(unit["msp_score"]) for unit in eval_units]
    if axis == "entropy":
        return [float(unit["entropy_score"]) for unit in eval_units]
    if axis == "none":
        tau = tau_map[0]
        return [-(tau - float(unit["score_top1"])) for unit in eval_units]
    if axis == "random":
        labels, _bounds = axis_bins(eval_units, axis, seed)
    else:
        labels = [assign_bin(axis_value(unit, axis), bounds) for unit in eval_units]
    return [-(tau_map[label] - float(unit["score_top1"])) for unit, label in zip(eval_units, labels)]


def aurc(units: list[dict[str, Any]], scores: list[float]) -> float:
    order = np.argsort(np.array(scores, dtype=np.float64), kind="mergesort")
    errors = np.array([0.0 if units[int(idx)]["correct"] else 1.0 for idx in order], dtype=np.float64)
    return float(np.mean(np.cumsum(errors) / np.arange(1, len(errors) + 1)))


def kendall_tau_from_scores(a: list[float], b: list[float]) -> float:
    order_a = np.argsort(np.array(a, dtype=np.float64), kind="mergesort")
    rank_b = np.empty(len(order_a), dtype=np.int64)
    order_b = np.argsort(np.array(b, dtype=np.float64), kind="mergesort")
    for rank, idx in enumerate(order_b):
        rank_b[int(idx)] = rank
    sequence = [int(rank_b[int(idx)]) for idx in order_a]
    inv = count_inversions(sequence)
    n = len(sequence)
    total = n * (n - 1) // 2
    if total == 0:
        return float("nan")
    return 1.0 - 2.0 * inv / total


def count_inversions(values: list[int]) -> int:
    def sort_count(seq: list[int]) -> tuple[list[int], int]:
        if len(seq) <= 1:
            return seq, 0
        mid = len(seq) // 2
        left, inv_left = sort_count(seq[:mid])
        right, inv_right = sort_count(seq[mid:])
        merged: list[int] = []
        i = j = inv_split = 0
        while i < len(left) and j < len(right):
            if left[i] <= right[j]:
                merged.append(left[i])
                i += 1
            else:
                merged.append(right[j])
                inv_split += len(left) - i
                j += 1
        merged.extend(left[i:])
        merged.extend(right[j:])
        return merged, inv_left + inv_right + inv_split

    return sort_count(values)[1]


def curve_at_retentions(units: list[dict[str, Any]], scores: list[float]) -> dict[float, tuple[float, float]]:
    order = np.argsort(np.array(scores, dtype=np.float64), kind="mergesort")
    out = {}
    for retention in RETENTIONS:
        n_keep = int(math.ceil(len(units) * retention))
        keep = order[:n_keep]
        err = float(np.mean([0.0 if units[int(idx)]["correct"] else 1.0 for idx in keep]))
        out[retention] = (err, selective_f1([units[int(idx)] for idx in keep], units))
    return out


def selective_f1(kept: list[dict[str, Any]], all_units: list[dict[str, Any]]) -> float:
    # Predicted-entity selective F1: precision is 1-error on retained
    # predictions; recall scales by the retained true positives over the
    # original number of gold entities only indirectly unavailable here.
    # For this diagnostic we report only the entity-level error curve in
    # the CSV; the paper table keeps the locked values from risk_coverage.py.
    del all_units
    p = float(np.mean([1.0 if unit["correct"] else 0.0 for unit in kept])) if kept else 0.0
    return p


def run() -> None:
    rows = load_rows(CACHE / "umt_t15_test.jsonl")
    indices = np.arange(len(rows), dtype=np.int64)
    axes = ["none", "random", "rel_clip", "v_delta", "msp", "entropy"]
    all_rows = []
    fold_rows = []
    bounds_records = []
    tau_records = []
    rank_records = []
    for seed in SEEDS:
        rng = np.random.default_rng(seed)
        perm = rng.permutation(indices)
        cal_idx = perm[: len(perm) // 2]
        eval_idx = perm[len(perm) // 2 :]
        cal_gold = make_gold_scores(rows, cal_idx)
        eval_units = make_pred_units(rows, eval_idx)
        global_tau_map, _ = tau_by_axis(cal_gold, "none", seed)
        global_scores = selector_scores(eval_units, "none", global_tau_map, [], seed)
        for axis in axes:
            if axis in {"msp", "entropy"}:
                scores = selector_scores(eval_units, axis, {}, [], seed)
                bounds = []
                tau_map = {}
            else:
                tau_map, bounds = tau_by_axis(cal_gold, axis, seed)
                scores = selector_scores(eval_units, axis, tau_map, bounds, seed)
                for label, tau in sorted(tau_map.items()):
                    tau_records.append({"seed": seed, "axis": axis, "bin": label, "tau": tau})
            fold_aurc = aurc(eval_units, scores)
            rank_tau = 1.0 if axis in {"none", "msp"} else kendall_tau_from_scores(global_scores, scores)
            rank_records.append({"seed": seed, "axis": axis, "kendall_tau_vs_none": rank_tau})
            fold_rows.append({"seed": seed, "axis": axis, "aurc": fold_aurc})
            for idx, bound in enumerate(bounds):
                bounds_records.append({"seed": seed, "axis": axis, "bound_idx": idx, "bound": bound})
            curve = curve_at_retentions(eval_units, scores)
            for retention, (err, _sel_f1) in curve.items():
                all_rows.append({"seed": seed, "axis": axis, "retention": retention, "error": err, "aurc": fold_aurc})

    write_csv(CACHE / "mondrian_slack_risk.csv", all_rows)
    write_csv(CACHE / "mondrian_slack_risk_folds.csv", fold_rows)
    write_csv(CACHE / "mondrian_slack_bounds.csv", bounds_records)
    write_csv(CACHE / "mondrian_slack_tau.csv", tau_records)
    write_csv(CACHE / "mondrian_slack_rank.csv", rank_records)
    summarize(fold_rows, all_rows, tau_records, rank_records)


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def summarize(
    fold_rows: list[dict[str, Any]],
    curve_rows: list[dict[str, Any]],
    tau_records: list[dict[str, Any]],
    rank_records: list[dict[str, Any]],
) -> None:
    by_axis: dict[str, list[float]] = defaultdict(list)
    for row in fold_rows:
        by_axis[row["axis"]].append(float(row["aurc"]))
    lines = ["Mondrian slack risk summary", "", "AURC mean±sd over 20 splits"]
    for axis in ["none", "random", "rel_clip", "v_delta", "msp", "entropy"]:
        vals = np.array(by_axis[axis], dtype=np.float64)
        lines.append(f"  {axis}: {float(vals.mean()):.6f} ± {float(vals.std(ddof=1)):.6f}")
    lines.append("")
    base = np.array(by_axis["none"], dtype=np.float64)
    for axis in ["random", "rel_clip", "v_delta", "msp", "entropy"]:
        vals = np.array(by_axis[axis], dtype=np.float64)
        diff = vals - base
        lines.append(
            f"  delta {axis}-none: mean={float(diff.mean()):.6f} sd={float(diff.std(ddof=1)):.6f}"
        )
    v_diff = np.array(by_axis["v_delta"], dtype=np.float64) - base
    se = float(v_diff.std(ddof=1) / math.sqrt(len(v_diff)))
    ci_low = float(v_diff.mean() - 2.093 * se)
    ci_high = float(v_diff.mean() + 2.093 * se)
    lines.append(f"  delta v_delta-none 95% paired CI: [{ci_low:.8f}, {ci_high:.8f}]")
    lines.append("")
    lines.append("Tau by calibration axis")
    for axis in ["none", "random", "rel_clip", "v_delta"]:
        records = [row for row in tau_records if row["axis"] == axis]
        by_bin: dict[int, list[float]] = defaultdict(list)
        for row in records:
            by_bin[int(row["bin"])].append(float(row["tau"]))
        parts = []
        for bin_id in sorted(by_bin):
            vals = np.array(by_bin[bin_id], dtype=np.float64)
            parts.append(f"bin{bin_id}:{float(vals.mean()):.6f}±{float(vals.std(ddof=1)):.6f}")
        lines.append(f"  {axis}: " + ", ".join(parts))
    lines.append("")
    lines.append("Kendall tau vs global slack ranking")
    for axis in ["random", "rel_clip", "v_delta", "msp", "entropy"]:
        vals = np.array(
            [float(row["kendall_tau_vs_none"]) for row in rank_records if row["axis"] == axis],
            dtype=np.float64,
        )
        lines.append(f"  {axis}: {float(vals.mean()):.6f} ± {float(vals.std(ddof=1)):.6f}")
    lines.append("")
    lines.append("Mean error by retention")
    for axis in ["none", "random", "rel_clip", "v_delta", "msp", "entropy"]:
        parts = []
        for retention in RETENTIONS:
            vals = [
                float(row["error"])
                for row in curve_rows
                if row["axis"] == axis and abs(float(row["retention"]) - retention) < 1e-12
            ]
            parts.append(f"{retention:.1f}:{float(np.mean(vals)):.4f}")
        lines.append(f"  {axis}: " + ", ".join(parts))
    (CACHE / "mondrian_slack_risk_summary.out").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    run()
