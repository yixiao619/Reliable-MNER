from __future__ import annotations

import csv
import json
import math
import os
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

os.environ.setdefault("MPLCONFIGDIR", str(Path("/tmp/matplotlib-codex")))

try:
    from cp.axis_control import (
        BACKBONES,
        SEEDS,
        aggregate_folds,
        fixed_axis_labels,
        load_jsonl,
        random_labels_like,
        run_protocol,
    )
    from cp.cp_core import conformal_quantile
    from cp.entity_cp import ENTITY_TYPES, class_probabilities, entity_nc, entity_prediction_set, entity_probability_map
except ModuleNotFoundError:
    from axis_control import BACKBONES, SEEDS, aggregate_folds, fixed_axis_labels, load_jsonl, random_labels_like, run_protocol
    from cp_core import conformal_quantile
    from entity_cp import ENTITY_TYPES, class_probabilities, entity_nc, entity_prediction_set, entity_probability_map


ROOT = Path(__file__).resolve().parents[1]
TARGETS = [0.90, 0.95]
AXES = ["random", "rel_clip", "sent_len", "v_delta", "msp", "entropy", "margin"]
STRATEGIES = ["marginal", *AXES]


class Unit:
    def __init__(self, row_idx: int, score: float, gold_type: str, probs: dict[str, float], axes: dict[str, float]) -> None:
        self.row_idx = row_idx
        self.score = score
        self.gold_type = gold_type
        self.probs = probs
        self.topk = None
        self.axes = axes


def entropy_from_probs(probs: dict[str, float]) -> float:
    arr = np.array([max(0.0, float(probs[label])) for label in ENTITY_TYPES], dtype=np.float64)
    total = float(arr.sum())
    if total <= 0.0:
        return 0.0
    arr = arr / total
    arr = arr[arr > 0.0]
    return float(-(arr * np.log(arr)).sum() / math.log(len(ENTITY_TYPES)))


def margin_from_probs(probs: dict[str, float]) -> float:
    vals = sorted((float(probs[label]) for label in ENTITY_TYPES), reverse=True)
    return vals[0] - vals[1]


def read_rows(path: Path) -> list[dict[str, Any]]:
    rows = load_jsonl(path)
    for row in rows:
        row["_gold_entities_tuple"] = [tuple(item) for item in row["gold_entities"]]
        row["_mm_ent_probs"] = entity_probability_map(row["topk_mm"])
    return rows


def build_units(rows: list[dict[str, Any]]) -> list[Unit]:
    units: list[Unit] = []
    for row_idx, row in enumerate(rows):
        for start, end, ent_type in row["_gold_entities_tuple"]:
            span = (int(start), int(end))
            probs = class_probabilities(row["_mm_ent_probs"], span)
            units.append(
                Unit(
                    row_idx=row_idx,
                    score=entity_nc(probs, str(ent_type), "nc1"),
                    gold_type=str(ent_type),
                    probs=probs,
                    axes={
                        "rel_clip": float(row.get("rel_clip") or 0.0),
                        "sent_len": float(row["sent_len"]),
                        "v_delta": float(row["v_delta"]),
                        "msp": 1.0 - max(probs.values()) if probs else 1.0,
                        "entropy": entropy_from_probs(probs),
                        "margin": margin_from_probs(probs),
                    },
                )
            )
    return units


def covered(unit: Unit, tau: float) -> bool:
    pred = entity_prediction_set(unit.probs, "nc1", {label: tau for label in ENTITY_TYPES})
    return unit.gold_type in pred


def thresholds_by_label(units: list[Unit], cal_indices: np.ndarray, labels: list[str], target: float) -> dict[str, float]:
    scores: dict[str, list[float]] = defaultdict(list)
    for idx in cal_indices:
        scores[labels[int(idx)]].append(units[int(idx)].score)
    return {label: conformal_quantile(vals, target) for label, vals in scores.items() if vals}


def evaluate_strategy_fold(
    units: list[Unit],
    cal_indices: np.ndarray,
    eval_indices: np.ndarray,
    target: float,
    cal_labels: list[str] | None,
    eval_v_labels: list[str],
    eval_msp_labels: list[str],
) -> dict[str, Any]:
    tau_global = conformal_quantile([units[int(idx)].score for idx in cal_indices], target)
    if cal_labels is None:
        tau_for_eval = {int(idx): tau_global for idx in eval_indices}
    else:
        tau_by_label = thresholds_by_label(units, cal_indices, cal_labels, target)
        tau_for_eval = {int(idx): tau_by_label.get(cal_labels[int(idx)], tau_global) for idx in eval_indices}

    coverage: list[float] = []
    sizes: list[float] = []
    by_v: dict[str, list[float]] = defaultdict(list)
    by_msp: dict[str, list[float]] = defaultdict(list)
    for idx_raw in eval_indices:
        idx = int(idx_raw)
        unit = units[idx]
        tau = tau_for_eval[idx]
        pred = entity_prediction_set(unit.probs, "nc1", {label: tau for label in ENTITY_TYPES})
        ok = float(unit.gold_type in pred)
        coverage.append(ok)
        sizes.append(float(len(pred)))
        by_v[eval_v_labels[idx]].append(ok)
        by_msp[eval_msp_labels[idx]].append(ok)

    cov_v = {label: float(np.mean(vals)) for label, vals in by_v.items() if vals}
    cov_msp = {label: float(np.mean(vals)) for label, vals in by_msp.items() if vals}
    return {
        "coverage": float(np.mean(coverage)),
        "size": float(np.mean(sizes)),
        "max_dev_v": max(abs(val - target) for val in cov_v.values()),
        "max_dev_msp": max(abs(val - target) for val in cov_msp.values()),
        "coverage_by_v": cov_v,
        "coverage_by_msp": cov_msp,
    }


def strategy_labels(units: list[Unit], strategy: str, seed: int | None = None) -> list[str] | None:
    if strategy == "marginal":
        return None
    if strategy == "random":
        reference, _ = fixed_axis_labels(units, "v_delta", 3)
        return random_labels_like(reference, seed or 0)
    labels, _ = fixed_axis_labels(units, strategy, 3)
    return labels


def run_strategy(units: list[Unit], strategy: str, target: float) -> dict[str, Any]:
    n = len(units)
    indices = np.arange(n, dtype=np.int64)
    eval_v_labels, _ = fixed_axis_labels(units, "v_delta", 3)
    eval_msp_labels, _ = fixed_axis_labels(units, "msp", 3)
    folds = []
    for seed in SEEDS:
        rng = np.random.default_rng(seed)
        perm = rng.permutation(indices)
        cal_indices = perm[: n // 2]
        eval_indices = perm[n // 2 :]
        cal_labels = strategy_labels(units, strategy, seed)
        folds.append(evaluate_strategy_fold(units, cal_indices, eval_indices, target, cal_labels, eval_v_labels, eval_msp_labels))
    return {
        "coverage": float(np.mean([fold["coverage"] for fold in folds])),
        "size": float(np.mean([fold["size"] for fold in folds])),
        "max_dev_v": float(np.mean([fold["max_dev_v"] for fold in folds])),
        "max_dev_msp": float(np.mean([fold["max_dev_msp"] for fold in folds])),
    }


def ks_2sample(xs: list[float], ys: list[float]) -> float:
    a = np.sort(np.asarray(xs, dtype=np.float64))
    b = np.sort(np.asarray(ys, dtype=np.float64))
    if a.size == 0 or b.size == 0:
        return float("nan")
    values = np.sort(np.concatenate([a, b]))
    cdf_a = np.searchsorted(a, values, side="right") / a.size
    cdf_b = np.searchsorted(b, values, side="right") / b.size
    return float(np.max(np.abs(cdf_a - cdf_b)))


def axis_ks_drift(units: list[Unit], axis: str) -> tuple[float, float]:
    n = len(units)
    indices = np.arange(n, dtype=np.int64)
    drifts = []
    for seed in SEEDS:
        rng = np.random.default_rng(seed)
        perm = rng.permutation(indices)
        cal_indices = perm[: n // 2]
        if axis == "random":
            reference, _ = fixed_axis_labels([units[int(idx)] for idx in cal_indices], "v_delta", 3)
            labels = random_labels_like(reference, seed)
        else:
            labels, _ = fixed_axis_labels([units[int(idx)] for idx in cal_indices], axis, 3)
        grouped: dict[str, list[float]] = defaultdict(list)
        for idx, label in zip(cal_indices, labels):
            grouped[label].append(units[int(idx)].score)
        labels_sorted = sorted(grouped)
        best = 0.0
        for i, left in enumerate(labels_sorted):
            for right in labels_sorted[i + 1 :]:
                best = max(best, ks_2sample(grouped[left], grouped[right]))
        drifts.append(best)
    return float(np.mean(drifts)), float(np.std(drifts, ddof=1))


def run() -> None:
    records: list[dict[str, Any]] = []
    summary: list[str] = []
    for backbone, rel_path in BACKBONES.items():
        units = build_units(read_rows(ROOT / rel_path))
        summary.append(f"{backbone}: n_entities={len(units)}")
        for target in TARGETS:
            summary.append(f"  target={target:.2f}")
            summary.append("  axis diagnostics: axis cov_dev KS_drift")
            for axis in AXES:
                if axis == "random":
                    labels, _ = fixed_axis_labels(units, "v_delta", 3)
                    folds = run_protocol(
                        units,
                        "entity",
                        target,
                        eval_labels=labels,
                        cal_labels=None,
                        ordered_cal_labels=None,
                        random_eval=True,
                        reference_labels_for_random=labels,
                    )
                else:
                    labels, _ = fixed_axis_labels(units, axis, 3)
                    folds = run_protocol(
                        units,
                        "entity",
                        target,
                        eval_labels=labels,
                        cal_labels=None,
                        ordered_cal_labels=None,
                    )
                cov_dev = aggregate_folds(folds, target)["max_dev"]
                ks_mean, ks_std = axis_ks_drift(units, axis)
                records.append(
                    {
                        "task": "axis_diagnostic",
                        "backbone": backbone,
                        "target": target,
                        "axis": axis,
                        "coverage": "",
                        "size": "",
                        "max_dev_v": "",
                        "max_dev_msp": "",
                        "cov_dev": cov_dev,
                        "ks_mean": ks_mean,
                        "ks_std": ks_std,
                    }
                )
                summary.append(f"    {axis}\t{cov_dev:.4f}\t{ks_mean:.4f}±{ks_std:.4f}")
            summary.append("  strategy comparison: strategy coverage size dev_v dev_msp")
            for strategy in STRATEGIES:
                result = run_strategy(units, strategy, target)
                records.append(
                    {
                        "task": "strategy",
                        "backbone": backbone,
                        "target": target,
                        "axis": strategy,
                        "coverage": result["coverage"],
                        "size": result["size"],
                        "max_dev_v": result["max_dev_v"],
                        "max_dev_msp": result["max_dev_msp"],
                        "cov_dev": "",
                        "ks_mean": "",
                        "ks_std": "",
                    }
                )
                summary.append(
                    f"    {strategy}\t{result['coverage']:.4f}\t{result['size']:.3f}\t"
                    f"{result['max_dev_v']:.4f}\t{result['max_dev_msp']:.4f}"
                )
        summary.append("")

    out_csv = ROOT / "cache/axis_uncertainty_baselines.csv"
    out_summary = ROOT / "cache/axis_uncertainty_baselines_summary.out"
    with out_csv.open("w", encoding="utf-8", newline="") as f:
        fieldnames = ["task", "backbone", "target", "axis", "coverage", "size", "max_dev_v", "max_dev_msp", "cov_dev", "ks_mean", "ks_std"]
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(records)
    out_summary.write_text("\n".join(summary), encoding="utf-8")
    print(out_summary.read_text(encoding="utf-8"))


if __name__ == "__main__":
    run()
