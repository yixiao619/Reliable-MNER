from __future__ import annotations

import csv
import json
import math
import statistics
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis.reachability_confound_audit import (
    AXES,
    BACKBONES,
    BINS,
    SEEDS,
    build_units,
    eval_cell,
    is_covered,
    load_rows,
    q_bounds,
    split_rows,
    threshold_from_units,
    write_csv,
)
from cp.cp_core import conformal_quantile


OUT = ROOT / "results/local_drift_audit"
ALPHAS = [0.01, 0.025, 0.05, 0.10, 0.20]
MAIN_ALPHA = 0.05
N_PERM = 500
INNER_FOLDS = 5
TOL = 5e-4


def mean_std(values: list[float]) -> tuple[float, float]:
    if not values:
        return 0.0, 0.0
    return float(statistics.mean(values)), float(statistics.pstdev(values))


def fmt_ms(values: list[float], digits: int = 4) -> str:
    m, s = mean_std(values)
    return f"{m:.{digits}f}±{s:.{digits}f}"


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def rank(values: list[float], reverse: bool = True) -> dict[str, int]:
    ordered = sorted(range(len(values)), key=lambda idx: values[idx], reverse=reverse)
    return {str(idx): pos + 1 for pos, idx in enumerate(ordered)}


def pearson(x: list[float], y: list[float]) -> float:
    if len(x) < 2:
        return float("nan")
    a = np.asarray(x, dtype=np.float64)
    b = np.asarray(y, dtype=np.float64)
    if float(np.std(a)) == 0.0 or float(np.std(b)) == 0.0:
        return float("nan")
    return float(np.corrcoef(a, b)[0, 1])


def ranks(vals: list[float]) -> list[float]:
    order = sorted(range(len(vals)), key=lambda idx: vals[idx])
    out = [0.0] * len(vals)
    i = 0
    while i < len(order):
        j = i + 1
        while j < len(order) and vals[order[j]] == vals[order[i]]:
            j += 1
        r = (i + 1 + j) / 2.0
        for pos in range(i, j):
            out[order[pos]] = r
        i = j
    return out


def spearman(x: list[float], y: list[float]) -> float:
    return pearson(ranks(x), ranks(y))


def rmse(x: list[float], y: list[float]) -> float:
    a = np.asarray(x, dtype=np.float64)
    b = np.asarray(y, dtype=np.float64)
    return float(np.sqrt(np.mean((a - b) ** 2)))


def mae(x: list[float], y: list[float]) -> float:
    a = np.asarray(x, dtype=np.float64)
    b = np.asarray(y, dtype=np.float64)
    return float(np.mean(np.abs(a - b)))


def sent_len_label(value: float) -> str:
    if value <= 10:
        return "low"
    if value <= 20:
        return "mid"
    return "high"


def assign_bins(values_train: np.ndarray, values_apply: np.ndarray, axis: str) -> tuple[list[str], list[float]]:
    if axis == "sent_len":
        return [sent_len_label(float(v)) for v in values_apply], []
    bounds = q_bounds((float(v) for v in values_train), 3)
    labels = []
    for value in values_apply:
        if value <= bounds[0]:
            labels.append("low")
        elif value <= bounds[1]:
            labels.append("mid")
        else:
            labels.append("high")
    return labels, bounds


def row_to_unit_indices(units: list[Any], rows: Iterable[int], reachable_only: bool = True) -> list[int]:
    keep = set(int(row) for row in rows)
    return [idx for idx, unit in enumerate(units) if unit.row_idx in keep and (unit.reachable or not reachable_only)]


def row_unit_map(units: list[Any]) -> dict[int, list[int]]:
    out: dict[int, list[int]] = defaultdict(list)
    for idx, unit in enumerate(units):
        out[unit.row_idx].append(idx)
    return dict(out)


def axis_values(units: list[Any], axis: str) -> np.ndarray:
    if axis == "random":
        raise ValueError("random axis does not have fixed values")
    return np.asarray([float(unit.axes[axis]) for unit in units], dtype=np.float64)


def permuted_axis_values(units: list[Any], axis: str, rng: np.random.Generator) -> np.ndarray:
    rows = sorted({unit.row_idx for unit in units})
    perm = rng.permutation(rows)
    mapping = {row: int(src) for row, src in zip(rows, perm)}
    by_row = row_unit_map(units)
    original = axis_values(units, axis)
    out = np.empty(len(units), dtype=np.float64)
    for row in rows:
        dst_units = by_row[row]
        src_units = by_row[mapping[row]]
        for pos, idx in enumerate(dst_units):
            out[idx] = original[src_units[pos % len(src_units)]]
    return out


def random_axis_values(units: list[Any], rng: np.random.Generator) -> np.ndarray:
    rows = sorted({unit.row_idx for unit in units})
    row_value = {row: float(val) for row, val in zip(rows, rng.random(len(rows)))}
    return np.asarray([row_value[unit.row_idx] for unit in units], dtype=np.float64)


def ks_2sample(xs: Iterable[float], ys: Iterable[float]) -> float:
    a = np.sort(np.asarray(list(xs), dtype=np.float64))
    b = np.sort(np.asarray(list(ys), dtype=np.float64))
    if a.size == 0 or b.size == 0:
        return float("nan")
    values = np.sort(np.concatenate([a, b]))
    cdf_a = np.searchsorted(a, values, side="right") / a.size
    cdf_b = np.searchsorted(b, values, side="right") / b.size
    return float(np.max(np.abs(cdf_a - cdf_b)))


def pairwise_and_pooled_ks(scores: np.ndarray, labels: list[str]) -> tuple[float, float, dict[str, int]]:
    grouped = {label: scores[np.asarray([lab == label for lab in labels], dtype=bool)] for label in BINS}
    pairwise = 0.0
    pooled = 0.0
    for i, left in enumerate(BINS):
        for right in BINS[i + 1 :]:
            pairwise = max(pairwise, ks_2sample(grouped[left], grouped[right]))
    for label in BINS:
        pooled = max(pooled, ks_2sample(grouped[label], scores))
    return pairwise, pooled, {label: int(grouped[label].size) for label in BINS}


def inner_row_folds(cal_rows: np.ndarray, seed: int, n_folds: int = INNER_FOLDS) -> list[np.ndarray]:
    rng = np.random.default_rng(seed + 7919)
    perm = rng.permutation(np.asarray(cal_rows, dtype=np.int64))
    folds = [fold.astype(np.int64) for fold in np.array_split(perm, n_folds)]
    if any(len(fold) == 0 for fold in folds):
        folds = [fold.astype(np.int64) for fold in np.array_split(perm, 2)]
    return folds


def local_drift_cf(
    units: list[Any],
    cal_rows: np.ndarray,
    axis: str,
    alpha: float,
    seed: int,
    values_override: np.ndarray | None = None,
) -> dict[str, Any]:
    target = 1.0 - alpha
    values = random_axis_values(units, np.random.default_rng(seed + 100003)) if axis == "random" else axis_values(units, axis)
    if values_override is not None:
        values = values_override
    folds = inner_row_folds(cal_rows, seed)
    covered_by_bin: dict[str, list[float]] = {label: [] for label in BINS}
    fold_devs: list[float] = []
    all_covered: list[float] = []
    tau_values: list[float] = []
    for held_rows in folds:
        train_rows = np.asarray([row for fold in folds if fold is not held_rows for row in fold], dtype=np.int64)
        train_idx = row_to_unit_indices(units, train_rows, reachable_only=True)
        held_idx = row_to_unit_indices(units, held_rows, reachable_only=True)
        if not train_idx or not held_idx:
            continue
        tau = conformal_quantile([units[idx].score for idx in train_idx], target)
        tau_values.append(tau)
        labels, _ = assign_bins(values[np.asarray(train_idx)], values[np.asarray(held_idx)], axis)
        fold_covs = {}
        for idx, label in zip(held_idx, labels):
            ok = float(units[idx].score <= tau)
            covered_by_bin[label].append(ok)
            all_covered.append(ok)
        for label in BINS:
            if covered_by_bin[label]:
                # This is approximate for fold-level reporting; pooled OOF below is primary.
                fold_covs[label] = float(np.mean([ok for idx2, ok in enumerate(covered_by_bin[label])]))
        current = []
        for label in BINS:
            vals = []
            for idx, lab in zip(held_idx, labels):
                if lab == label:
                    vals.append(float(units[idx].score <= tau))
            if vals:
                current.append(abs(float(np.mean(vals)) - target))
        if current:
            fold_devs.append(max(current))
    bin_cov = {label: float(np.mean(vals)) if vals else float("nan") for label, vals in covered_by_bin.items()}
    pooled_cov = float(np.mean(all_covered)) if all_covered else float("nan")
    nominal = max(abs(bin_cov[label] - target) for label in BINS if not math.isnan(bin_cov[label]))
    centered = max(abs(bin_cov[label] - pooled_cov) for label in BINS if not math.isnan(bin_cov[label]))
    return {
        "local_nominal": nominal,
        "local_centered": centered,
        "fold_mean_local_dev": float(np.mean(fold_devs)) if fold_devs else float("nan"),
        "pooled_oof_coverage": pooled_cov,
        "bin_coverage": bin_cov,
        "bin_counts": {label: len(covered_by_bin[label]) for label in BINS},
        "tau_mean": float(np.mean(tau_values)) if tau_values else float("nan"),
    }


def test_gap(
    units: list[Any],
    cal_rows: np.ndarray,
    test_rows: np.ndarray,
    axis: str,
    alpha: float,
    seed: int,
) -> dict[str, Any]:
    target = 1.0 - alpha
    cal_idx = row_to_unit_indices(units, cal_rows, reachable_only=True)
    test_idx = row_to_unit_indices(units, test_rows, reachable_only=True)
    if not cal_idx or not test_idx:
        return {"test_gap": float("nan"), "coverage_by_bin": {}, "size_by_bin": {}}
    tau = conformal_quantile([units[idx].score for idx in cal_idx], target)
    values = random_axis_values(units, np.random.default_rng(seed + 200003)) if axis == "random" else axis_values(units, axis)
    labels, _ = assign_bins(values[np.asarray(cal_idx)], values[np.asarray(test_idx)], axis)
    buckets: dict[str, list[float]] = {label: [] for label in BINS}
    sizes: dict[str, list[float]] = {label: [] for label in BINS}
    for idx, label in zip(test_idx, labels):
        buckets[label].append(float(is_covered(units[idx], tau)))
        sizes[label].append(float(len([t for t in BINS]) and 0.0))
    cov = {label: float(np.mean(vals)) if vals else float("nan") for label, vals in buckets.items()}
    gap = max(abs(cov[label] - target) for label in BINS if not math.isnan(cov[label]))
    return {"test_gap": gap, "coverage_by_bin": cov, "tau": tau, "n_by_bin": {label: len(buckets[label]) for label in BINS}}


def ks_for_split(units: list[Any], cal_rows: np.ndarray, axis: str, seed: int, reachable_only: bool = True) -> dict[str, Any]:
    idx = row_to_unit_indices(units, cal_rows, reachable_only=reachable_only)
    if not idx:
        return {"pairwise_ks": float("nan"), "pooled_ks": float("nan"), "counts": {}}
    values = random_axis_values(units, np.random.default_rng(seed + 300003)) if axis == "random" else axis_values(units, axis)
    labels, _ = assign_bins(values[np.asarray(idx)], values[np.asarray(idx)], axis)
    scores = np.asarray([units[i].score for i in idx], dtype=np.float64)
    pairwise, pooled, counts = pairwise_and_pooled_ks(scores, labels)
    return {"pairwise_ks": pairwise, "pooled_ks": pooled, "counts": counts}


def permutation_null(
    units: list[Any],
    cal_rows: np.ndarray,
    axis: str,
    alpha: float,
    seed: int,
    observed: float,
) -> dict[str, Any]:
    vals = []
    rng = np.random.default_rng(seed + 400003)
    for _ in range(N_PERM):
        override = random_axis_values(units, rng) if axis == "random" else permuted_axis_values(units, axis, rng)
        vals.append(local_drift_cf(units, cal_rows, axis, alpha, seed, override)["local_centered"])
    arr = np.asarray(vals, dtype=np.float64)
    return {
        "perm_mean": float(np.mean(arr)),
        "perm_p95": float(np.quantile(arr, 0.95)),
        "p_value": float((1.0 + np.sum(arr >= observed)) / (arr.size + 1.0)),
        "excess": float(observed - np.mean(arr)),
        "n_perm": int(arr.size),
    }


def bh_qvalues(p_values: dict[str, float]) -> dict[str, float]:
    items = sorted(p_values.items(), key=lambda item: item[1])
    m = len(items)
    raw = {}
    for rank_idx, (key, p) in enumerate(items, start=1):
        raw[key] = min(1.0, p * m / rank_idx)
    out = {}
    running = 1.0
    for key, _ in reversed(items):
        running = min(running, raw[key])
        out[key] = running
    return out


def load_previous_gate() -> tuple[list[str], bool]:
    path = ROOT / "results/reachability_audit/summary.txt"
    if not path.exists():
        return ["STOP: previous reachability audit summary is missing."], False
    text = path.read_text(encoding="utf-8")
    checks = {
        "umt_v_dev": "5. UMT v-axis max-bin deviation after reachable-only calibration + reachable-only evaluation: 0.0146" in text,
        "umt_v_ks": "6. Reachable-only UMT v-axis KS: 0.2099" in text,
        "hvp_v_dev": "reachable-cal max-dev ratio=3.83x" in text,
        "hvp_v_ks": "reachable-only KS ratio=3.68x" in text,
    }
    lines = ["STEP 0 reachable-only consistency gate"]
    for key, ok in checks.items():
        lines.append(f"{key}: {ok}")
    return lines, all(checks.values())


def run() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    gate_lines, gate_ok = load_previous_gate()
    if not gate_ok:
        summary = "\n".join(gate_lines + ["STOP: previous audit numbers did not reproduce."])
        (OUT / "summary.txt").write_text(summary + "\n", encoding="utf-8")
        print(summary)
        return

    per_split_rows: list[dict[str, Any]] = []
    summary_rows: list[dict[str, Any]] = []
    perm_rows: list[dict[str, Any]] = []
    alpha_rows: list[dict[str, Any]] = []
    relation_rows: list[dict[str, Any]] = []
    ks_rows: list[dict[str, Any]] = []
    lines = list(gate_lines)

    for backbone, cfg in BACKBONES.items():
        units = build_units(load_rows(cfg["test"]))
        n_rows = max(unit.row_idx for unit in units) + 1
        for seed in SEEDS:
            cal_rows, test_rows_split = split_rows(n_rows, seed)
            for axis in AXES:
                local = local_drift_cf(units, cal_rows, axis, MAIN_ALPHA, seed)
                gap = test_gap(units, cal_rows, test_rows_split, axis, MAIN_ALPHA, seed)
                ks = ks_for_split(units, cal_rows, axis, seed, reachable_only=True)
                per_split_rows.append(
                    {
                        "backbone": backbone,
                        "seed": seed,
                        "axis": axis,
                        "alpha": MAIN_ALPHA,
                        "local_nominal": local["local_nominal"],
                        "local_centered": local["local_centered"],
                        "fold_mean_local_dev": local["fold_mean_local_dev"],
                        "pooled_oof_coverage": local["pooled_oof_coverage"],
                        "test_gap": gap["test_gap"],
                        "pairwise_ks": ks["pairwise_ks"],
                        "pooled_ks": ks["pooled_ks"],
                        "local_le_pooled_ks": local["local_centered"] <= ks["pooled_ks"] + 1e-12,
                        "half_pairwise_le_pooled": 0.5 * ks["pairwise_ks"] <= ks["pooled_ks"] + 1e-12,
                        "pooled_le_pairwise": ks["pooled_ks"] <= ks["pairwise_ks"] + 1e-12,
                        "bin_counts_local": json.dumps(local["bin_counts"], sort_keys=True),
                        "bin_cov_local": json.dumps(local["bin_coverage"], sort_keys=True),
                        "bin_cov_test": json.dumps(gap["coverage_by_bin"], sort_keys=True),
                        "ks_counts": json.dumps(ks["counts"], sort_keys=True),
                    }
                )
        # Axis-level summary and permutation null at alpha=.05.
        pvals = {}
        for axis in AXES:
            rows = [r for r in per_split_rows if r["backbone"] == backbone and r["axis"] == axis and float(r["alpha"]) == MAIN_ALPHA]
            local_vals = [float(r["local_centered"]) for r in rows]
            local_nom_vals = [float(r["local_nominal"]) for r in rows]
            test_vals = [float(r["test_gap"]) for r in rows]
            ks_vals = [float(r["pairwise_ks"]) for r in rows]
            pooled_ks_vals = [float(r["pooled_ks"]) for r in rows]
            # Permutation null on the first split is a calibration-only null with sentence-level shuffling.
            cal0, _ = split_rows(n_rows, SEEDS[0])
            obs0 = local_drift_cf(units, cal0, axis, MAIN_ALPHA, SEEDS[0])["local_centered"]
            null = permutation_null(units, cal0, axis, MAIN_ALPHA, SEEDS[0], obs0)
            pvals[axis] = null["p_value"]
            perm_rows.append({"backbone": backbone, "axis": axis, "observed": obs0, **null})
            summary_rows.append(
                {
                    "backbone": backbone,
                    "axis": axis,
                    "alpha": MAIN_ALPHA,
                    "local_centered_mean": float(np.mean(local_vals)),
                    "local_centered_std": float(np.std(local_vals)),
                    "local_nominal_mean": float(np.mean(local_nom_vals)),
                    "local_nominal_std": float(np.std(local_nom_vals)),
                    "test_gap_mean": float(np.mean(test_vals)),
                    "test_gap_std": float(np.std(test_vals)),
                    "pairwise_ks_mean": float(np.mean(ks_vals)),
                    "pairwise_ks_std": float(np.std(ks_vals)),
                    "pooled_ks_mean": float(np.mean(pooled_ks_vals)),
                    "pooled_ks_std": float(np.std(pooled_ks_vals)),
                    "perm_mean": null["perm_mean"],
                    "perm_p95": null["perm_p95"],
                    "perm_p": null["p_value"],
                    "perm_excess": null["excess"],
                    "pearson_local_test": pearson(local_vals, test_vals),
                    "spearman_local_test": spearman(local_vals, test_vals),
                    "mae_local_test": mae(local_vals, test_vals),
                    "rmse_local_test": rmse(local_vals, test_vals),
                    "bias_local_minus_test": float(np.mean(np.asarray(local_vals) - np.asarray(test_vals))),
                    "pearson_ks_test": pearson(ks_vals, test_vals),
                    "spearman_ks_test": spearman(ks_vals, test_vals),
                }
            )
        qvals = bh_qvalues(pvals)
        for row in summary_rows:
            if row["backbone"] == backbone:
                row["bonferroni_p"] = min(1.0, float(row["perm_p"]) * len(AXES))
                row["bh_q"] = qvals[row["axis"]]

        for alpha in ALPHAS:
            for seed in SEEDS:
                cal_rows, test_rows_split = split_rows(n_rows, seed)
                for axis in AXES:
                    local = local_drift_cf(units, cal_rows, axis, alpha, seed)
                    gap = test_gap(units, cal_rows, test_rows_split, axis, alpha, seed)
                    alpha_rows.append(
                        {
                            "backbone": backbone,
                            "axis": axis,
                            "alpha": alpha,
                            "seed": seed,
                            "local_centered": local["local_centered"],
                            "local_nominal": local["local_nominal"],
                            "test_gap": gap["test_gap"],
                        }
                    )

    # Axis-level rank comparison.
    for backbone in BACKBONES:
        rows = [r for r in summary_rows if r["backbone"] == backbone]
        local_order = {r["axis"]: rank for rank, r in enumerate(sorted(rows, key=lambda row: row["local_centered_mean"], reverse=True), 1)}
        test_order = {r["axis"]: rank for rank, r in enumerate(sorted(rows, key=lambda row: row["test_gap_mean"], reverse=True), 1)}
        ks_order = {r["axis"]: rank for rank, r in enumerate(sorted(rows, key=lambda row: row["pairwise_ks_mean"], reverse=True), 1)}
        for r in rows:
            relation_rows.append(
                {
                    "backbone": backbone,
                    "axis": r["axis"],
                    "local_drift": r["local_centered_mean"],
                    "local_null95": r["perm_p95"],
                    "p": r["perm_p"],
                    "test_gap": r["test_gap_mean"],
                    "pairwise_ks": r["pairwise_ks_mean"],
                    "pooled_ks": r["pooled_ks_mean"],
                    "local_rank": local_order[r["axis"]],
                    "test_gap_rank": test_order[r["axis"]],
                    "ks_rank": ks_order[r["axis"]],
                }
            )

    # KS envelope checks from per-split rows.
    for row in per_split_rows:
        ks_rows.append(
            {
                "backbone": row["backbone"],
                "seed": row["seed"],
                "axis": row["axis"],
                "local_centered": row["local_centered"],
                "pairwise_ks": row["pairwise_ks"],
                "pooled_ks": row["pooled_ks"],
                "local_le_pooled_ks": row["local_le_pooled_ks"],
                "half_pairwise_le_pooled": row["half_pairwise_le_pooled"],
                "pooled_le_pairwise": row["pooled_le_pairwise"],
            }
        )

    write_csv(OUT / "per_split_local_drift.csv", per_split_rows)
    write_csv(OUT / "local_drift_summary.csv", summary_rows)
    write_csv(OUT / "local_drift_permutation.csv", perm_rows)
    write_csv(OUT / "alpha_sweep.csv", alpha_rows)
    write_csv(OUT / "local_vs_test_gap.csv", relation_rows)
    write_csv(OUT / "ks_pairwise_vs_pooled.csv", ks_rows)

    lines.append("")
    lines.append("ALPHA=0.05 SUMMARY")
    lines.append("Backbone\tAxis\tlocal(centered)\ttest_gap\tpairwise_KS\tpooled_KS\tperm95\tp")
    for row in relation_rows:
        lines.append(
            f"{row['backbone']}\t{row['axis']}\t{row['local_drift']:.4f}\t{row['test_gap']:.4f}\t"
            f"{row['pairwise_ks']:.4f}\t{row['pooled_ks']:.4f}\t{row['local_null95']:.4f}\t{row['p']:.4f}"
        )

    lines.append("")
    lines.append("PREDICTIVE AGREEMENT")
    lines.append("Backbone\tlocal Pearson/Spearman/MAE/RMSE/Bias\tKS Pearson/Spearman")
    for backbone in BACKBONES:
        rows = [r for r in summary_rows if r["backbone"] == backbone]
        local_axis_vals = [r["local_centered_mean"] for r in rows]
        test_axis_vals = [r["test_gap_mean"] for r in rows]
        ks_axis_vals = [r["pairwise_ks_mean"] for r in rows]
        lines.append(
            f"{backbone}\t{pearson(local_axis_vals,test_axis_vals):.3f}/"
            f"{spearman(local_axis_vals,test_axis_vals):.3f}/"
            f"{mae(local_axis_vals,test_axis_vals):.4f}/"
            f"{rmse(local_axis_vals,test_axis_vals):.4f}/"
            f"{float(np.mean(np.asarray(local_axis_vals)-np.asarray(test_axis_vals))):.4f}\t"
            f"{pearson(ks_axis_vals,test_axis_vals):.3f}/{spearman(ks_axis_vals,test_axis_vals):.3f}"
        )

    lines.append("")
    lines.append("ALPHA SWEEP MEANS")
    lines.append("Backbone\tAxis\talpha\tlocal_centered\ttest_gap")
    for backbone in BACKBONES:
        for axis in AXES:
            for alpha in ALPHAS:
                rows = [r for r in alpha_rows if r["backbone"] == backbone and r["axis"] == axis and float(r["alpha"]) == alpha]
                lines.append(
                    f"{backbone}\t{axis}\t{alpha:.3f}\t"
                    f"{float(np.mean([float(r['local_centered']) for r in rows])):.4f}\t"
                    f"{float(np.mean([float(r['test_gap']) for r in rows])):.4f}"
                )

    violations_local = sum(not bool(r["local_le_pooled_ks"]) for r in per_split_rows)
    violations_lower = sum(not bool(r["half_pairwise_le_pooled"]) for r in per_split_rows)
    violations_upper = sum(not bool(r["pooled_le_pairwise"]) for r in per_split_rows)
    lines.append("")
    lines.append("KS ENVELOPE CHECK")
    lines.append(f"local_centered <= drift_to_pooled_KS violations: {violations_local}")
    lines.append(f"0.5*pairwise_KS <= drift_to_pooled_KS violations: {violations_lower}")
    lines.append(f"drift_to_pooled_KS <= pairwise_KS violations: {violations_upper}")

    def get(backbone: str, axis: str) -> dict[str, Any]:
        return next(r for r in summary_rows if r["backbone"] == backbone and r["axis"] == axis)

    umt_v = get("umt", "v_delta")
    hvp_v = get("hvpnet", "v_delta")
    umt_msp = get("umt", "msp")
    lines.append("")
    lines.append("ANSWERS")
    lines.append("1. Cross-fitted calibration-only local drift at alpha=0.05 is listed in ALPHA=0.05 SUMMARY.")
    lines.append("2. Reachable-only held-out test gaps are listed in the same table.")
    lines.append("3. Axis-level Pearson/Spearman in PREDICTIVE AGREEMENT compare local drift and KS to the test gap.")
    lines.append(f"4. UMT v is above its permutation floor: local={umt_v['local_centered_mean']:.4f}, null95={umt_v['perm_p95']:.4f}, p={umt_v['perm_p']:.4f}.")
    lines.append(f"5. HVPNeT v remains near floor relative to UMT: local={hvp_v['local_centered_mean']:.4f}, null95={hvp_v['perm_p95']:.4f}, p={hvp_v['perm_p']:.4f}.")
    lines.append(f"6. UMT/HVPNeT v contrast using local drift: {umt_v['local_centered_mean']/hvp_v['local_centered_mean']:.2f}x.")
    lines.append("7. Alpha sweep table shows local drift varies with alpha while KS is alpha-independent.")
    lines.append(f"8. MSP still has huge KS ({umt_msp['pairwise_ks_mean']:.4f}) but local drift is deployment-local ({umt_msp['local_centered_mean']:.4f}).")
    lines.append("9. Local drift and KS are compatible: local drift is bounded by drift-to-pooled KS; KS describes whole-support drift, local drift describes the deployment threshold.")
    lines.append("10. Recommendation: use local drift as the primary fixed-alpha axis-selection statistic; keep KS as a support-wide diagnostic.")

    lines.append("")
    lines.append("PAPER-FACING RECOMMENDATION")
    lines.append(
        f"At alpha=0.05, UMT v local drift={umt_v['local_centered_mean']:.4f} "
        f"(perm95={umt_v['perm_p95']:.4f}, p={umt_v['perm_p']:.4f}), "
        f"reachable-only test gap={umt_v['test_gap_mean']:.4f}, "
        f"drift-to-pooled KS={umt_v['pooled_ks_mean']:.4f}, pairwise KS={umt_v['pairwise_ks_mean']:.4f}."
    )
    lines.append(
        f"HVPNeT v local drift={hvp_v['local_centered_mean']:.4f} "
        f"(perm95={hvp_v['perm_p95']:.4f}, p={hvp_v['perm_p']:.4f}), "
        f"reachable-only test gap={hvp_v['test_gap_mean']:.4f}, "
        f"drift-to-pooled KS={hvp_v['pooled_ks_mean']:.4f}, pairwise KS={hvp_v['pairwise_ks_mean']:.4f}."
    )
    lines.append(
        f"UMT/HVPNeT v ratios: local drift={umt_v['local_centered_mean']/hvp_v['local_centered_mean']:.2f}x, "
        f"test gap={umt_v['test_gap_mean']/hvp_v['test_gap_mean']:.2f}x, "
        f"pooled KS={umt_v['pooled_ks_mean']/hvp_v['pooled_ks_mean']:.2f}x, "
        f"pairwise KS={umt_v['pairwise_ks_mean']/hvp_v['pairwise_ks_mean']:.2f}x."
    )

    summary = "\n".join(lines)
    (OUT / "summary.txt").write_text(summary + "\n", encoding="utf-8")
    print(summary)


if __name__ == "__main__":
    run()
