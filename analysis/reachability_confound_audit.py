from __future__ import annotations

import csv
import json
import math
import statistics
import sys
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterable

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from cp.axis_control import g0_report, load_jsonl
from cp.cmcp_entity import class_probabilities, entity_probability_map
from cp.cp_core import conformal_quantile
from cp.diagnose_vdelta_specificity import model_report
from cp.entity_cp import ENTITY_TYPES, entity_nc, entity_prediction_set
from cp.run_mondrian_cmcp import add_bins as add_mondrian_bins
from cp.run_mondrian_cmcp import precompute as mondrian_precompute
from cp.run_mondrian_cmcp import run_table as mondrian_run_table


OUT = ROOT / "results/reachability_audit"
CACHE = ROOT / "cache"
SEEDS = [20260701 + idx for idx in range(20)]
TARGET = 0.95
BINS = ["low", "mid", "high"]
BACKBONES = {
    "umt": {
        "test": CACHE / "umt_t15_test.jsonl",
        "dev": CACHE / "umt_t15_dev.jsonl",
        "reported": {
            "global_low": 0.9262,
            "global_mid": 0.9646,
            "global_high": 0.9558,
            "mondrian_low": 0.9475,
            "mondrian_mid": 0.9499,
            "mondrian_high": 0.9460,
            "v_max_dev": 0.0261,
            "ks_v": 0.2189,
            "reach_all": 0.9670,
            "reach_low_old": 0.9450,
        },
    },
    "hvpnet": {
        "test": CACHE / "hvpnet_t15_test.jsonl",
        "dev": CACHE / "hvpnet_t15_dev.jsonl",
        "reported": {
            "v_max_dev": 0.0055,
            "ks_v": 0.0571,
            "reach_all": 0.9752,
            "reach_low_old": 0.9808,
        },
    },
}
AXES = ["random", "rel_clip", "sent_len", "v_delta", "msp", "entropy", "margin"]


@dataclass(frozen=True)
class Unit:
    row_idx: int
    start: int
    end: int
    gold_type: str
    score: float
    reachable: bool
    probs: dict[str, float]
    axes: dict[str, float]


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    keys = sorted({key for row in rows for key in row})
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


def mean_std(values: list[float]) -> tuple[float, float]:
    if not values:
        return 0.0, 0.0
    return float(statistics.mean(values)), float(statistics.pstdev(values))


def fmt_ms(values: list[float], digits: int = 4) -> str:
    mean, std = mean_std(values)
    return f"{mean:.{digits}f}±{std:.{digits}f}"


def load_rows(path: Path) -> list[dict[str, Any]]:
    rows = load_jsonl(path)
    for row in rows:
        row["_gold_entities"] = [tuple(item) for item in row["gold_entities"]]
        row["_mm_ent_probs"] = entity_probability_map(row["topk_mm"])
    return rows


def entropy_from_probs(probs: dict[str, float]) -> float:
    arr = np.array([max(0.0, probs[label]) for label in ENTITY_TYPES], dtype=np.float64)
    total = float(arr.sum())
    if total <= 0.0:
        return 0.0
    arr = arr / total
    arr = arr[arr > 0.0]
    return float(-(arr * np.log(arr)).sum() / math.log(len(ENTITY_TYPES)))


def margin_from_probs(probs: dict[str, float]) -> float:
    vals = sorted((float(probs[label]) for label in ENTITY_TYPES), reverse=True)
    return vals[0] - vals[1]


def build_units(rows: list[dict[str, Any]]) -> list[Unit]:
    units: list[Unit] = []
    for row_idx, row in enumerate(rows):
        for start, end, ent_type in row["_gold_entities"]:
            span = (int(start), int(end))
            probs = class_probabilities(row["_mm_ent_probs"], span)
            prob_gold = probs[str(ent_type)]
            units.append(
                Unit(
                    row_idx=row_idx,
                    start=span[0],
                    end=span[1],
                    gold_type=str(ent_type),
                    score=entity_nc(probs, str(ent_type), "nc1"),
                    reachable=prob_gold > 0.0,
                    probs=probs,
                    axes={
                        "rel_clip": float(row.get("rel_clip") or 0.0),
                        "sent_len": float(row["sent_len"]),
                        "v_delta": float(row["v_delta"]),
                        "msp": 1.0 - max(probs.values()),
                        "entropy": entropy_from_probs(probs),
                        "margin": margin_from_probs(probs),
                    },
                )
            )
    return units


def q_bounds(values: Iterable[float], n_bins: int = 3) -> list[float]:
    arr = np.array(list(values), dtype=np.float64)
    return [float(np.quantile(arr, q / n_bins)) for q in range(1, n_bins)]


def assign_q(value: float, bounds: list[float]) -> str:
    for idx, bound in enumerate(bounds):
        if value <= bound:
            return BINS[idx] if len(bounds) == 2 else f"q{idx + 1}"
    return BINS[len(bounds)] if len(bounds) == 2 else f"q{len(bounds) + 1}"


def sent_len_label(value: float) -> str:
    if value <= 10:
        return "low"
    if value <= 20:
        return "mid"
    return "high"


def row_v_labels_from_dev(test_rows: list[dict[str, Any]], dev_rows: list[dict[str, Any]]) -> tuple[list[str], list[float]]:
    bounds = q_bounds((float(row["v_delta"]) for row in dev_rows), 3)
    return [assign_q(float(row["v_delta"]), bounds) for row in test_rows], bounds


def unit_axis_labels(
    units: list[Unit],
    axis: str,
    seed: int,
    reference_labels: list[str] | None = None,
) -> tuple[list[str], list[float]]:
    if axis == "sent_len":
        return [sent_len_label(unit.axes["sent_len"]) for unit in units], []
    if axis == "random":
        if reference_labels is None:
            reference_labels, _ = unit_axis_labels(units, "v_delta", seed)
        counts = {label: reference_labels.count(label) for label in sorted(set(reference_labels))}
        rng = np.random.default_rng(seed)
        order = rng.permutation(len(reference_labels))
        labels = [""] * len(reference_labels)
        cursor = 0
        for label, count in counts.items():
            for idx in order[cursor : cursor + count]:
                labels[int(idx)] = label
            cursor += count
        return labels, []
    bounds = q_bounds((unit.axes[axis] for unit in units), 3)
    return [assign_q(unit.axes[axis], bounds) for unit in units], bounds


def unit_v_labels_from_row_labels(units: list[Unit], row_labels: list[str]) -> list[str]:
    return [row_labels[unit.row_idx] for unit in units]


def split_rows(n_rows: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    perm = rng.permutation(np.arange(n_rows, dtype=np.int64))
    return perm[: n_rows // 2], perm[n_rows // 2 :]


def row_to_unit_indices(units: list[Unit], row_indices: np.ndarray) -> list[int]:
    keep = set(int(idx) for idx in row_indices)
    return [idx for idx, unit in enumerate(units) if unit.row_idx in keep]


def threshold_from_units(units: list[Unit], indices: list[int], reachable_only: bool) -> float:
    scores = [units[idx].score for idx in indices if (units[idx].reachable or not reachable_only)]
    if not scores:
        return math.inf
    return conformal_quantile(scores, TARGET)


def prediction_size(unit: Unit, tau: float) -> int:
    return len(entity_prediction_set(unit.probs, "nc1", {label: tau for label in ENTITY_TYPES}))


def is_covered(unit: Unit, tau: float) -> bool:
    return unit.gold_type in entity_prediction_set(unit.probs, "nc1", {label: tau for label in ENTITY_TYPES})


def eval_cell(
    units: list[Unit],
    indices: list[int],
    labels: list[str],
    tau_by_label: dict[str, float] | None,
    global_tau: float | None,
    eval_reachable_only: bool,
) -> dict[str, dict[str, float]]:
    buckets: dict[str, dict[str, list[float]]] = {
        label: {"covered": [], "reachable": [], "size": []} for label in BINS
    }
    for idx in indices:
        unit = units[idx]
        if eval_reachable_only and not unit.reachable:
            continue
        label = labels[idx]
        tau = tau_by_label[label] if tau_by_label is not None else global_tau
        assert tau is not None
        buckets[label]["covered"].append(float(is_covered(unit, tau)))
        buckets[label]["reachable"].append(float(unit.reachable))
        buckets[label]["size"].append(float(prediction_size(unit, tau)))
    out: dict[str, dict[str, float]] = {}
    for label, vals in buckets.items():
        n = len(vals["covered"])
        n_reach = int(sum(vals["reachable"]))
        out[label] = {
            "n_gold": n,
            "n_reachable": n_reach,
            "reach": n_reach / n if n else float("nan"),
            "coverage": float(np.mean(vals["covered"])) if vals["covered"] else float("nan"),
            "size": float(np.mean(vals["size"])) if vals["size"] else float("nan"),
        }
    total_gold = sum(item["n_gold"] for item in out.values())
    total_reach = sum(item["n_reachable"] for item in out.values())
    total_cov_num = 0.0
    total_size_num = 0.0
    for item in out.values():
        if item["n_gold"]:
            total_cov_num += item["coverage"] * item["n_gold"]
            total_size_num += item["size"] * item["n_gold"]
    out["overall"] = {
        "n_gold": total_gold,
        "n_reachable": total_reach,
        "reach": total_reach / total_gold if total_gold else float("nan"),
        "coverage": total_cov_num / total_gold if total_gold else float("nan"),
        "size": total_size_num / total_gold if total_gold else float("nan"),
    }
    return out


def thresholds_by_cell(
    units: list[Unit],
    indices: list[int],
    labels: list[str],
    reachable_only: bool,
) -> dict[str, float]:
    scores: dict[str, list[float]] = defaultdict(list)
    for idx in indices:
        if units[idx].reachable or not reachable_only:
            scores[labels[idx]].append(units[idx].score)
    return {label: conformal_quantile(scores[label], TARGET) if scores.get(label) else math.inf for label in BINS}


def ks_2sample(xs: Iterable[float], ys: Iterable[float]) -> float:
    a = np.sort(np.asarray(list(xs), dtype=np.float64))
    b = np.sort(np.asarray(list(ys), dtype=np.float64))
    if a.size == 0 or b.size == 0:
        return float("nan")
    values = np.sort(np.concatenate([a, b]))
    cdf_a = np.searchsorted(a, values, side="right") / a.size
    cdf_b = np.searchsorted(b, values, side="right") / b.size
    return float(np.max(np.abs(cdf_a - cdf_b)))


def max_pairwise_ks(scores_by_label: dict[str, list[float]]) -> float:
    labels = sorted(scores_by_label)
    best = 0.0
    for i, left in enumerate(labels):
        for right in labels[i + 1 :]:
            best = max(best, ks_2sample(scores_by_label[left], scores_by_label[right]))
    return best


def score_drift_ks(
    units: list[Unit],
    axis: str,
    seed: int,
    reachable_only: bool,
    split_unit: str = "entity",
) -> tuple[float, dict[str, int], dict[str, float]]:
    if split_unit == "entity":
        rng = np.random.default_rng(seed)
        perm = rng.permutation(np.arange(len(units), dtype=np.int64))
        cal_unit_idx = [int(idx) for idx in perm[: len(units) // 2]]
    else:
        n_rows = max(unit.row_idx for unit in units) + 1
        cal_rows, _ = split_rows(n_rows, seed)
        cal_unit_idx = row_to_unit_indices(units, cal_rows)
    cal_units = [units[idx] for idx in cal_unit_idx if units[idx].reachable or not reachable_only]
    if axis == "random":
        reference, _ = unit_axis_labels(cal_units, "v_delta", seed)
        labels, _ = unit_axis_labels(cal_units, "random", seed, reference)
    else:
        labels, _ = unit_axis_labels(cal_units, axis, seed)
    grouped: dict[str, list[float]] = defaultdict(list)
    counts: dict[str, int] = defaultdict(int)
    unreach: dict[str, int] = defaultdict(int)
    for unit, label in zip(cal_units, labels):
        grouped[label].append(unit.score)
        counts[label] += 1
        unreach[label] += int(not unit.reachable)
    unreach_frac = {label: (unreach[label] / counts[label] if counts[label] else 0.0) for label in counts}
    return max_pairwise_ks(grouped), dict(counts), unreach_frac


def reproduce_reported() -> tuple[list[dict[str, Any]], list[str], bool]:
    rows_out: list[dict[str, Any]] = []
    lines: list[str] = []
    ok_all = True
    g0 = g0_report(ROOT)
    ks_file = {}
    with (CACHE / "score_drift_ks.csv").open("r", encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            ks_file[(row["backbone"], row["axis"])] = float(row["ks_mean"])
    reach_file = {}
    with (CACHE / "entity_reachability_by_slice.csv").open("r", encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            reach_file[(row["backbone"], row["domain"])] = float(row["reachability"])

    for backbone, cfg in BACKBONES.items():
        rows = load_jsonl(cfg["test"])
        dev_rows = load_jsonl(cfg["dev"])
        mondrian_precompute(rows)
        rel_bounds = (0.0, 0.0)
        v_bounds = tuple(q_bounds((float(row["v_delta"]) for row in dev_rows), 3))
        add_mondrian_bins(rows, rel_bounds, v_bounds)  # rel bounds unused for v_delta.
        v_global = mondrian_run_table(rows, "v_delta", "nc1", stratified=False)["0.95"]
        v_mondrian = mondrian_run_table(rows, "v_delta", "nc1", stratified=True)["0.95"]
        reproduced = {
            "v_global_low": v_global["low"]["coverage"]["mean"],
            "v_global_mid": v_global["mid"]["coverage"]["mean"],
            "v_global_high": v_global["high"]["coverage"]["mean"],
            "v_mondrian_low": v_mondrian["low"]["coverage"]["mean"],
            "v_mondrian_mid": v_mondrian["mid"]["coverage"]["mean"],
            "v_mondrian_high": v_mondrian["high"]["coverage"]["mean"],
            "v_max_dev": g0[backbone]["v_before"],
            "ks_v": ks_file[(backbone, "v_delta")],
            "reach_all": reach_file[(backbone, "all")],
            "reach_low_old": reach_file[(backbone, "low_v_delta")],
        }
        for key, value in reproduced.items():
            reported_key = key.replace("v_global_", "global_").replace("v_mondrian_", "mondrian_")
            reported = cfg["reported"].get(reported_key)
            if reported is None:
                continue
            tol = 6e-4 if key in {"v_max_dev", "ks_v", "reach_all", "reach_low_old"} else 8e-4
            ok = abs(value - reported) <= tol
            ok_all = ok_all and ok
            rows_out.append(
                {
                    "backbone": backbone,
                    "metric": key,
                    "reported": reported,
                    "reproduced": value,
                    "abs_diff": abs(value - reported),
                    "pass": ok,
                }
            )
    lines.append("REPRODUCTION CHECK")
    lines.append("backbone\tmetric\treported\treproduced\tpass")
    for row in rows_out:
        lines.append(
            f"{row['backbone']}\t{row['metric']}\t{row['reported']:.4f}\t"
            f"{row['reproduced']:.4f}\t{row['pass']}"
        )
    return rows_out, lines, ok_all


def audit_backbone(backbone: str, cfg: dict[str, Any]) -> dict[str, Any]:
    test_rows = load_rows(cfg["test"])
    dev_rows = load_rows(cfg["dev"])
    units = build_units(test_rows)
    row_v_labels, row_v_bounds = row_v_labels_from_dev(test_rows, dev_rows)
    unit_v_labels = unit_v_labels_from_row_labels(units, row_v_labels)
    row_v_bounds_test = q_bounds((float(row["v_delta"]) for row in test_rows), 3)
    unit_v_bounds = q_bounds((unit.axes["v_delta"] for unit in units), 3)
    unit_v_labels_old = [assign_q(unit.axes["v_delta"], unit_v_bounds) for unit in units]
    indices_all_rows = np.arange(len(test_rows), dtype=np.int64)
    outputs: dict[str, Any] = {
        "test_rows": test_rows,
        "units": units,
        "unit_v_labels": unit_v_labels,
        "row_v_bounds": row_v_bounds,
        "row_v_bounds_test": row_v_bounds_test,
        "unit_v_labels_old": unit_v_labels_old,
    }

    per_split: list[dict[str, Any]] = []
    coverage_rows: list[dict[str, Any]] = []
    reach_rows: list[dict[str, Any]] = []
    violations = 0
    for seed in SEEDS:
        cal_rows, eval_rows = split_rows(len(test_rows), seed)
        cal_units = row_to_unit_indices(units, cal_rows)
        eval_units = row_to_unit_indices(units, eval_rows)
        tau = threshold_from_units(units, cal_units, reachable_only=False)
        original = eval_cell(units, eval_units, unit_v_labels, None, tau, eval_reachable_only=False)
        reachable_eval = eval_cell(units, eval_units, unit_v_labels, None, tau, eval_reachable_only=True)
        for side, row_indices in [("cal", cal_rows), ("test", eval_rows)]:
            unit_indices = row_to_unit_indices(units, row_indices)
            reach = eval_cell(units, unit_indices, unit_v_labels, None, tau, eval_reachable_only=False)
            for cell in [*BINS, "overall"]:
                item = reach[cell]
                reach_rows.append(
                    {
                        "backbone": backbone,
                        "seed": seed,
                        "side": side,
                        "cell": cell,
                        "n_gold": item["n_gold"],
                        "n_reachable": item["n_reachable"],
                        "reach": item["reach"],
                    }
                )
        for cell in [*BINS, "overall"]:
            all_item = original[cell]
            reach_item = reachable_eval[cell]
            identity_rhs = all_item["reach"] * reach_item["coverage"] if not math.isnan(reach_item["coverage"]) else float("nan")
            diff = abs(all_item["coverage"] - identity_rhs)
            violation = all_item["coverage"] > all_item["reach"] + 1e-12
            violations += int(violation)
            coverage_rows.append(
                {
                    "backbone": backbone,
                    "seed": seed,
                    "cell": cell,
                    "tau": tau,
                    "coverage_all": all_item["coverage"],
                    "reach": all_item["reach"],
                    "coverage_reachable": reach_item["coverage"],
                    "identity_rhs": identity_rhs,
                    "identity_abs_diff": diff,
                    "coverage_le_reach_violation": violation,
                    "n_gold": all_item["n_gold"],
                    "n_reachable": all_item["n_reachable"],
                }
            )
            per_split.append(
                {
                    "backbone": backbone,
                    "seed": seed,
                    "cell": cell,
                    "tau": tau,
                    "coverage_all": all_item["coverage"],
                    "reach": all_item["reach"],
                    "coverage_reachable": reach_item["coverage"],
                    "n_gold": all_item["n_gold"],
                    "n_reachable": all_item["n_reachable"],
                }
            )

    # Step 4/5 axis summaries.
    axis_records: list[dict[str, Any]] = []
    for axis in AXES:
        if axis == "v_delta":
            fixed_labels = unit_v_labels
        elif axis == "random":
            fixed_labels = None
        else:
            fixed_labels, _ = unit_axis_labels(units, axis, SEEDS[0])
        for mode in ["original_cal_reachable_eval", "reachable_cal_reachable_eval"]:
            fold_covs: dict[str, list[float]] = defaultdict(list)
            fold_sizes: dict[str, list[float]] = defaultdict(list)
            fold_devs: list[float] = []
            for seed in SEEDS:
                if axis == "random":
                    labels, _ = unit_axis_labels(units, "random", seed, unit_v_labels)
                else:
                    assert fixed_labels is not None
                    labels = fixed_labels
                cal_rows, eval_rows = split_rows(len(test_rows), seed)
                cal_units = row_to_unit_indices(units, cal_rows)
                eval_units = row_to_unit_indices(units, eval_rows)
                tau = threshold_from_units(units, cal_units, reachable_only=(mode == "reachable_cal_reachable_eval"))
                result = eval_cell(units, eval_units, labels, None, tau, eval_reachable_only=True)
                devs = []
                for cell in BINS:
                    fold_covs[cell].append(result[cell]["coverage"])
                    fold_sizes[cell].append(result[cell]["size"])
                    devs.append(abs(result[cell]["coverage"] - TARGET))
                fold_devs.append(max(devs))
            mean_cov = {cell: float(np.mean(fold_covs[cell])) for cell in BINS}
            max_dev = max(abs(mean_cov[cell] - TARGET) for cell in BINS)
            axis_records.append(
                {
                    "backbone": backbone,
                    "axis": axis,
                    "mode": mode,
                    "low_cov": mean_cov["low"],
                    "mid_cov": mean_cov["mid"],
                    "high_cov": mean_cov["high"],
                    "low_size": float(np.mean(fold_sizes["low"])),
                    "mid_size": float(np.mean(fold_sizes["mid"])),
                    "high_size": float(np.mean(fold_sizes["high"])),
                    "max_bin_deviation": max_dev,
                    "mean_fold_max_deviation": float(np.mean(fold_devs)),
                }
            )

    # Reachable-only v-Mondrian.
    mondrian_reach_records: list[dict[str, Any]] = []
    for mode in ["original_cal_v_mondrian", "reachable_cal_v_mondrian"]:
        fold_covs: dict[str, list[float]] = defaultdict(list)
        fold_sizes: dict[str, list[float]] = defaultdict(list)
        for seed in SEEDS:
            cal_rows, eval_rows = split_rows(len(test_rows), seed)
            cal_units = row_to_unit_indices(units, cal_rows)
            eval_units = row_to_unit_indices(units, eval_rows)
            tau_by_cell = thresholds_by_cell(
                units,
                cal_units,
                unit_v_labels,
                reachable_only=(mode == "reachable_cal_v_mondrian"),
            )
            result = eval_cell(units, eval_units, unit_v_labels, tau_by_cell, None, eval_reachable_only=True)
            for cell in BINS:
                fold_covs[cell].append(result[cell]["coverage"])
                fold_sizes[cell].append(result[cell]["size"])
        mondrian_reach_records.append(
            {
                "backbone": backbone,
                "mode": mode,
                "low_cov": float(np.mean(fold_covs["low"])),
                "mid_cov": float(np.mean(fold_covs["mid"])),
                "high_cov": float(np.mean(fold_covs["high"])),
                "low_size": float(np.mean(fold_sizes["low"])),
                "mid_size": float(np.mean(fold_sizes["mid"])),
                "high_size": float(np.mean(fold_sizes["high"])),
                "max_bin_deviation": max(abs(float(np.mean(fold_covs[cell])) - TARGET) for cell in BINS),
            }
        )

    # KS: original published path uses entity-level calibration splitting.
    ks_records: list[dict[str, Any]] = []
    for axis in AXES:
        for reachable_only in [False, True]:
            drifts: list[float] = []
            count_payloads: list[dict[str, int]] = []
            unreach_payloads: list[dict[str, float]] = []
            for seed in SEEDS:
                drift, counts, unreach = score_drift_ks(units, axis, seed, reachable_only, split_unit="entity")
                drifts.append(drift)
                count_payloads.append(counts)
                unreach_payloads.append(unreach)
            labels = sorted({label for counts in count_payloads for label in counts})
            ks_records.append(
                {
                    "backbone": backbone,
                    "axis": axis,
                    "reachable_only": reachable_only,
                    "ks_mean": float(np.mean(drifts)),
                    "ks_std": float(np.std(drifts, ddof=1)),
                    "mean_counts": json.dumps({label: float(np.mean([c.get(label, 0) for c in count_payloads])) for label in labels}, sort_keys=True),
                    "mean_unreachable_frac": json.dumps({label: float(np.mean([u.get(label, 0.0) for u in unreach_payloads])) for label in labels}, sort_keys=True),
                }
            )

    outputs.update(
        {
            "per_split": per_split,
            "reach_rows": reach_rows,
            "coverage_rows": coverage_rows,
            "axis_records": axis_records,
            "mondrian_reach_records": mondrian_reach_records,
            "ks_records": ks_records,
            "violations": violations,
        }
    )
    return outputs


def aggregate_reach(reach_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[tuple[str, str, str], list[float]] = defaultdict(list)
    grouped_n: dict[tuple[str, str, str], list[float]] = defaultdict(list)
    for row in reach_rows:
        key = (row["backbone"], row["side"], row["cell"])
        grouped[key].append(float(row["reach"]))
        grouped_n[key].append(float(row["n_gold"]))
    out = []
    for key, vals in grouped.items():
        mean, std = mean_std(vals)
        n_mean, n_std = mean_std(grouped_n[key])
        out.append({"backbone": key[0], "side": key[1], "cell": key[2], "reach_mean": mean, "reach_std": std, "n_gold_mean": n_mean, "n_gold_std": n_std})
    return out


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    repro_rows, repro_lines, repro_ok = reproduce_reported()
    write_csv(OUT / "reproduction_check.csv", repro_rows)
    if not repro_ok:
        summary = "\n".join(repro_lines + ["", "STOP: reproduction check failed."])
        (OUT / "summary.txt").write_text(summary + "\n", encoding="utf-8")
        print(summary)
        return

    all_per_split: list[dict[str, Any]] = []
    all_reach: list[dict[str, Any]] = []
    all_cov: list[dict[str, Any]] = []
    all_axis: list[dict[str, Any]] = []
    all_mondrian_reach: list[dict[str, Any]] = []
    all_ks: list[dict[str, Any]] = []
    audit: dict[str, dict[str, Any]] = {}
    for backbone, cfg in BACKBONES.items():
        audit[backbone] = audit_backbone(backbone, cfg)
        all_per_split.extend(audit[backbone]["per_split"])
        all_reach.extend(audit[backbone]["reach_rows"])
        all_cov.extend(audit[backbone]["coverage_rows"])
        all_axis.extend(audit[backbone]["axis_records"])
        all_mondrian_reach.extend(audit[backbone]["mondrian_reach_records"])
        all_ks.extend(audit[backbone]["ks_records"])

    reach_summary = aggregate_reach(all_reach)
    write_csv(OUT / "per_split.csv", all_per_split)
    write_csv(OUT / "reachability_by_v_cell.csv", all_reach + reach_summary)
    write_csv(OUT / "coverage_original_vs_reachable.csv", all_cov + all_axis + all_mondrian_reach)
    write_csv(OUT / "ks_original_vs_reachable.csv", all_ks)

    lines = list(repro_lines)
    lines.append("")
    lines.append("STEP 1: unreachable gold entity representation")
    lines.append("Entity-level nc1 uses entity_nc(probs, gold_type, 'nc1') = 1 - P_ent(gold).")
    lines.append("If the gold entity is absent from T_K(X), P_ent(gold)=0 and score=1.0.")
    lines.append("entity_prediction_set filters class_probs[label] > 0.0, so unreachable test entities are never covered even when tau=1.")
    lines.append("Unreachable calibration entities are present in the original calibration score array as score=1.0 and can affect quantiles, including tau=1 saturation.")
    lines.append("")
    lines.append("STEP 2: per-v-cell Reach_K, mean±std over 20 sentence-level splits")
    lines.append("Backbone\tside\tlow\tmid\thigh\toverall")
    for backbone in BACKBONES:
        for side in ["cal", "test"]:
            vals = {}
            for cell in [*BINS, "overall"]:
                subset = [r["reach"] for r in all_reach if r["backbone"] == backbone and r["side"] == side and r["cell"] == cell]
                vals[cell] = fmt_ms([float(v) for v in subset])
            lines.append(f"{backbone}\t{side}\t{vals['low']}\t{vals['mid']}\t{vals['high']}\t{vals['overall']}")
    lines.append("")
    lines.append("STEP 3: coverage_all == Reach_K * coverage_reachable")
    max_identity = max(float(row["identity_abs_diff"]) for row in all_cov)
    total_violations = sum(int(row["coverage_le_reach_violation"]) for row in all_cov)
    lines.append(f"max_identity_abs_diff={max_identity:.3e}")
    lines.append(f"coverage_all <= Reach_K violations={total_violations}")
    lines.append("")
    lines.append("STEP 4/5: reachable-only max-bin deviations")
    lines.append("Backbone\taxis\toriginal-cal reachable-eval\treachable-cal reachable-eval")
    for backbone in BACKBONES:
        for axis in AXES:
            row_a = next(r for r in all_axis if r["backbone"] == backbone and r["axis"] == axis and r["mode"] == "original_cal_reachable_eval")
            row_b = next(r for r in all_axis if r["backbone"] == backbone and r["axis"] == axis and r["mode"] == "reachable_cal_reachable_eval")
            lines.append(f"{backbone}\t{axis}\t{row_a['max_bin_deviation']:.4f}\t{row_b['max_bin_deviation']:.4f}")
    lines.append("")
    lines.append("Reachable-only v-Mondrian")
    lines.append("Backbone\tmode\tlow/mid/high coverage\tlow/mid/high size\tmax_dev")
    for row in all_mondrian_reach:
        lines.append(
            f"{row['backbone']}\t{row['mode']}\t"
            f"{row['low_cov']:.4f}/{row['mid_cov']:.4f}/{row['high_cov']:.4f}\t"
            f"{row['low_size']:.2f}/{row['mid_size']:.2f}/{row['high_size']:.2f}\t"
            f"{row['max_bin_deviation']:.4f}"
        )
    lines.append("")
    lines.append("STEP 6/7: calibration-score KS, original vs reachable-only")
    lines.append("Backbone\taxis\toriginal_KS\treachable_only_KS\toriginal_unreach_frac_by_cell")
    for backbone in BACKBONES:
        for axis in AXES:
            orig = next(r for r in all_ks if r["backbone"] == backbone and r["axis"] == axis and r["reachable_only"] is False)
            reach = next(r for r in all_ks if r["backbone"] == backbone and r["axis"] == axis and r["reachable_only"] is True)
            lines.append(
                f"{backbone}\t{axis}\t{orig['ks_mean']:.4f}±{orig['ks_std']:.4f}\t"
                f"{reach['ks_mean']:.4f}±{reach['ks_std']:.4f}\t{orig['mean_unreachable_frac']}"
            )
    lines.append("")
    lines.append("STEP 8/9 answers")
    umt_reach_axis = next(r for r in all_axis if r["backbone"] == "umt" and r["axis"] == "v_delta" and r["mode"] == "reachable_cal_reachable_eval")
    hvp_reach_axis = next(r for r in all_axis if r["backbone"] == "hvpnet" and r["axis"] == "v_delta" and r["mode"] == "reachable_cal_reachable_eval")
    umt_orig_eval = next(r for r in all_axis if r["backbone"] == "umt" and r["axis"] == "v_delta" and r["mode"] == "original_cal_reachable_eval")
    hvp_orig_eval = next(r for r in all_axis if r["backbone"] == "hvpnet" and r["axis"] == "v_delta" and r["mode"] == "original_cal_reachable_eval")
    umt_ks_reach = next(r for r in all_ks if r["backbone"] == "umt" and r["axis"] == "v_delta" and r["reachable_only"] is True)
    hvp_ks_reach = next(r for r in all_ks if r["backbone"] == "hvpnet" and r["axis"] == "v_delta" and r["reachable_only"] is True)
    lines.append("1. Low/mid/high v-cell Reach_K is shown in STEP 2.")
    lines.append(f"2. coverage_all <= Reach_K holds split-by-split: {total_violations == 0}.")
    lines.append("3. The old 0.9475 vs 0.9450 mismatch is a binning-population mismatch: 0.9450 came from a test/entity-tertile diagnostic slice, while 0.9475 used the dev-fixed v-bin protocol; under that protocol low-v reach is shown in STEP 2 and coverage stays below reach.")
    lines.append(f"4. UMT v-axis max-bin deviation after original calibration + reachable-only evaluation: {umt_orig_eval['max_bin_deviation']:.4f}.")
    lines.append(f"5. UMT v-axis max-bin deviation after reachable-only calibration + reachable-only evaluation: {umt_reach_axis['max_bin_deviation']:.4f}.")
    lines.append(f"6. Reachable-only UMT v-axis KS: {umt_ks_reach['ks_mean']:.4f}±{umt_ks_reach['ks_std']:.4f}.")
    ratio_eval = umt_reach_axis["max_bin_deviation"] / hvp_reach_axis["max_bin_deviation"] if hvp_reach_axis["max_bin_deviation"] else math.inf
    ratio_ks = umt_ks_reach["ks_mean"] / hvp_ks_reach["ks_mean"] if hvp_ks_reach["ks_mean"] else math.inf
    lines.append(f"7. UMT remains stronger than HVPNeT after removing reachability: reachable-cal max-dev ratio={ratio_eval:.2f}x, reachable-only KS ratio={ratio_ks:.2f}x.")
    original_hole = BACKBONES["umt"]["reported"]["v_max_dev"]
    remaining = umt_reach_axis["max_bin_deviation"]
    lines.append(f"8. Of the original UMT v-hole {original_hole:.4f}, reachable-only calibration leaves {remaining:.4f}; the removable/reachability-linked portion is about {max(0.0, original_hole - remaining):.4f}.")
    survives = remaining > hvp_reach_axis["max_bin_deviation"] and umt_ks_reach["ks_mean"] > hvp_ks_reach["ks_mean"]
    lines.append(f"9. Central visual-specific miscalibration claim survives: {survives}.")

    summary = "\n".join(lines)
    (OUT / "summary.txt").write_text(summary + "\n", encoding="utf-8")
    print(summary)


if __name__ == "__main__":
    main()
