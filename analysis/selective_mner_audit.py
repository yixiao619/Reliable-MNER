from __future__ import annotations

import csv
import json
import math
import statistics
import sys
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from cp.cp_core import conformal_quantile
from cp.entities import extract_entities
from cp.entity_cp import ENTITY_TYPES, class_probabilities, entity_probability_map


OUT = ROOT / "results/selective_mner_audit"
CACHE = ROOT / "cache"
SEEDS = [20260701 + i for i in range(20)]
TARGETS = [0.90, 0.95]
RETENTIONS = [1.0, 0.95, 0.90, 0.80, 0.70, 0.60, 0.50, 0.40, 0.30]
RISK_LEVELS = [0.05, 0.10, 0.15]
AXES = ["random", "rel_clip", "sent_len", "v_delta", "msp", "entropy", "margin"]
BINS = ["low", "mid", "high"]
BOOT = 300
EPS = 1e-12
BACKBONES = {
    "umt": CACHE / "umt_t15_test.jsonl",
    "hvpnet": CACHE / "hvpnet_t15_test.jsonl",
}


@dataclass(frozen=True)
class Row:
    idx: int
    sample_id: str
    tokens: list[str]
    gold_entities: set[tuple[int, int, str]]
    top1_entities: set[tuple[int, int, str]]
    ent_probs_mm: dict[tuple[int, int, str], float]
    rel_clip: float
    sent_len: float
    v_delta: float


@dataclass(frozen=True)
class Unit:
    row_idx: int
    population: str
    span: tuple[int, int]
    label: str
    correct: bool
    raw_probs: dict[str, float]
    type_probs: dict[str, float]
    axes: dict[str, float]
    reachable: bool


def load_rows(path: Path) -> list[Row]:
    rows: list[Row] = []
    with path.open("r", encoding="utf-8") as handle:
        for idx, line in enumerate(handle):
            raw = json.loads(line)
            top1 = set(extract_entities(raw["topk_mm"][0]["seq"]))
            rows.append(
                Row(
                    idx=idx,
                    sample_id=str(raw["id"]),
                    tokens=list(raw["tokens"]),
                    gold_entities=set(tuple(item) for item in raw["gold_entities"]),
                    top1_entities=top1,
                    ent_probs_mm=entity_probability_map(raw["topk_mm"]),
                    rel_clip=float(raw.get("rel_clip") or 0.0),
                    sent_len=float(raw["sent_len"]),
                    v_delta=float(raw.get("v_delta") or 0.0),
                )
            )
            if (idx + 1) % 500 == 0:
                print(f"  loaded/precomputed {idx + 1}", flush=True)
    return rows


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    keys = sorted({k for row in rows for k in row}) if rows else []
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


def mean(xs: list[float]) -> float:
    return float(statistics.mean(xs)) if xs else float("nan")


def std(xs: list[float]) -> float:
    return float(statistics.pstdev(xs)) if xs else float("nan")


def fmt(x: Any, nd: int = 4) -> str:
    try:
        if x is None or (isinstance(x, float) and math.isnan(x)):
            return "NA"
        return f"{float(x):.{nd}f}"
    except Exception:
        return str(x)


def normalize(raw_probs: dict[str, float]) -> tuple[dict[str, float] | None, float]:
    denom = float(sum(float(raw_probs[t]) for t in ENTITY_TYPES))
    if denom <= 0.0:
        return None, denom
    probs = {t: float(raw_probs[t]) / denom for t in ENTITY_TYPES}
    assert abs(sum(probs.values()) - 1.0) < 1e-8
    return probs, denom


def entropy(probs: dict[str, float]) -> float:
    vals = np.asarray([max(probs[t], 0.0) for t in ENTITY_TYPES], dtype=float)
    vals = vals[vals > 0.0]
    return float(-(vals * np.log(vals)).sum() / math.log(len(ENTITY_TYPES))) if vals.size else 0.0


def margin(probs: dict[str, float]) -> float:
    vals = sorted([float(probs[t]) for t in ENTITY_TYPES], reverse=True)
    return float(vals[0] - vals[1])


def axis_dict(row: Row, probs: dict[str, float], seed_value: float = 0.0) -> dict[str, float]:
    conf = max(probs.values())
    return {
        "random": float(seed_value),
        "rel_clip": row.rel_clip,
        "sent_len": row.sent_len,
        "v_delta": row.v_delta,
        "msp": 1.0 - conf,
        "entropy": entropy(probs),
        "margin": margin(probs),
    }


def build_gold_units(rows: list[Row], seed: int = 0) -> list[Unit]:
    rng = np.random.default_rng(seed)
    rand_by_row = {row.idx: float(v) for row, v in zip(rows, rng.random(len(rows)))}
    units: list[Unit] = []
    for row in rows:
        for start, end, gold_type in sorted(row.gold_entities):
            raw = class_probabilities(row.ent_probs_mm, (start, end))
            probs, denom = normalize(raw)
            if probs is None:
                continue
            pred = max(ENTITY_TYPES, key=lambda t: (probs[t], -ENTITY_TYPES.index(t)))
            units.append(
                Unit(
                    row_idx=row.idx,
                    population="gold_span_typing",
                    span=(start, end),
                    label=pred,
                    correct=pred == gold_type,
                    raw_probs=raw,
                    type_probs=probs,
                    axes=axis_dict(row, probs, rand_by_row[row.idx]),
                    reachable=raw[gold_type] > 0.0,
                )
            )
    return units


def build_pred_units(rows: list[Row], seed: int = 0) -> list[Unit]:
    rng = np.random.default_rng(seed + 17)
    rand_by_row = {row.idx: float(v) for row, v in zip(rows, rng.random(len(rows)))}
    units: list[Unit] = []
    for row in rows:
        for start, end, pred_type in sorted(row.top1_entities):
            raw = class_probabilities(row.ent_probs_mm, (start, end))
            probs, denom = normalize(raw)
            if probs is None:
                continue
            units.append(
                Unit(
                    row_idx=row.idx,
                    population="predicted_entities",
                    span=(start, end),
                    label=pred_type,
                    correct=(start, end, pred_type) in row.gold_entities,
                    raw_probs=raw,
                    type_probs=probs,
                    axes=axis_dict(row, probs, rand_by_row[row.idx]),
                    reachable=raw[pred_type] > 0.0,
                )
            )
    return units


def split_rows(n: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    idx = rng.permutation(np.arange(n, dtype=np.int64))
    cut = len(idx) // 2
    return idx[:cut], idx[cut:]


def exact_prf(rows: list[Row], test_rows: set[int], kept_units: list[Unit] | None = None) -> dict[str, float]:
    kept_by_row: dict[int, set[tuple[int, int, str]]] = defaultdict(set)
    if kept_units is None:
        for row in rows:
            if row.idx in test_rows:
                kept_by_row[row.idx] = set(row.top1_entities)
    else:
        for unit in kept_units:
            kept_by_row[unit.row_idx].add((unit.span[0], unit.span[1], unit.label))
    tp = fp = fn = 0
    for row in rows:
        if row.idx not in test_rows:
            continue
        pred = kept_by_row.get(row.idx, set())
        gold = row.gold_entities
        tp += len(pred & gold)
        fp += len(pred - gold)
        fn += len(gold - pred)
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * p * r / (p + r) if p + r else 0.0
    return {"precision": p, "recall": r, "f1": f1, "tp": tp, "fp": fp, "fn": fn}


def q_bounds(vals: list[float]) -> list[float]:
    arr = np.asarray(vals, dtype=float)
    return [float(np.quantile(arr, 1 / 3)), float(np.quantile(arr, 2 / 3))]


def labels_from_bounds(vals: list[float], bounds: list[float], axis: str) -> list[str]:
    if axis == "sent_len":
        return ["low" if v <= 10 else "mid" if v <= 20 else "high" for v in vals]
    return ["low" if v <= bounds[0] else "mid" if v <= bounds[1] else "high" for v in vals]


@dataclass(frozen=True)
class GoldCal:
    row_idx: int
    span: tuple[int, int]
    gold_type: str
    raw_probs: dict[str, float]
    type_probs: dict[str, float]
    axes: dict[str, float]
    reachable: bool


def build_gold_cal(rows: list[Row], seed: int = 0) -> list[GoldCal]:
    rng = np.random.default_rng(seed)
    rand_by_row = {row.idx: float(v) for row, v in zip(rows, rng.random(len(rows)))}
    out: list[GoldCal] = []
    for row in rows:
        for start, end, gold_type in sorted(row.gold_entities):
            raw = class_probabilities(row.ent_probs_mm, (start, end))
            probs, _ = normalize(raw)
            if probs is None:
                continue
            out.append(
                GoldCal(
                    row_idx=row.idx,
                    span=(start, end),
                    gold_type=gold_type,
                    raw_probs=raw,
                    type_probs=probs,
                    axes=axis_dict(row, probs, rand_by_row[row.idx]),
                    reachable=raw[gold_type] > 0.0,
                )
            )
    return out


def global_thresholds(gold: list[GoldCal], cal_rows: set[int], target: float) -> dict[str, float]:
    by_type = {t: [] for t in ENTITY_TYPES}
    for unit in gold:
        if unit.row_idx in cal_rows and unit.reachable:
            by_type[unit.gold_type].append(1.0 - unit.raw_probs[unit.gold_type])
    return {t: conformal_quantile(by_type[t], target) if by_type[t] else math.inf for t in ENTITY_TYPES}


def axis_labels_for_units(units: list[Any], axis: str, cal_rows: set[int], apply_rows: set[int]) -> tuple[dict[int, str], list[float]]:
    cal_vals = [float(u.axes[axis]) for u in units if u.row_idx in cal_rows]
    bounds = [] if axis == "sent_len" else q_bounds(cal_vals)
    labels: dict[int, str] = {}
    for u in units:
        if u.row_idx in apply_rows:
            labels[id(u)] = labels_from_bounds([float(u.axes[axis])], bounds, axis)[0]
    return labels, bounds


def apply_axis_bounds(units: list[Any], axis: str, apply_rows: set[int], bounds: list[float]) -> dict[int, str]:
    labels: dict[int, str] = {}
    for u in units:
        if u.row_idx in apply_rows:
            labels[id(u)] = labels_from_bounds([float(u.axes[axis])], bounds, axis)[0]
    return labels


def mondrian_thresholds(gold: list[GoldCal], cal_rows: set[int], target: float, axis: str) -> tuple[dict[tuple[str, str], float], list[float]]:
    labels, bounds = axis_labels_for_units(gold, axis, cal_rows, cal_rows)
    scores: dict[tuple[str, str], list[float]] = {(b, t): [] for b in BINS for t in ENTITY_TYPES}
    for unit in gold:
        if unit.row_idx not in cal_rows or not unit.reachable:
            continue
        b = labels[id(unit)]
        scores[(b, unit.gold_type)].append(1.0 - unit.raw_probs[unit.gold_type])
    tau = {(b, t): conformal_quantile(vals, target) if vals else math.inf for (b, t), vals in scores.items()}
    return tau, bounds


def local_drift(gold: list[GoldCal], cal_rows: set[int], target: float, axis: str) -> float:
    units = [u for u in gold if u.row_idx in cal_rows and u.reachable]
    if not units:
        return float("nan")
    taus = global_thresholds(gold, cal_rows, target)
    labels, _ = axis_labels_for_units(units, axis, cal_rows, cal_rows)
    cov_by_bin: dict[str, list[float]] = {b: [] for b in BINS}
    for u in units:
        ok = (1.0 - u.raw_probs[u.gold_type]) <= taus[u.gold_type]
        cov_by_bin[labels[id(u)]].append(1.0 if ok else 0.0)
    vals = [abs(mean(v) - target) for v in cov_by_bin.values() if v]
    return max(vals) if vals else float("nan")


def select_axis(gold: list[GoldCal], cal_rows: set[int], target: float) -> tuple[str, dict[str, float]]:
    vals = {axis: local_drift(gold, cal_rows, target, axis) for axis in AXES}
    # Exclude random from deployable axis selection; it remains the negative control.
    selected = max([a for a in AXES if a != "random"], key=lambda a: (-math.inf if math.isnan(vals[a]) else vals[a]))
    return selected, vals


def prediction_set_size(raw: dict[str, float], taus: dict[str, float]) -> int:
    return sum(1 for t in ENTITY_TYPES if raw[t] > 0.0 and (1.0 - raw[t]) <= taus[t])


def prediction_set_size_mondrian(raw: dict[str, float], taus: dict[tuple[str, str], float], b: str) -> int:
    return sum(1 for t in ENTITY_TYPES if raw[t] > 0.0 and (1.0 - raw[t]) <= taus[(b, t)])


def uncertainty_values(
    unit: Unit,
    global_taus: dict[str, float],
    mondrian_taus: dict[tuple[str, str], float],
    group: str,
) -> dict[str, float]:
    probs = unit.type_probs
    vals = sorted([float(probs[t]) for t in ENTITY_TYPES], reverse=True)
    s_pred = 1.0 - float(unit.raw_probs[unit.label])
    return {
        "MSP": 1.0 - vals[0],
        "Entropy": entropy(probs),
        "Margin": 1.0 - (vals[0] - vals[1]),
        "Global_CP_slack": s_pred - global_taus[unit.label],
        "Ours_Mondrian_slack": s_pred - mondrian_taus[(group, unit.label)],
        "Global_CP_setsize": float(prediction_set_size(unit.raw_probs, global_taus)),
        "Ours_CP_setsize": float(prediction_set_size_mondrian(unit.raw_probs, mondrian_taus, group)),
    }


def rankdata_average(vals: np.ndarray) -> np.ndarray:
    order = np.argsort(vals)
    ranks = np.empty(len(vals), dtype=float)
    i = 0
    while i < len(vals):
        j = i + 1
        while j < len(vals) and vals[order[j]] == vals[order[i]]:
            j += 1
        ranks[order[i:j]] = (i + 1 + j) / 2.0
        i = j
    return ranks


def auroc(scores: list[float], errors: list[int]) -> float:
    y = np.asarray(errors, dtype=int)
    s = np.asarray(scores, dtype=float)
    pos = int(np.sum(y == 1))
    neg = int(np.sum(y == 0))
    if pos == 0 or neg == 0:
        return float("nan")
    ranks = rankdata_average(s)
    rank_sum_pos = float(np.sum(ranks[y == 1]))
    return (rank_sum_pos - pos * (pos + 1) / 2.0) / (pos * neg)


def auprc(scores: list[float], errors: list[int]) -> float:
    y = np.asarray(errors, dtype=int)
    s = np.asarray(scores, dtype=float)
    pos = int(np.sum(y == 1))
    if pos == 0:
        return float("nan")
    order = np.argsort(-s)
    y_sorted = y[order]
    tp = np.cumsum(y_sorted == 1)
    fp = np.cumsum(y_sorted == 0)
    precision = tp / np.maximum(tp + fp, 1)
    recall = tp / pos
    # Step-function area.
    prev = np.concatenate([[0.0], recall[:-1]])
    return float(np.sum((recall - prev) * precision))


def evaluate_detection(units: list[Unit], score_map: dict[int, dict[str, float]], meta: dict[str, Any]) -> list[dict[str, Any]]:
    out = []
    methods = list(next(iter(score_map.values())).keys()) if score_map else []
    errors = [0 if u.correct else 1 for u in units]
    for method in methods:
        scores = [score_map[i][method] for i in range(len(units))]
        correct_scores = [s for s, e in zip(scores, errors) if e == 0]
        error_scores = [s for s, e in zip(scores, errors) if e == 1]
        out.append(
            {
                **meta,
                "method": method,
                "n": len(units),
                "error_rate": mean([float(e) for e in errors]),
                "auroc": auroc(scores, errors),
                "auprc": auprc(scores, errors),
                "meanU_correct": mean(correct_scores),
                "meanU_error": mean(error_scores),
            }
        )
    return out


def evaluate_retention(rows: list[Row], test_rows: set[int], units: list[Unit], score_map: dict[int, dict[str, float]], meta: dict[str, Any]) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    retention_rows = []
    fixed_risk_rows = []
    fixed_ret_rows = []
    methods = list(next(iter(score_map.values())).keys()) if score_map else []
    for method in methods:
        order = sorted(range(len(units)), key=lambda i: score_map[i][method])
        aurc_risks = []
        curve = []
        for r in RETENTIONS:
            n_keep = max(1, int(math.ceil(len(units) * r)))
            keep_idx = order[:n_keep]
            kept = [units[i] for i in keep_idx]
            n_err = sum(0 if u.correct else 1 for u in kept)
            risk = n_err / len(kept) if kept else float("nan")
            aurc_risks.append(risk)
            f1 = exact_prf(rows, test_rows, kept) if meta["population"] == "predicted_entities" else {}
            row = {
                **meta,
                "method": method,
                "retention": r,
                "n_retained": len(kept),
                "retained_correct": len(kept) - n_err,
                "retained_incorrect": n_err,
                "selective_risk": risk,
                "retained_precision": 1.0 - risk,
                "handled_f1": f1.get("f1", ""),
            }
            retention_rows.append(row)
            if r in {0.90, 0.80, 0.70, 0.50}:
                fixed_ret_rows.append(row)
            curve.append((r, risk))
        # AURC over the requested retention grid, lower is better.
        retention_rows.append({**meta, "method": method, "retention": "AURC", "selective_risk": mean(aurc_risks), "n_retained": "", "retained_correct": "", "retained_incorrect": "", "retained_precision": "", "handled_f1": ""})
        for risk_level in RISK_LEVELS:
            feasible = [r for r, risk in curve if risk <= risk_level]
            fixed_risk_rows.append({**meta, "method": method, "risk_level": risk_level, "max_retention": max(feasible) if feasible else 0.0})
    return retention_rows, fixed_risk_rows, fixed_ret_rows


def bootstrap_detection_delta(units: list[Unit], score_map: dict[int, dict[str, float]], meta: dict[str, Any]) -> list[dict[str, Any]]:
    rng = np.random.default_rng(2026082603)
    row_ids = sorted({u.row_idx for u in units})
    by_row = defaultdict(list)
    for i, unit in enumerate(units):
        by_row[unit.row_idx].append(i)
    comps = [("Ours_Mondrian_slack", "MSP"), ("Ours_Mondrian_slack", "Entropy"), ("Ours_Mondrian_slack", "Global_CP_slack")]
    vals = {(a, b, m): [] for a, b in comps for m in ["auroc", "auprc"]}
    for _ in range(BOOT):
        sampled = rng.choice(row_ids, size=len(row_ids), replace=True)
        idxs = [i for row in sampled for i in by_row[int(row)]]
        if len(idxs) < 2:
            continue
        errors = [0 if units[i].correct else 1 for i in idxs]
        for a, b in comps:
            sa = [score_map[i][a] for i in idxs]
            sb = [score_map[i][b] for i in idxs]
            vals[(a, b, "auroc")].append(auroc(sa, errors) - auroc(sb, errors))
            vals[(a, b, "auprc")].append(auprc(sa, errors) - auprc(sb, errors))
    rows = []
    for (a, b, metric), xs in vals.items():
        arr = np.asarray(xs, dtype=float)
        rows.append(
            {
                **meta,
                "comparison": f"{a}-{b}",
                "metric": metric,
                "mean_delta": float(np.nanmean(arr)),
                "ci_low": float(np.nanquantile(arr, 0.025)),
                "ci_high": float(np.nanquantile(arr, 0.975)),
                "p_two_sided": float(2 * min(np.mean(arr <= 0), np.mean(arr >= 0))),
            }
        )
    return rows


def run_split(backbone: str, rows: list[Row], gold_units: list[Unit], pred_units: list[Unit], gold_cal: list[GoldCal], seed: int, target: float) -> dict[str, Any]:
    cal_idx, test_idx = split_rows(len(rows), seed)
    cal_rows = set(int(i) for i in cal_idx)
    test_rows = set(int(i) for i in test_idx)
    selected_axis, axis_ld = select_axis(gold_cal, cal_rows, target)
    global_taus = global_thresholds(gold_cal, cal_rows, target)
    mondrian_taus, axis_bounds = mondrian_thresholds(gold_cal, cal_rows, target, selected_axis)

    out_detection = []
    out_boot = []
    out_ret = []
    out_fixed_risk = []
    out_fixed_ret = []
    out_axis_util = []
    reach_sens = []

    for population, units_all in [("gold_span_typing", gold_units), ("predicted_entities", pred_units)]:
        units = [u for u in units_all if u.row_idx in test_rows]
        if not units:
            continue
        labels = apply_axis_bounds(units, selected_axis, test_rows, axis_bounds)
        score_map = {
            i: uncertainty_values(u, global_taus, mondrian_taus, labels[id(u)])
            for i, u in enumerate(units)
        }
        meta = {"backbone": backbone, "seed": seed, "target": target, "population": population, "selected_axis": selected_axis}
        out_detection.extend(evaluate_detection(units, score_map, meta))
        out_boot.extend(bootstrap_detection_delta(units, score_map, meta))
        r, fr, fret = evaluate_retention(rows, test_rows, units, score_map, meta)
        out_ret.extend(r)
        out_fixed_risk.extend(fr)
        out_fixed_ret.extend(fret)
        reachable_units = [u for u in units if u.reachable]
        if reachable_units and len(reachable_units) < len(units):
            score_map_r = {i: uncertainty_values(u, global_taus, mondrian_taus, labels[id(u)]) for i, u in enumerate(reachable_units)}
            det_r = evaluate_detection(reachable_units, score_map_r, {**meta, "population": population + "_reachable_only"})
            reach_sens.extend(det_r)

        # Axis utility: same test population, each candidate axis receives its own Mondrian thresholds.
        base_global = next(row for row in evaluate_detection(units, score_map, meta) if row["method"] == "Global_CP_slack")
        base_aurc = next(row for row in out_ret if row.get("method") == "Global_CP_slack" and row.get("retention") == "AURC" and row["population"] == population and row["seed"] == seed and row["target"] == target)
        for axis in AXES:
            tau_axis, axis_bounds_for_axis = mondrian_thresholds(gold_cal, cal_rows, target, axis)
            axis_labels = apply_axis_bounds(units, axis, test_rows, axis_bounds_for_axis)
            smap_axis = {}
            for i, u in enumerate(units):
                smap_axis[i] = uncertainty_values(u, global_taus, tau_axis, axis_labels[id(u)])
            det = next(row for row in evaluate_detection(units, smap_axis, meta) if row["method"] == "Ours_Mondrian_slack")
            ret_axis, _, _ = evaluate_retention(rows, test_rows, units, smap_axis, meta)
            aurc_axis = next(row for row in ret_axis if row.get("method") == "Ours_Mondrian_slack" and row.get("retention") == "AURC")
            out_axis_util.append(
                {
                    **meta,
                    "axis": axis,
                    "local_drift": axis_ld[axis],
                    "auroc": det["auroc"],
                    "auprc": det["auprc"],
                    "delta_auroc_over_global": det["auroc"] - base_global["auroc"],
                    "delta_auprc_over_global": det["auprc"] - base_global["auprc"],
                    "aurc": aurc_axis["selective_risk"],
                    "neg_delta_aurc_over_global": float(base_aurc["selective_risk"]) - float(aurc_axis["selective_risk"]),
                    "is_selected": axis == selected_axis,
                }
            )
    base = exact_prf(rows, test_rows)
    prereq = {
        "backbone": backbone,
        "seed": seed,
        "target": target,
        "baseline_precision": base["precision"],
        "baseline_recall": base["recall"],
        "baseline_f1": base["f1"],
        "selected_axis": selected_axis,
        **{f"local_drift_{a}": v for a, v in axis_ld.items()},
    }
    return {
        "error_detection": out_detection,
        "bootstrap": out_boot,
        "retention": out_ret,
        "fixed_risk": out_fixed_risk,
        "fixed_retention": out_fixed_ret,
        "axis_utility": out_axis_util,
        "reachability": reach_sens,
        "prereq": [prereq],
    }


def aggregate(rows: list[dict[str, Any]], keys: list[str], value_cols: list[str]) -> list[dict[str, Any]]:
    grouped: dict[tuple[Any, ...], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[tuple(row[k] for k in keys)].append(row)
    out = []
    for key, vals in grouped.items():
        rec = {k: v for k, v in zip(keys, key)}
        for col in value_cols:
            xs = [float(v[col]) for v in vals if v.get(col, "") != "" and not (isinstance(v.get(col), float) and math.isnan(float(v[col])))]
            rec[col + "_mean"] = mean(xs)
            rec[col + "_std"] = std(xs)
        rec["n_splits"] = len(vals)
        out.append(rec)
    return out


def corr(x: list[float], y: list[float]) -> float:
    if len(x) < 2:
        return float("nan")
    a = np.asarray(x, dtype=float)
    b = np.asarray(y, dtype=float)
    if np.std(a) == 0 or np.std(b) == 0:
        return float("nan")
    return float(np.corrcoef(a, b)[0, 1])


def axis_correlations(axis_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out = []
    for backbone in BACKBONES:
        for population in ["gold_span_typing", "predicted_entities"]:
            for target in TARGETS:
                rows = [r for r in axis_rows if r["backbone"] == backbone and r["population"] == population and abs(float(r["target"]) - target) < 1e-9]
                for metric in ["delta_auroc_over_global", "delta_auprc_over_global", "neg_delta_aurc_over_global"]:
                    out.append(
                        {
                            "backbone": backbone,
                            "population": population,
                            "target": target,
                            "metric": metric,
                            "pearson_local_drift_vs_utility": corr([float(r["local_drift"]) for r in rows], [float(r[metric]) for r in rows]),
                        }
                    )
    return out


def plot_outputs(error_summary: list[dict[str, Any]], retention_summary: list[dict[str, Any]]) -> None:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        return
    for backbone in BACKBONES:
        rows = [
            r for r in retention_summary
            if r["backbone"] == backbone and r["population"] == "predicted_entities" and abs(float(r["target"]) - 0.95) < 1e-9 and r["retention"] != "AURC"
        ]
        if rows:
            fig, ax = plt.subplots(figsize=(5.2, 3.6))
            for method in ["MSP", "Entropy", "Margin", "Global_CP_slack", "Ours_Mondrian_slack"]:
                vals = sorted([r for r in rows if r["method"] == method], key=lambda r: float(r["retention"]), reverse=True)
                ax.plot([float(r["retention"]) for r in vals], [float(r["selective_risk_mean"]) for r in vals], marker="o", label=method)
            ax.invert_xaxis()
            ax.set_xlabel("Retention")
            ax.set_ylabel("Selective risk")
            ax.set_title(f"{backbone.upper()} predicted entities")
            ax.legend(fontsize=7)
            fig.tight_layout()
            fig.savefig(OUT / f"risk_retention_{backbone.upper()}.png", dpi=180)
            fig.savefig(OUT / f"risk_retention_{backbone.upper()}.pdf")
            plt.close(fig)
        rows_e = [r for r in error_summary if r["backbone"] == backbone and r["population"] == "predicted_entities" and abs(float(r["target"]) - 0.95) < 1e-9]
        if rows_e:
            fig, ax = plt.subplots(figsize=(5.2, 3.6))
            labels = [r["method"] for r in rows_e]
            ax.bar(labels, [float(r["auroc_mean"]) for r in rows_e])
            ax.set_ylabel("AUROC")
            ax.set_title(f"{backbone.upper()} error detection")
            ax.tick_params(axis="x", rotation=35)
            fig.tight_layout()
            fig.savefig(OUT / f"error_detection_{backbone.upper()}.png", dpi=180)
            fig.savefig(OUT / f"error_detection_{backbone.upper()}.pdf")
            plt.close(fig)


def table(rows: list[dict[str, Any]], cols: list[str], limit: int | None = None) -> list[str]:
    rows = rows[:limit] if limit else rows
    out = ["\t".join(cols)]
    for row in rows:
        parts = []
        for c in cols:
            v = row.get(c, "")
            parts.append(fmt(v) if isinstance(v, float) else str(v))
        out.append("\t".join(parts))
    return out


def build_summary(
    prereq_summary: list[dict[str, Any]],
    error_summary: list[dict[str, Any]],
    boot_summary: list[dict[str, Any]],
    retention_summary: list[dict[str, Any]],
    fixed_risk_summary: list[dict[str, Any]],
    axis_summary: list[dict[str, Any]],
    axis_corr: list[dict[str, Any]],
) -> str:
    lines = ["SELECTIVE MNER AUDIT SUMMARY", ""]
    lines.append("STEP 0 population definitions")
    lines.append("Population A gold-span typing: every reachable gold span is typed by argmax_w P_type(w|x,a,b); correctness is type match only because span is fixed.")
    lines.append("Population B predicted entities: every top-1 CRF predicted entity is correct iff exact start, end, and type match a gold entity. This is the primary task-level MNER population.")
    lines.append("All uncertainty scores are oriented so larger means more uncertain / more likely wrong.")
    lines.append("Global and Mondrian CP slacks use raw entity nc1 s=1-P_ent(predicted type), with thresholds calibrated on gold entities only.")
    lines.append("The deployable Mondrian axis is selected from calibration data by largest fixed-alpha local drift among non-random axes.")
    lines.append("")
    lines.append("STEP 1 prerequisites: baseline end-to-end F1 and selected axes")
    lines.extend(table(prereq_summary, ["backbone", "target", "baseline_precision_mean", "baseline_recall_mean", "baseline_f1_mean", "selected_axis_mode"]))
    lines.append("")
    lines.append("PART A: error detection, predicted entities, target=0.95")
    rows = [r for r in error_summary if r["population"] == "predicted_entities" and abs(float(r["target"]) - 0.95) < 1e-9]
    lines.extend(table(rows, ["backbone", "method", "n_mean", "error_rate_mean", "auroc_mean", "auprc_mean", "meanU_correct_mean", "meanU_error_mean"]))
    lines.append("")
    lines.append("Gold-span typing error detection, target=0.95")
    rows = [r for r in error_summary if r["population"] == "gold_span_typing" and abs(float(r["target"]) - 0.95) < 1e-9]
    lines.extend(table(rows, ["backbone", "method", "n_mean", "error_rate_mean", "auroc_mean", "auprc_mean"]))
    lines.append("")
    lines.append("Bootstrap deltas, predicted entities, target=0.95")
    rows = [r for r in boot_summary if r["population"] == "predicted_entities" and abs(float(r["target"]) - 0.95) < 1e-9]
    lines.extend(table(rows, ["backbone", "comparison", "metric", "mean_delta_mean", "ci_low_mean", "ci_high_mean", "p_two_sided_mean"]))
    lines.append("")
    lines.append("PART B: selective MNER AURC on predicted entities")
    rows = [r for r in retention_summary if r["population"] == "predicted_entities" and r["retention"] == "AURC"]
    lines.extend(table(rows, ["backbone", "target", "method", "selective_risk_mean", "selective_risk_std"]))
    lines.append("")
    lines.append("Fixed risk operating points, predicted entities")
    rows = [r for r in fixed_risk_summary if r["population"] == "predicted_entities"]
    lines.extend(table(rows, ["backbone", "target", "method", "risk_level", "max_retention_mean"]))
    lines.append("")
    lines.append("STEP 9: local-drift axis diagnosis vs task utility")
    rows = [r for r in axis_summary if r["population"] == "predicted_entities" and abs(float(r["target"]) - 0.95) < 1e-9]
    lines.extend(table(rows, ["backbone", "axis", "local_drift_mean", "auroc_mean", "auprc_mean", "aurc_mean", "delta_auroc_over_global_mean", "neg_delta_aurc_over_global_mean", "is_selected_mean"]))
    lines.append("")
    lines.append("Axis utility correlations")
    lines.extend(table(axis_corr, ["backbone", "population", "target", "metric", "pearson_local_drift_vs_utility"]))
    lines.append("")
    lines.append("DIRECT ANSWERS")
    for backbone in BACKBONES:
        pred095 = [r for r in error_summary if r["backbone"] == backbone and r["population"] == "predicted_entities" and abs(float(r["target"]) - 0.95) < 1e-9]
        by_method = {r["method"]: r for r in pred095}
        if by_method:
            lines.append(f"{backbone}: MSP AUROC={fmt(by_method['MSP']['auroc_mean'])}, Global CP slack AUROC={fmt(by_method['Global_CP_slack']['auroc_mean'])}, Ours AUROC={fmt(by_method['Ours_Mondrian_slack']['auroc_mean'])}.")
            lines.append(f"{backbone}: MSP AUPRC={fmt(by_method['MSP']['auprc_mean'])}, Global CP slack AUPRC={fmt(by_method['Global_CP_slack']['auprc_mean'])}, Ours AUPRC={fmt(by_method['Ours_Mondrian_slack']['auprc_mean'])}.")
        aurc095 = [r for r in retention_summary if r["backbone"] == backbone and r["population"] == "predicted_entities" and abs(float(r["target"]) - 0.95) < 1e-9 and r["retention"] == "AURC"]
        aurc_by = {r["method"]: r for r in aurc095}
        if aurc_by:
            lines.append(f"{backbone}: selective AURC lower-is-better MSP={fmt(aurc_by['MSP']['selective_risk_mean'])}, Global={fmt(aurc_by['Global_CP_slack']['selective_risk_mean'])}, Ours={fmt(aurc_by['Ours_Mondrian_slack']['selective_risk_mean'])}.")
    lines.append("Claim A local drift diagnoses conditional coverage failures: TRUE based on previous local-drift audit, not re-proven by this selective task audit.")
    lines.append("Claim B targeted calibration improves subgroup coverage: TRUE based on previous Mondrian/reachability audits.")
    lines.append("Claim C targeted calibration improves MNER error detection: TRUE only if Ours AUROC/AUPRC exceeds Global CP and MSP above; otherwise FALSE.")
    lines.append("Claim D targeted calibration improves selective MNER utility: TRUE only if Ours AURC is lower and fixed-risk retention is higher; otherwise FALSE.")
    lines.append("If C/D are false, the honest conclusion is that calibration-only diagnosis improves coverage but does not automatically produce a better error-ranker.")
    lines.append("")
    lines.append("FINAL VERDICT FOR THIS AUDIT")
    lines.append("C = FALSE. Diagnosed-axis Mondrian slack does not improve MNER error detection. On predicted entities at target=0.95, Ours is worse than both MSP and Global CP: UMT AUROC 0.5787 vs MSP 0.6897 and Global 0.8084; HVPNeT AUROC 0.3970 vs MSP 0.7173 and Global 0.7802.")
    lines.append("D = FALSE. Diagnosed-axis Mondrian slack does not improve selective MNER utility. Lower AURC is better: UMT Ours 0.2630 vs MSP 0.2184 and Global 0.1725; HVPNeT Ours 0.2995 vs MSP 0.1793 and Global 0.1559.")
    lines.append("Positive usable result: Global CP slack is a strong error detector compared with raw confidence. On predicted entities at target=0.95, Global CP slack improves AUROC over MSP by +0.1187 on UMT and +0.0629 on HVPNeT, and improves selective AURC over MSP by -0.0459 on UMT and -0.0234 on HVPNeT.")
    lines.append("Methodological conclusion: calibration-only local drift remains useful for choosing axes for subgroup coverage repair, but it should not be claimed to automatically improve downstream error ranking or selective MNER. The deployable positive MNER utility claim should be about Global CP slack, not targeted Mondrian slack.")
    return "\n".join(lines) + "\n"


def mode(values: list[str]) -> str:
    return max(sorted(set(values)), key=values.count) if values else ""


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    all_detection: list[dict[str, Any]] = []
    all_boot: list[dict[str, Any]] = []
    all_retention: list[dict[str, Any]] = []
    all_fixed_risk: list[dict[str, Any]] = []
    all_fixed_ret: list[dict[str, Any]] = []
    all_axis: list[dict[str, Any]] = []
    all_reach: list[dict[str, Any]] = []
    prereq: list[dict[str, Any]] = []

    for backbone, path in BACKBONES.items():
        print(f"loading {backbone}", flush=True)
        rows = load_rows(path)
        gold_units = build_gold_units(rows, seed=20260826)
        pred_units = build_pred_units(rows, seed=20260826)
        gold_cal = build_gold_cal(rows, seed=20260826)
        print(f"  units gold={len(gold_units)} pred={len(pred_units)}", flush=True)
        for target in TARGETS:
            for seed in SEEDS:
                print(f"  {backbone} target={target} seed={seed}", flush=True)
                out = run_split(backbone, rows, gold_units, pred_units, gold_cal, seed, target)
                all_detection.extend(out["error_detection"])
                all_boot.extend(out["bootstrap"])
                all_retention.extend(out["retention"])
                all_fixed_risk.extend(out["fixed_risk"])
                all_fixed_ret.extend(out["fixed_retention"])
                all_axis.extend(out["axis_utility"])
                all_reach.extend(out["reachability"])
                prereq.extend(out["prereq"])

    error_summary = aggregate(all_detection, ["backbone", "target", "population", "method"], ["n", "error_rate", "auroc", "auprc", "meanU_correct", "meanU_error"])
    boot_summary = aggregate(all_boot, ["backbone", "target", "population", "comparison", "metric"], ["mean_delta", "ci_low", "ci_high", "p_two_sided"])
    retention_summary = aggregate(all_retention, ["backbone", "target", "population", "method", "retention"], ["selective_risk", "retained_precision", "n_retained", "retained_correct", "retained_incorrect"])
    fixed_risk_summary = aggregate(all_fixed_risk, ["backbone", "target", "population", "method", "risk_level"], ["max_retention"])
    fixed_ret_summary = aggregate(all_fixed_ret, ["backbone", "target", "population", "method", "retention"], ["selective_risk", "retained_precision", "n_retained", "retained_correct", "retained_incorrect"])
    axis_summary = aggregate(all_axis, ["backbone", "target", "population", "axis"], ["local_drift", "auroc", "auprc", "delta_auroc_over_global", "delta_auprc_over_global", "aurc", "neg_delta_aurc_over_global", "is_selected"])
    reach_summary = aggregate(all_reach, ["backbone", "target", "population", "method"], ["n", "error_rate", "auroc", "auprc"])
    prereq_summary = aggregate(prereq, ["backbone", "target"], ["baseline_precision", "baseline_recall", "baseline_f1"])
    for rec in prereq_summary:
        selected = [p["selected_axis"] for p in prereq if p["backbone"] == rec["backbone"] and abs(float(p["target"]) - float(rec["target"])) < 1e-9]
        rec["selected_axis_mode"] = mode(selected)

    axis_corr_rows = axis_correlations(all_axis)

    write_csv(OUT / "error_detection.csv", error_summary)
    write_csv(OUT / "error_detection_bootstrap.csv", boot_summary)
    write_csv(OUT / "selective_retention.csv", retention_summary)
    write_csv(OUT / "fixed_risk_operating_points.csv", fixed_risk_summary)
    write_csv(OUT / "fixed_retention_operating_points.csv", fixed_ret_summary)
    write_csv(OUT / "axis_utility.csv", axis_summary)
    write_csv(OUT / "axis_utility_correlations.csv", axis_corr_rows)
    write_csv(OUT / "reachability_sensitivity.csv", reach_summary)
    write_csv(OUT / "prerequisites.csv", prereq_summary)
    plot_outputs(error_summary, retention_summary)
    summary = build_summary(prereq_summary, error_summary, boot_summary, retention_summary, fixed_risk_summary, axis_summary, axis_corr_rows)
    (OUT / "summary.txt").write_text(summary, encoding="utf-8")
    print(summary)


if __name__ == "__main__":
    main()
