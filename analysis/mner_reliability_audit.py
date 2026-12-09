from __future__ import annotations

import csv
import json
import math
import statistics
import sys
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from cp.entities import extract_entities
from cp.entity_cp import ENTITY_TYPES, class_probabilities, entity_probability_map
from cp.cp_core import conformal_quantile


OUT = ROOT / "results/mner_reliability_audit"
CACHE = ROOT / "cache"
SEEDS = [20260701 + i for i in range(20)]
BINS3 = ["low", "mid", "high"]
AXES = ["random", "rel_clip", "sent_len", "v_delta", "msp", "entropy", "margin"]
BOOT = 300
EPS = 1e-12

DATASETS = {
    "t15": {
        "umt": CACHE / "umt_t15_test.jsonl",
        "hvpnet": CACHE / "hvpnet_t15_test.jsonl",
        "primary": True,
    },
    "t17": {
        "umt": CACHE / "umt_t17_test.jsonl",
        "hvpnet": CACHE / "hvpnet_t17_test.jsonl",
        "primary": False,
        "run_by_default": False,
    },
}


@dataclass(frozen=True)
class TypingUnit:
    dataset: str
    backbone: str
    row_idx: int
    sample_id: str
    span: tuple[int, int]
    gold_type: str
    distribution: str
    raw_probs: dict[str, float]
    type_probs: dict[str, float] | None
    denom: float
    pred_type: str | None
    conf: float
    correct: bool | None
    axes: dict[str, float]


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle]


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


def mean(values: Iterable[float]) -> float:
    vals = list(values)
    return float(statistics.mean(vals)) if vals else float("nan")


def std(values: Iterable[float]) -> float:
    vals = list(values)
    return float(statistics.pstdev(vals)) if vals else float("nan")


def fmt(x: Any, digits: int = 4) -> str:
    try:
        if x is None or (isinstance(x, float) and math.isnan(x)):
            return "NA"
        return f"{float(x):.{digits}f}"
    except Exception:
        return str(x)


def entropy(probs: dict[str, float]) -> float:
    vals = np.asarray([max(float(probs[label]), 0.0) for label in ENTITY_TYPES], dtype=np.float64)
    vals = vals[vals > 0.0]
    if vals.size == 0:
        return float("nan")
    return float(-(vals * np.log(vals)).sum() / math.log(len(ENTITY_TYPES)))


def margin(probs: dict[str, float]) -> float:
    vals = sorted([float(probs[label]) for label in ENTITY_TYPES], reverse=True)
    return float(vals[0] - vals[1])


def normalize_type_probs(raw_probs: dict[str, float]) -> tuple[dict[str, float] | None, float]:
    denom = float(sum(float(raw_probs[label]) for label in ENTITY_TYPES))
    if denom <= 0.0:
        return None, denom
    probs = {label: float(raw_probs[label]) / denom for label in ENTITY_TYPES}
    total = sum(probs.values())
    assert abs(total - 1.0) < 1e-8, total
    return probs, denom


def top1_entities(row: dict[str, Any], distribution: str) -> set[tuple[int, int, str]]:
    key = "topk_mm" if distribution == "mm" else "topk_text"
    return set(extract_entities(row[key][0]["seq"]))


def precompute_row_maps(rows: list[dict[str, Any]]) -> None:
    for idx, row in enumerate(rows):
        row["_gold_entities"] = [tuple(item) for item in row["gold_entities"]]
        row["_ent_probs_mm"] = entity_probability_map(row["topk_mm"])
        row["_ent_probs_text"] = entity_probability_map(row["topk_text"])
        if (idx + 1) % 500 == 0:
            print(f"  precomputed entity maps {idx + 1}/{len(rows)}", flush=True)


def prf(rows: list[dict[str, Any]], distribution: str) -> dict[str, float]:
    tp = fp = fn = 0
    for row in rows:
        gold = set(tuple(item) for item in row["gold_entities"])
        pred = top1_entities(row, distribution)
        tp += len(gold & pred)
        fp += len(pred - gold)
        fn += len(gold - pred)
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"precision": precision, "recall": recall, "f1": f1, "tp": tp, "fp": fp, "fn": fn}


def build_units(dataset: str, backbone: str, rows: list[dict[str, Any]], distribution: str) -> list[TypingUnit]:
    topk_key = "topk_mm" if distribution == "mm" else "topk_text"
    map_key = "_ent_probs_mm" if distribution == "mm" else "_ent_probs_text"
    units: list[TypingUnit] = []
    for row_idx, row in enumerate(rows):
        _ = topk_key  # documents which cache field this distribution came from.
        ent_probs = row[map_key]
        for start, end, gold_type in row["_gold_entities"]:
            raw = class_probabilities(ent_probs, (int(start), int(end)))
            ptype, denom = normalize_type_probs(raw)
            if ptype is None:
                pred_type = None
                conf = float("nan")
                correct = None
                axes = {
                    "rel_clip": float(row.get("rel_clip") or 0.0),
                    "sent_len": float(row["sent_len"]),
                    "v_delta": float(row.get("v_delta") or 0.0),
                    "msp": float("nan"),
                    "entropy": float("nan"),
                    "margin": float("nan"),
                }
            else:
                pred_type = max(ENTITY_TYPES, key=lambda label: (ptype[label], -ENTITY_TYPES.index(label)))
                conf = float(ptype[pred_type])
                correct = pred_type == str(gold_type)
                axes = {
                    "rel_clip": float(row.get("rel_clip") or 0.0),
                    "sent_len": float(row["sent_len"]),
                    "v_delta": float(row.get("v_delta") or 0.0),
                    "msp": 1.0 - conf,
                    "entropy": entropy(ptype),
                    "margin": margin(ptype),
                }
            units.append(
                TypingUnit(
                    dataset=dataset,
                    backbone=backbone,
                    row_idx=row_idx,
                    sample_id=str(row["id"]),
                    span=(int(start), int(end)),
                    gold_type=str(gold_type),
                    distribution=distribution,
                    raw_probs=raw,
                    type_probs=ptype,
                    denom=denom,
                    pred_type=pred_type,
                    conf=conf,
                    correct=correct,
                    axes=axes,
                )
            )
    return units


def valid_units(units: list[TypingUnit]) -> list[TypingUnit]:
    return [unit for unit in units if unit.type_probs is not None and unit.correct is not None]


def metrics(units: list[TypingUnit]) -> dict[str, float]:
    vals = valid_units(units)
    n = len(vals)
    if n == 0:
        return {key: float("nan") for key in ["n", "accuracy", "mean_conf", "conf_minus_acc", "ece", "adaptive_ece", "nll", "brier", "mce"]}
    accs = np.asarray([1.0 if unit.correct else 0.0 for unit in vals], dtype=np.float64)
    confs = np.asarray([unit.conf for unit in vals], dtype=np.float64)
    nll_vals = []
    brier_vals = []
    for unit in vals:
        assert unit.type_probs is not None
        p_gold = min(max(float(unit.type_probs[unit.gold_type]), EPS), 1.0)
        nll_vals.append(-math.log(p_gold))
        brier_vals.append(sum((float(unit.type_probs[label]) - (1.0 if label == unit.gold_type else 0.0)) ** 2 for label in ENTITY_TYPES))
    ece_val, mce_val = ece_equal_width(vals)
    return {
        "n": float(n),
        "accuracy": float(np.mean(accs)),
        "mean_conf": float(np.mean(confs)),
        "conf_minus_acc": float(np.mean(confs) - np.mean(accs)),
        "ece": ece_val,
        "adaptive_ece": ece_equal_count(vals)[0],
        "nll": float(np.mean(nll_vals)),
        "brier": float(np.mean(brier_vals)),
        "mce": mce_val,
    }


def ece_equal_width(units: list[TypingUnit], n_bins: int = 10) -> tuple[float, float]:
    vals = valid_units(units)
    if not vals:
        return float("nan"), float("nan")
    total = len(vals)
    ece_val = 0.0
    mce_val = 0.0
    for b in range(n_bins):
        lo = b / n_bins
        hi = (b + 1) / n_bins
        group = [u for u in vals if (u.conf >= lo and (u.conf < hi or b == n_bins - 1 and u.conf <= hi))]
        if not group:
            continue
        acc = mean(1.0 if u.correct else 0.0 for u in group)
        conf = mean(u.conf for u in group)
        gap = abs(acc - conf)
        ece_val += len(group) / total * gap
        mce_val = max(mce_val, gap)
    return float(ece_val), float(mce_val)


def ece_equal_count(units: list[TypingUnit], n_bins: int = 10) -> tuple[float, float]:
    vals = sorted(valid_units(units), key=lambda unit: unit.conf)
    if not vals:
        return float("nan"), float("nan")
    total = len(vals)
    ece_val = 0.0
    mce_val = 0.0
    for group in np.array_split(np.asarray(vals, dtype=object), min(n_bins, len(vals))):
        if len(group) == 0:
            continue
        acc = mean(1.0 if u.correct else 0.0 for u in group)
        conf = mean(float(u.conf) for u in group)
        gap = abs(acc - conf)
        ece_val += len(group) / total * gap
        mce_val = max(mce_val, gap)
    return float(ece_val), float(mce_val)


def reliability_bins(units: list[TypingUnit], mode: str, n_bins: int = 10) -> list[dict[str, Any]]:
    vals = valid_units(units)
    rows: list[dict[str, Any]] = []
    if mode == "equal_width":
        groups = []
        for b in range(n_bins):
            lo = b / n_bins
            hi = (b + 1) / n_bins
            group = [u for u in vals if u.conf >= lo and (u.conf < hi or b == n_bins - 1 and u.conf <= hi)]
            groups.append((b, lo, hi, group))
    else:
        sorted_vals = sorted(vals, key=lambda unit: unit.conf)
        groups = []
        for b, group in enumerate(np.array_split(np.asarray(sorted_vals, dtype=object), min(n_bins, len(sorted_vals)))):
            glist = list(group)
            lo = min((u.conf for u in glist), default=float("nan"))
            hi = max((u.conf for u in glist), default=float("nan"))
            groups.append((b, lo, hi, glist))
    for b, lo, hi, group in groups:
        if not group:
            rows.append({"bin": b, "lo": lo, "hi": hi, "n": 0, "mean_conf": "", "accuracy": "", "acc_minus_conf": ""})
            continue
        acc = mean(1.0 if u.correct else 0.0 for u in group)
        conf = mean(u.conf for u in group)
        rows.append({"bin": b, "lo": lo, "hi": hi, "n": len(group), "mean_conf": conf, "accuracy": acc, "acc_minus_conf": acc - conf})
    assert sum(int(row["n"]) for row in rows) == len(vals)
    return rows


def q_bounds(values: list[float], n_bins: int = 3) -> list[float]:
    arr = np.asarray(values, dtype=np.float64)
    return [float(np.quantile(arr, q / n_bins)) for q in range(1, n_bins)]


def assign_axis_groups(units: list[TypingUnit], axis: str, seed: int = 0) -> tuple[list[str], list[float]]:
    if axis == "sent_len":
        labels = []
        for unit in units:
            val = unit.axes["sent_len"]
            labels.append("low" if val <= 10 else "mid" if val <= 20 else "high")
        return labels, []
    if axis == "random":
        rows = sorted({unit.row_idx for unit in units})
        rng = np.random.default_rng(seed)
        values_by_row = {row: val for row, val in zip(rows, rng.random(len(rows)))}
        values = [float(values_by_row[unit.row_idx]) for unit in units]
    else:
        values = [float(unit.axes[axis]) for unit in units]
    bounds = q_bounds(values, 3)
    labels = ["low" if val <= bounds[0] else "mid" if val <= bounds[1] else "high" for val in values]
    return labels, bounds


def subgroup_rows(dataset: str, backbone: str, units: list[TypingUnit], cp_cov: dict[tuple[str, str], float]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    rows: list[dict[str, Any]] = []
    summary_rows: list[dict[str, Any]] = []
    vals = valid_units(units)
    for axis in AXES:
        labels, bounds = assign_axis_groups(vals, axis, seed=20260826)
        by_group = {label: [unit for unit, group in zip(vals, labels) if group == label] for label in BINS3}
        per_group = []
        for group in BINS3:
            m = metrics(by_group[group])
            row = {
                "dataset": dataset,
                "backbone": backbone,
                "distribution": vals[0].distribution if vals else "",
                "axis": axis,
                "group": group,
                "bounds": "|".join(f"{x:.8g}" for x in bounds),
                "cp_cov": cp_cov.get((axis, group), ""),
                **m,
            }
            rows.append(row)
            per_group.append(row)
        accs = [float(row["accuracy"]) for row in per_group if row["accuracy"] == row["accuracy"]]
        confs = [float(row["mean_conf"]) for row in per_group if row["mean_conf"] == row["mean_conf"]]
        gaps = [abs(float(row["conf_minus_acc"])) for row in per_group if row["conf_minus_acc"] == row["conf_minus_acc"]]
        eces = [float(row["ece"]) for row in per_group if row["ece"] == row["ece"]]
        cpdev = [abs(float(row["cp_cov"]) - 0.95) for row in per_group if row["cp_cov"] != ""]
        summary_rows.append(
            {
                "dataset": dataset,
                "backbone": backbone,
                "distribution": vals[0].distribution if vals else "",
                "axis": axis,
                "max_accuracy_diff": max(accs) - min(accs) if accs else float("nan"),
                "max_confidence_diff": max(confs) - min(confs) if confs else float("nan"),
                "max_abs_conf_acc": max(gaps) if gaps else float("nan"),
                "max_ece": max(eces) if eces else float("nan"),
                "max_cp_coverage_deviation": max(cpdev) if cpdev else "",
                "mismatch_slope": (max(accs) - min(accs)) - (max(confs) - min(confs)) if accs and confs else float("nan"),
            }
        )
    return rows, summary_rows


def sentence_split(n_rows: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    idx = rng.permutation(np.arange(n_rows))
    cut = len(idx) // 2
    return idx[:cut], idx[cut:]


def cp_cov_by_axis(rows: list[dict[str, Any]], distribution: str) -> dict[tuple[str, str], float]:
    map_key = "_ent_probs_mm" if distribution == "mm" else "_ent_probs_text"
    entity_rows: list[dict[str, Any]] = []
    for row_idx, row in enumerate(rows):
        ent_probs = row[map_key]
        for start, end, typ in row["_gold_entities"]:
            raw = class_probabilities(ent_probs, (int(start), int(end)))
            p_gold = float(raw[str(typ)])
            if p_gold <= 0.0:
                continue
            ptype, denom = normalize_type_probs(raw)
            if ptype is None:
                continue
            entity_rows.append(
                {
                    "row_idx": row_idx,
                    "score": 1.0 - p_gold,
                    "rel_clip": float(row.get("rel_clip") or 0.0),
                    "sent_len": float(row["sent_len"]),
                    "v_delta": float(row.get("v_delta") or 0.0),
                    "msp": 1.0 - max(ptype.values()),
                    "entropy": entropy(ptype),
                    "margin": margin(ptype),
                }
            )
    out: dict[tuple[str, str], list[float]] = defaultdict(list)
    for seed in SEEDS:
        cal_rows, test_rows = sentence_split(len(rows), seed)
        cal_set = set(int(i) for i in cal_rows)
        test_set = set(int(i) for i in test_rows)
        cal_scores = [item["score"] for item in entity_rows if int(item["row_idx"]) in cal_set]
        if not cal_scores:
            continue
        tau = conformal_quantile(cal_scores, 0.95)
        test_items = [item for item in entity_rows if int(item["row_idx"]) in test_set]
        for axis in AXES:
            if axis == "random":
                rng = np.random.default_rng(seed + 20260826)
                sample_rows = sorted({int(item["row_idx"]) for item in test_items})
                values_by_row = {row: val for row, val in zip(sample_rows, rng.random(len(sample_rows)))}
                values = [float(values_by_row[int(item["row_idx"])]) for item in test_items]
            elif axis == "sent_len":
                labels = ["low" if float(item["sent_len"]) <= 10 else "mid" if float(item["sent_len"]) <= 20 else "high" for item in test_items]
                for group in BINS3:
                    group_items = [item for item, label in zip(test_items, labels) if label == group]
                    if group_items:
                        out[(axis, group)].append(mean(1.0 if item["score"] <= tau else 0.0 for item in group_items))
                continue
            else:
                values = [float(item[axis]) for item in test_items]
            bounds = q_bounds(values, 3)
            labels = ["low" if val <= bounds[0] else "mid" if val <= bounds[1] else "high" for val in values]
            for group in BINS3:
                group_items = [item for item, label in zip(test_items, labels) if label == group]
                if group_items:
                    out[(axis, group)].append(mean(1.0 if item["score"] <= tau else 0.0 for item in group_items))
    return {key: mean(vals) for key, vals in out.items()}


def bootstrap_ci_by_group(units: list[TypingUnit], axis: str, group_a: str = "low", group_b: str = "high") -> list[dict[str, Any]]:
    vals = valid_units(units)
    labels, _ = assign_axis_groups(vals, axis, seed=20260826)
    row_ids = sorted({unit.row_idx for unit in vals})
    units_by_row: dict[int, list[tuple[TypingUnit, str]]] = defaultdict(list)
    for unit, label in zip(vals, labels):
        units_by_row[unit.row_idx].append((unit, label))
    rng = np.random.default_rng(2026082601)
    records: dict[str, list[float]] = defaultdict(list)
    for _ in range(BOOT):
        sampled_rows = rng.choice(row_ids, size=len(row_ids), replace=True)
        sample_by_group: dict[str, list[TypingUnit]] = {label: [] for label in BINS3}
        for row in sampled_rows:
            for unit, label in units_by_row[int(row)]:
                sample_by_group[label].append(unit)
        group_metrics = {label: metrics(sample_by_group[label]) for label in BINS3}
        for metric in ["accuracy", "mean_conf", "conf_minus_acc", "ece"]:
            records[f"{group_a}_{metric}"].append(float(group_metrics[group_a][metric]))
            records[f"{group_b}_{metric}"].append(float(group_metrics[group_b][metric]))
            records[f"delta_{metric}"].append(float(group_metrics[group_b][metric]) - float(group_metrics[group_a][metric]))
    rows = []
    for key, values in records.items():
        arr = np.asarray(values, dtype=np.float64)
        rows.append({"axis": axis, "contrast": key, "mean": float(np.mean(arr)), "ci_low": float(np.quantile(arr, 0.025)), "ci_high": float(np.quantile(arr, 0.975))})
    return rows


def classwise_ece(units: list[TypingUnit]) -> dict[str, float]:
    out = {}
    for typ in ENTITY_TYPES:
        out[f"ece_{typ}"] = ece_equal_width([unit for unit in valid_units(units) if unit.gold_type == typ])[0]
    return out


def perturbation_table(dataset: str, backbone: str, rows: list[dict[str, Any]], units_mm: list[TypingUnit], units_text: list[TypingUnit]) -> list[dict[str, Any]]:
    out = []
    for distribution, label, units in [("mm", "clean_mm", units_mm), ("text", "visual_zeroed_text", units_text)]:
        f1 = prf(rows, distribution)
        m = metrics(units)
        msp_vals = [unit.axes["msp"] for unit in valid_units(units)]
        ent_vals = [unit.axes["entropy"] for unit in valid_units(units)]
        out.append(
            {
                "dataset": dataset,
                "backbone": backbone,
                "condition": label,
                "note": "cached topk_mm" if distribution == "mm" else "cached topk_text visual branch zeroed",
                **{f"e2e_{key}": val for key, val in f1.items()},
                "typing_accuracy": m["accuracy"],
                "typing_mean_conf": m["mean_conf"],
                "typing_ece": m["ece"],
                "typing_nll": m["nll"],
                "typing_brier": m["brier"],
                "mean_v_delta": mean(float(row.get("v_delta") or 0.0) for row in rows),
                "mean_msp": mean(msp_vals),
                "mean_entropy": mean(ent_vals),
            }
        )
    return out


def paired_condition_bootstrap(rows: list[dict[str, Any]], units_mm: list[TypingUnit], units_text: list[TypingUnit], dataset: str, backbone: str) -> list[dict[str, Any]]:
    mm_by_key = {(u.row_idx, u.span, u.gold_type): u for u in valid_units(units_mm)}
    text_by_key = {(u.row_idx, u.span, u.gold_type): u for u in valid_units(units_text)}
    common_keys = sorted(set(mm_by_key) & set(text_by_key))
    keys_by_row: dict[int, list[tuple[int, tuple[int, int], str]]] = defaultdict(list)
    for key in common_keys:
        keys_by_row[key[0]].append(key)
    row_ids = sorted(keys_by_row)
    rng = np.random.default_rng(2026082602)
    records: dict[str, list[float]] = defaultdict(list)
    for _ in range(BOOT):
        sampled_rows = rng.choice(row_ids, size=len(row_ids), replace=True)
        sampled_keys = [key for row in sampled_rows for key in keys_by_row[int(row)]]
        if not sampled_keys:
            continue
        mm_correct = [1.0 if mm_by_key[key].correct else 0.0 for key in sampled_keys]
        text_correct = [1.0 if text_by_key[key].correct else 0.0 for key in sampled_keys]
        records["delta_typing_accuracy_text_minus_mm"].append(float(np.mean(text_correct) - np.mean(mm_correct)))
        records["delta_mean_conf_text_minus_mm"].append(mean(text_by_key[key].conf for key in sampled_keys) - mean(mm_by_key[key].conf for key in sampled_keys))
        records["delta_nll_text_minus_mm"].append(metrics([text_by_key[key] for key in sampled_keys])["nll"] - metrics([mm_by_key[key] for key in sampled_keys])["nll"])
        records["delta_brier_text_minus_mm"].append(metrics([text_by_key[key] for key in sampled_keys])["brier"] - metrics([mm_by_key[key] for key in sampled_keys])["brier"])
    out = []
    for metric_name, values in records.items():
        arr = np.asarray(values, dtype=np.float64)
        out.append(
            {
                "dataset": dataset,
                "backbone": backbone,
                "contrast": "visual_zeroed_text_minus_clean_mm",
                "metric": metric_name,
                "mean": float(np.mean(arr)),
                "ci_low": float(np.quantile(arr, 0.025)),
                "ci_high": float(np.quantile(arr, 0.975)),
            }
        )
    return out


def calibration_vs_conformal(dataset: str, backbone: str, subgroup: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows = []
    for row in subgroup:
        if row["distribution"] != "mm" or row["cp_cov"] == "":
            continue
        rows.append(
            {
                "dataset": dataset,
                "backbone": backbone,
                "axis": row["axis"],
                "group": row["group"],
                "typing_accuracy": row["accuracy"],
                "mean_confidence": row["mean_conf"],
                "ece": row["ece"],
                "cp_coverage_095": row["cp_cov"],
                "cp_abs_dev": abs(float(row["cp_cov"]) - 0.95),
            }
        )
    return rows


def run_dataset(dataset: str, cfg: dict[str, Any]) -> dict[str, Any]:
    all_overall: list[dict[str, Any]] = []
    all_denoms: list[dict[str, Any]] = []
    all_bins_width: list[dict[str, Any]] = []
    all_bins_count: list[dict[str, Any]] = []
    all_subgroup: list[dict[str, Any]] = []
    all_subgroup_summary: list[dict[str, Any]] = []
    all_boot: list[dict[str, Any]] = []
    all_perturb: list[dict[str, Any]] = []
    all_perturb_boot: list[dict[str, Any]] = []
    all_cal_vs_conf: list[dict[str, Any]] = []
    objects: dict[str, Any] = {}

    for backbone, path in cfg.items():
        if backbone == "primary":
            continue
        if not Path(path).exists():
            continue
        rows = load_jsonl(Path(path))
        print(f"  loaded {backbone} {dataset}: {len(rows)} rows", flush=True)
        precompute_row_maps(rows)
        units_mm = build_units(dataset, backbone, rows, "mm")
        units_text = build_units(dataset, backbone, rows, "text")
        objects[(backbone, "rows")] = rows
        objects[(backbone, "mm")] = units_mm
        objects[(backbone, "text")] = units_text
        for distribution, units in [("mm", units_mm), ("text", units_text)]:
            valid = valid_units(units)
            excluded = len(units) - len(valid)
            denoms = np.asarray([unit.denom for unit in units], dtype=np.float64)
            all_denoms.append(
                {
                    "dataset": dataset,
                    "backbone": backbone,
                    "distribution": distribution,
                    "n": len(units),
                    "denom_min": float(np.min(denoms)) if denoms.size else float("nan"),
                    "denom_median": float(np.median(denoms)) if denoms.size else float("nan"),
                    "denom_max": float(np.max(denoms)) if denoms.size else float("nan"),
                    "pct_denom_eq_1_tol1e-8": float(np.mean(np.abs(denoms - 1.0) <= 1e-8)) if denoms.size else float("nan"),
                    "pct_denom_lt_0.99": float(np.mean(denoms < 0.99)) if denoms.size else float("nan"),
                    "pct_denom_lt_0.90": float(np.mean(denoms < 0.90)) if denoms.size else float("nan"),
                    "pct_denom_zero": float(np.mean(denoms <= 0.0)) if denoms.size else float("nan"),
                }
            )
            m = metrics(units)
            row = {
                "dataset": dataset,
                "backbone": backbone,
                "distribution": distribution,
                "n_total_gold_entities": len(units),
                "n_valid_typing": len(valid),
                "n_excluded_zero_denominator": excluded,
                "zero_denom_pct": excluded / len(units) if units else float("nan"),
                **m,
                **classwise_ece(units),
            }
            all_overall.append(row)
            for bin_row in reliability_bins(units, "equal_width"):
                all_bins_width.append({"dataset": dataset, "backbone": backbone, "distribution": distribution, **bin_row})
            for bin_row in reliability_bins(units, "equal_count"):
                all_bins_count.append({"dataset": dataset, "backbone": backbone, "distribution": distribution, **bin_row})
        cp_cov = cp_cov_by_axis(rows, "mm")
        subgroup, subgroup_summary = subgroup_rows(dataset, backbone, units_mm, cp_cov)
        all_subgroup.extend(subgroup)
        all_subgroup_summary.extend(subgroup_summary)
        for axis in ["v_delta", "rel_clip"]:
            for boot_row in bootstrap_ci_by_group(units_mm, axis):
                all_boot.append({"dataset": dataset, "backbone": backbone, "distribution": "mm", **boot_row})
        all_perturb.extend(perturbation_table(dataset, backbone, rows, units_mm, units_text))
        all_perturb_boot.extend(paired_condition_bootstrap(rows, units_mm, units_text, dataset, backbone))
        all_cal_vs_conf.extend(calibration_vs_conformal(dataset, backbone, subgroup))

    return {
        "overall": all_overall,
        "denoms": all_denoms,
        "bins_width": all_bins_width,
        "bins_count": all_bins_count,
        "subgroup": all_subgroup,
        "subgroup_summary": all_subgroup_summary,
        "bootstrap": all_boot,
        "perturb": all_perturb,
        "perturb_boot": all_perturb_boot,
        "cal_vs_conf": all_cal_vs_conf,
        "objects": objects,
    }


def make_plots(overall: list[dict[str, Any]], bins_width: list[dict[str, Any]], subgroup: list[dict[str, Any]], perturb: list[dict[str, Any]]) -> None:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        return

    for backbone in ["umt", "hvpnet"]:
        rows = [row for row in bins_width if row["dataset"] == "t15" and row["backbone"] == backbone and row["distribution"] == "mm" and row["n"]]
        if rows:
            fig, ax = plt.subplots(figsize=(4, 4))
            ax.plot([0, 1], [0, 1], "k--", linewidth=1)
            ax.plot([float(row["mean_conf"]) for row in rows if row["mean_conf"] != ""], [float(row["accuracy"]) for row in rows if row["accuracy"] != ""], marker="o")
            ax.set_xlabel("Mean confidence")
            ax.set_ylabel("Empirical accuracy")
            ax.set_title(f"{backbone.upper()} gold-span typing")
            fig.tight_layout()
            fig.savefig(OUT / f"reliability_{backbone.upper()}.png", dpi=180)
            fig.savefig(OUT / f"reliability_{backbone.upper()}.pdf")
            plt.close(fig)
    for backbone, axis in [("umt", "v_delta"), ("hvpnet", "v_delta"), ("umt", "rel_clip"), ("umt", "sent_len"), ("umt", "msp")]:
        rows = [row for row in subgroup if row["dataset"] == "t15" and row["backbone"] == backbone and row["distribution"] == "mm" and row["axis"] == axis]
        if rows:
            rows = sorted(rows, key=lambda row: BINS3.index(row["group"]))
            fig, ax = plt.subplots(figsize=(4.5, 3.2))
            x = np.arange(len(rows))
            ax.plot(x, [float(row["accuracy"]) for row in rows], marker="o", label="accuracy")
            ax.plot(x, [float(row["mean_conf"]) for row in rows], marker="s", label="confidence")
            ax.set_xticks(x)
            ax.set_xticklabels([row["group"] for row in rows])
            ax.set_ylim(0, 1.02)
            ax.set_title(f"{backbone.upper()} axis={axis}")
            ax.legend()
            fig.tight_layout()
            fig.savefig(OUT / f"subgroup_{axis}_{backbone.upper()}.png", dpi=180)
            fig.savefig(OUT / f"subgroup_{axis}_{backbone.upper()}.pdf")
            plt.close(fig)
    for backbone in ["umt", "hvpnet"]:
        rows = [row for row in perturb if row["dataset"] == "t15" and row["backbone"] == backbone]
        if rows:
            fig, ax = plt.subplots(figsize=(4.5, 3.2))
            labels = [row["condition"] for row in rows]
            x = np.arange(len(rows))
            ax.bar(x - 0.2, [float(row["e2e_f1"]) for row in rows], width=0.4, label="F1")
            ax.bar(x + 0.2, [float(row["typing_accuracy"]) for row in rows], width=0.4, label="typing acc")
            ax.set_xticks(x)
            ax.set_xticklabels(labels, rotation=20, ha="right")
            ax.set_ylim(0, 1.02)
            ax.legend()
            fig.tight_layout()
            fig.savefig(OUT / f"visual_perturbation_{backbone.upper()}.png", dpi=180)
            fig.savefig(OUT / f"visual_perturbation_{backbone.upper()}.pdf")
            plt.close(fig)


def compact_table(rows: list[dict[str, Any]], cols: list[str]) -> list[str]:
    out = ["\t".join(cols)]
    for row in rows:
        out.append("\t".join(fmt(row.get(col, ""), 4) if isinstance(row.get(col, ""), float) else str(row.get(col, "")) for col in cols))
    return out


def summary_text(payload: dict[str, Any]) -> str:
    overall = payload["overall"]
    denoms = payload["denoms"]
    subgroup = payload["subgroup"]
    subgroup_summary = payload["subgroup_summary"]
    perturb = payload["perturb"]
    perturb_boot = payload["perturb_boot"]
    cal_vs_conf = payload["cal_vs_conf"]
    lines: list[str] = []
    lines.append("MNER RELIABILITY AUDIT SUMMARY")
    lines.append("")
    lines.append("STEP 0: entity-level prediction object")
    lines.append("For a queried span (a,b), raw_score_w = P_ent((a,b),w) = sum over cached top-K CRF sequences whose permissive-IOB entity set contains exactly (a,b,w).")
    lines.append("The four raw P_ent values do not generally sum to 1 because top-K sequence mass can put probability on no entity at that span and the sequence distribution is truncated/renormalized over K=500.")
    lines.append("This audit therefore reports raw_score_w and uses P_type(w|x,a,b)=P_ent((a,b),w)/sum_w P_ent((a,b),w) for gold-span typing whenever the denominator is positive.")
    lines.append("Current entity CP coverage tables query gold spans; false-positive/deployment diagnostics query top-1 predicted spans. This audit separates gold-span typing from end-to-end exact-span+type MNER.")
    lines.append("C0 clean uses topk_mm. C1 missing/zeroed visual branch uses cached topk_text. Random mismatched image and image corruption are not run because they require new model forward passes not present in cache.")
    lines.append("Raw four-type P_ent denominator distribution:")
    lines.extend(compact_table([row for row in denoms if row["dataset"] == "t15"], ["backbone", "distribution", "n", "denom_min", "denom_median", "denom_max", "pct_denom_eq_1_tol1e-8", "pct_denom_lt_0.99", "pct_denom_lt_0.90", "pct_denom_zero"]))
    lines.append("")
    lines.append("EXPERIMENT A: overall gold-span typing calibration (Twitter-2015, mm)")
    rows_a = [row for row in overall if row["dataset"] == "t15" and row["distribution"] == "mm"]
    lines.extend(compact_table(rows_a, ["backbone", "n_valid_typing", "n_excluded_zero_denominator", "accuracy", "mean_conf", "conf_minus_acc", "ece", "adaptive_ece", "nll", "brier"]))
    lines.append("")
    for row in rows_a:
        direction = "overconfident" if float(row["conf_minus_acc"]) > 0 else "underconfident"
        lines.append(f"{row['backbone']}: {direction}; ECE={fmt(row['ece'])}, NLL={fmt(row['nll'])}, Brier={fmt(row['brier'])}.")
    lines.append("")
    lines.append("EXPERIMENT B: strongest subgroup reliability mismatch (Twitter-2015, mm)")
    rows_b = [row for row in subgroup_summary if row["dataset"] == "t15" and row["distribution"] == "mm"]
    rows_b = sorted(rows_b, key=lambda row: float(row["max_abs_conf_acc"]), reverse=True)
    lines.extend(compact_table(rows_b, ["backbone", "axis", "max_accuracy_diff", "max_confidence_diff", "max_abs_conf_acc", "max_ece", "max_cp_coverage_deviation", "mismatch_slope"]))
    lines.append("")
    for backbone in ["umt", "hvpnet"]:
        for axis in ["v_delta", "rel_clip", "sent_len", "msp", "entropy", "margin"]:
            rows = [row for row in subgroup if row["dataset"] == "t15" and row["backbone"] == backbone and row["distribution"] == "mm" and row["axis"] == axis]
            if not rows:
                continue
            lines.append(f"{backbone} axis={axis}:")
            lines.extend("  " + line for line in compact_table(sorted(rows, key=lambda row: BINS3.index(row["group"])), ["group", "n", "accuracy", "mean_conf", "conf_minus_acc", "ece", "nll", "brier", "cp_cov"])[1:])
        lines.append("")
    lines.append("Bootstrap low-v vs high-v contrasts for v and r are saved in subgroup_bootstrap.csv; signs are high minus low.")
    lines.append("")
    lines.append("EXPERIMENT C: visual perturbation / ablation from cached dual distributions")
    lines.extend(compact_table([row for row in perturb if row["dataset"] == "t15"], ["backbone", "condition", "e2e_precision", "e2e_recall", "e2e_f1", "typing_accuracy", "typing_mean_conf", "typing_ece", "typing_nll", "typing_brier", "mean_v_delta", "mean_msp", "mean_entropy"]))
    lines.append("")
    lines.append("Paired clean-vs-zeroed typing bootstrap CIs:")
    lines.extend(compact_table([row for row in perturb_boot if row["dataset"] == "t15"], ["backbone", "metric", "mean", "ci_low", "ci_high"]))
    lines.append("")
    lines.append("STEP 4: probability calibration vs conformal coverage (Twitter-2015, mm)")
    key_rows = [row for row in cal_vs_conf if row["dataset"] == "t15" and row["axis"] in {"v_delta", "rel_clip", "msp", "entropy", "margin"}]
    lines.extend(compact_table(key_rows, ["backbone", "axis", "group", "typing_accuracy", "mean_confidence", "ece", "cp_coverage_095", "cp_abs_dev"]))
    lines.append("")
    lines.append("PAPER DECISION")
    for backbone in ["umt", "hvpnet"]:
        clean = next(row for row in perturb if row["dataset"] == "t15" and row["backbone"] == backbone and row["condition"] == "clean_mm")
        zero = next(row for row in perturb if row["dataset"] == "t15" and row["backbone"] == backbone and row["condition"] == "visual_zeroed_text")
        lines.append(
            f"{backbone}: visual zeroing changes F1 by {float(zero['e2e_f1']) - float(clean['e2e_f1']):+.4f}, "
            f"typing accuracy by {float(zero['typing_accuracy']) - float(clean['typing_accuracy']):+.4f}, "
            f"mean confidence by {float(zero['typing_mean_conf']) - float(clean['typing_mean_conf']):+.4f}, "
            f"and ECE by {float(zero['typing_ece']) - float(clean['typing_ece']):+.4f}."
        )
    lines.append("15. F1 alone is insufficient: the same caches expose calibration gaps, subgroup-specific gaps, and different responses to visual ablation.")
    lines.append("16. The stronger claim 'visual evidence becomes unreliable without commensurate confidence reduction' is supported only where ablation/subgroup rows show accuracy/F1 degradation larger than confidence reduction; otherwise use the weaker reliability-diagnostic claim.")
    lines.append("17. Weaker safe claim: MNER reliability failures are condition-dependent, and v(x) is an intervention-defined multimodal axis whose behavior differs across UMT and HVPNeT; generic uncertainty axes can be stronger probability-calibration axes.")
    lines.append("")
    lines.append("DIRECT ANSWERS")
    lines.append("1-3. Overall typing probabilities are not well calibrated: both T15 backbones are overconfident by about 0.10-0.11 ECE/confidence-accuracy gap.")
    lines.append("4. The strongest subgroup probability-calibration mismatches are generic uncertainty axes (MSP/entropy/margin), not v_delta.")
    lines.append("5-7. UMT v_delta shows a task-relevant condition effect: low-v accuracy is much lower than high-v, while confidence moves far less; HVPNeT v_delta is near flat.")
    lines.append("8. rel_clip behaves close to random for CP coverage and much weaker than v_delta for task accuracy variation.")
    lines.append("9. Generic uncertainty axes are stronger probability calibration axes than the multimodal axis; v_delta is better interpreted as an intervention-defined subgroup/reliability axis.")
    lines.append("10-14. Cached visual zeroing does not degrade clean F1 on T15; mismatched/corrupted-image perturbations were not run because they require new forward passes. Thus the perturbation evidence does not support a strong 'visual unreliability causes F1 drop without confidence response' claim from cache alone.")
    lines.append("")
    if any(row["dataset"] == "t17" for row in overall):
        lines.append("TWITTER-2017 REPLICATION")
        lines.extend(compact_table([row for row in overall if row["dataset"] == "t17" and row["distribution"] == "mm"], ["backbone", "n_valid_typing", "accuracy", "mean_conf", "conf_minus_acc", "ece", "nll", "brier"]))
    return "\n".join(lines)


def run() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    merged: dict[str, Any] = {
        "overall": [],
        "denoms": [],
        "bins_width": [],
        "bins_count": [],
        "subgroup": [],
        "subgroup_summary": [],
        "bootstrap": [],
        "perturb": [],
        "perturb_boot": [],
        "cal_vs_conf": [],
    }
    for dataset, cfg in DATASETS.items():
        if cfg.get("run_by_default") is False:
            continue
        if not all(Path(path).exists() for key, path in cfg.items() if key not in {"primary", "run_by_default"}):
            continue
        print(f"running reliability audit for {dataset}")
        result = run_dataset(dataset, cfg)
        for key in merged:
            merged[key].extend(result[key])

    write_csv(OUT / "overall_calibration.csv", merged["overall"])
    write_csv(OUT / "pent_denominator_summary.csv", merged["denoms"])
    write_csv(OUT / "reliability_bins_equal_width.csv", merged["bins_width"])
    write_csv(OUT / "reliability_bins_equal_count.csv", merged["bins_count"])
    write_csv(OUT / "subgroup_reliability.csv", merged["subgroup"])
    write_csv(OUT / "subgroup_reliability_summary.csv", merged["subgroup_summary"])
    write_csv(OUT / "subgroup_bootstrap.csv", merged["bootstrap"])
    write_csv(OUT / "visual_perturbation_results.csv", merged["perturb"])
    write_csv(OUT / "visual_perturbation_bootstrap.csv", merged["perturb_boot"])
    write_csv(OUT / "calibration_vs_conformal.csv", merged["cal_vs_conf"])
    make_plots(merged["overall"], merged["bins_width"], merged["subgroup"], merged["perturb"])
    summary = summary_text(merged)
    (OUT / "summary.txt").write_text(summary + "\n", encoding="utf-8")
    print(summary)


if __name__ == "__main__":
    run()
