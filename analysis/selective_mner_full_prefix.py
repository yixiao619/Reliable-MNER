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
TARGET = 0.95
RETENTION_GRID = [0.10, 0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80, 0.90, 1.00]
REPORT_F1_GRID = [0.20, 0.40, 0.60, 0.80, 1.00]
RISK_LEVELS = [0.05, 0.10, 0.15]
BACKBONES = {
    "UMT": CACHE / "umt_t15_test.jsonl",
    "HVPNeT": CACHE / "hvpnet_t15_test.jsonl",
}
SCORES = [
    "MSP",
    "Entropy",
    "Margin",
    "Raw Entity Score",
    "Global CP slack",
    "Mondrian v-CP slack (subgroup-adjusted)",
]


@dataclass(frozen=True)
class Row:
    idx: int
    gold_entities: set[tuple[int, int, str]]
    pred_entities: set[tuple[int, int, str]]
    ent_probs: dict[tuple[int, int, str], float]
    v_delta: float


@dataclass(frozen=True)
class PredUnit:
    row_idx: int
    entity: tuple[int, int, str]
    correct: bool
    raw_probs: dict[str, float]
    type_probs: dict[str, float]
    s_raw_entity: float
    msp: float
    entropy: float
    margin_uncertainty: float
    v_delta: float


@dataclass(frozen=True)
class GoldUnit:
    row_idx: int
    ent_type: str
    score: float
    v_delta: float


def load_rows(path: Path) -> list[Row]:
    rows: list[Row] = []
    with path.open("r", encoding="utf-8") as handle:
        for idx, line in enumerate(handle):
            raw = json.loads(line)
            pred_entities = set(extract_entities(raw["topk_mm"][0]["seq"]))
            rows.append(
                Row(
                    idx=idx,
                    gold_entities=set(tuple(item) for item in raw["gold_entities"]),
                    pred_entities=pred_entities,
                    ent_probs=entity_probability_map(raw["topk_mm"]),
                    v_delta=float(raw.get("v_delta") or 0.0),
                )
            )
            if (idx + 1) % 500 == 0:
                print(f"  loaded/precomputed {idx + 1}", flush=True)
    return rows


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    keys = sorted({key for row in rows for key in row}) if rows else []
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


def normalize(raw_probs: dict[str, float]) -> dict[str, float] | None:
    denom = float(sum(float(raw_probs[t]) for t in ENTITY_TYPES))
    if denom <= 0.0:
        return None
    probs = {t: float(raw_probs[t]) / denom for t in ENTITY_TYPES}
    assert abs(sum(probs.values()) - 1.0) < 1e-8
    return probs


def entropy_norm(probs: dict[str, float]) -> float:
    vals = np.asarray([max(float(probs[t]), 0.0) for t in ENTITY_TYPES], dtype=float)
    vals = vals[vals > 0.0]
    return float(-(vals * np.log(vals)).sum() / math.log(len(ENTITY_TYPES))) if vals.size else 0.0


def build_pred_units(rows: list[Row]) -> list[PredUnit]:
    units: list[PredUnit] = []
    for row in rows:
        for ent in sorted(row.pred_entities):
            start, end, pred_type = ent
            raw_probs = class_probabilities(row.ent_probs, (start, end))
            type_probs = normalize(raw_probs)
            if type_probs is None:
                continue
            vals = sorted([float(type_probs[t]) for t in ENTITY_TYPES], reverse=True)
            raw_p_pred = float(raw_probs[pred_type])
            units.append(
                PredUnit(
                    row_idx=row.idx,
                    entity=ent,
                    correct=ent in row.gold_entities,
                    raw_probs=raw_probs,
                    type_probs=type_probs,
                    s_raw_entity=1.0 - raw_p_pred,
                    msp=1.0 - vals[0],
                    entropy=entropy_norm(type_probs),
                    margin_uncertainty=1.0 - (vals[0] - vals[1]),
                    v_delta=row.v_delta,
                )
            )
    return units


def build_gold_units(rows: list[Row]) -> list[GoldUnit]:
    units: list[GoldUnit] = []
    for row in rows:
        for start, end, ent_type in sorted(row.gold_entities):
            raw_probs = class_probabilities(row.ent_probs, (start, end))
            p_gold = float(raw_probs[ent_type])
            if p_gold <= 0.0:
                # Unreachable gold entities cannot enter a top-K prediction set.
                # Excluding them here follows the reachable-only calibration
                # protocol established by the earlier audit.
                continue
            units.append(GoldUnit(row_idx=row.idx, ent_type=ent_type, score=1.0 - p_gold, v_delta=row.v_delta))
    return units


def split_rows(n: int, seed: int) -> tuple[set[int], set[int]]:
    rng = np.random.default_rng(seed)
    idx = rng.permutation(np.arange(n, dtype=np.int64))
    cut = len(idx) // 2
    return set(int(i) for i in idx[:cut]), set(int(i) for i in idx[cut:])


def baseline_prf(rows: list[Row], test_rows: set[int], kept_units: list[PredUnit] | None = None) -> dict[str, float]:
    pred_by_row: dict[int, set[tuple[int, int, str]]] = defaultdict(set)
    if kept_units is None:
        for row in rows:
            if row.idx in test_rows:
                pred_by_row[row.idx] = set(row.pred_entities)
    else:
        for unit in kept_units:
            pred_by_row[unit.row_idx].add(unit.entity)
    tp = fp = fn = 0
    for row in rows:
        if row.idx not in test_rows:
            continue
        pred = pred_by_row.get(row.idx, set())
        gold = row.gold_entities
        tp += len(pred & gold)
        fp += len(pred - gold)
        fn += len(gold - pred)
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"precision": precision, "recall": recall, "f1": f1, "tp": tp, "fp": fp, "fn": fn}


def v_bounds_from_gold(gold_units: list[GoldUnit], cal_rows: set[int]) -> list[float]:
    vals = np.asarray([unit.v_delta for unit in gold_units if unit.row_idx in cal_rows], dtype=float)
    return [float(np.quantile(vals, 1 / 3)), float(np.quantile(vals, 2 / 3))]


def v_bin(value: float, bounds: list[float]) -> str:
    if value <= bounds[0]:
        return "low"
    if value <= bounds[1]:
        return "mid"
    return "high"


def calibrate_thresholds(gold_units: list[GoldUnit], cal_rows: set[int]) -> tuple[float, dict[str, float], list[float]]:
    scores = [unit.score for unit in gold_units if unit.row_idx in cal_rows]
    tau_global = conformal_quantile(scores, TARGET)
    bounds = v_bounds_from_gold(gold_units, cal_rows)
    by_bin: dict[str, list[float]] = {"low": [], "mid": [], "high": []}
    for unit in gold_units:
        if unit.row_idx in cal_rows:
            by_bin[v_bin(unit.v_delta, bounds)].append(unit.score)
    tau_bins = {label: conformal_quantile(vals, TARGET) if vals else math.inf for label, vals in by_bin.items()}
    return tau_global, tau_bins, bounds


def score_values(unit: PredUnit, tau_global: float, tau_bins: dict[str, float], bounds: list[float]) -> dict[str, float]:
    return {
        "MSP": unit.msp,
        "Entropy": unit.entropy,
        "Margin": unit.margin_uncertainty,
        "Raw Entity Score": unit.s_raw_entity,
        "Global CP slack": unit.s_raw_entity - tau_global,
        "Mondrian v-CP slack (subgroup-adjusted)": unit.s_raw_entity - tau_bins[v_bin(unit.v_delta, bounds)],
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


def spearman(x: list[float], y: list[float]) -> float:
    if len(x) < 2:
        return float("nan")
    rx = rankdata_average(np.asarray(x, dtype=float))
    ry = rankdata_average(np.asarray(y, dtype=float))
    if float(np.std(rx)) == 0.0 or float(np.std(ry)) == 0.0:
        return float("nan")
    return float(np.corrcoef(rx, ry)[0, 1])


def auroc(scores: list[float], errors: list[int]) -> float:
    y = np.asarray(errors, dtype=int)
    s = np.asarray(scores, dtype=float)
    pos = int(np.sum(y == 1))
    neg = int(np.sum(y == 0))
    if pos == 0 or neg == 0:
        return float("nan")
    ranks = rankdata_average(s)
    rank_sum_pos = float(np.sum(ranks[y == 1]))
    return float((rank_sum_pos - pos * (pos + 1) / 2.0) / (pos * neg))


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
    prev_recall = np.concatenate([[0.0], recall[:-1]])
    return float(np.sum((recall - prev_recall) * precision))


def prefix_curve(
    model: str,
    seed: int,
    score_name: str,
    rows: list[Row],
    test_rows: set[int],
    units: list[PredUnit],
    scores: list[float],
) -> tuple[list[dict[str, Any]], dict[str, Any], dict[float, dict[str, float]]]:
    order = sorted(range(len(units)), key=lambda i: (scores[i], i))
    total_gold = sum(len(row.gold_entities) for row in rows if row.idx in test_rows)
    tp = fp = 0
    full_rows: list[dict[str, Any]] = []
    grid: dict[float, dict[str, float]] = {}
    risks: list[float] = []
    best_ret_at_risk = {risk: 0.0 for risk in RISK_LEVELS}
    grid_ks = {r: max(1, int(math.ceil(len(units) * r))) for r in RETENTION_GRID}
    for k, unit_idx in enumerate(order, start=1):
        unit = units[unit_idx]
        if unit.correct:
            tp += 1
        else:
            fp += 1
        precision = tp / k
        recall = tp / total_gold if total_gold else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        risk = fp / k
        retention = k / len(units)
        risks.append(risk)
        for eps in RISK_LEVELS:
            if risk <= eps:
                best_ret_at_risk[eps] = retention
        row = {
            "model": model,
            "seed": seed,
            "score": score_name,
            "k": k,
            "retention": retention,
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "risk": risk,
        }
        full_rows.append(row)
        for r, kk in grid_ks.items():
            if k == kk:
                grid[r] = row
    aurc = float(np.mean(risks)) if risks else float("nan")
    summary = {
        "model": model,
        "seed": seed,
        "score": score_name,
        "aurc": aurc,
        "retention_at_5risk": best_ret_at_risk[0.05],
        "retention_at_10risk": best_ret_at_risk[0.10],
        "retention_at_15risk": best_ret_at_risk[0.15],
    }
    for r in RETENTION_GRID:
        item = grid[r]
        summary[f"precision_at_{int(r * 100)}ret"] = item["precision"]
        summary[f"recall_at_{int(r * 100)}ret"] = item["recall"]
        summary[f"f1_at_{int(r * 100)}ret"] = item["f1"]
        summary[f"risk_at_{int(r * 100)}ret"] = item["risk"]
    return full_rows, summary, grid


def exact_order_equal(x: list[float], y: list[float]) -> bool:
    ox = sorted(range(len(x)), key=lambda i: (x[i], i))
    oy = sorted(range(len(y)), key=lambda i: (y[i], i))
    return ox == oy


def run_model(model: str, path: Path) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    print(f"loading {model}", flush=True)
    rows = load_rows(path)
    pred_units_all = build_pred_units(rows)
    gold_units = build_gold_units(rows)
    print(f"  predicted entity units={len(pred_units_all)} reachable gold calibration units={len(gold_units)}", flush=True)
    full_prefix: list[dict[str, Any]] = []
    summary_rows: list[dict[str, Any]] = []
    grid_rows: list[dict[str, Any]] = []
    equiv_rows: list[dict[str, Any]] = []
    for seed in SEEDS:
        cal_rows, test_rows = split_rows(len(rows), seed)
        tau_global, tau_bins, bounds = calibrate_thresholds(gold_units, cal_rows)
        units = [unit for unit in pred_units_all if unit.row_idx in test_rows]
        baseline = baseline_prf(rows, test_rows)
        all_score_values = [score_values(unit, tau_global, tau_bins, bounds) for unit in units]
        errors = [0 if unit.correct else 1 for unit in units]
        raw_scores = [vals["Raw Entity Score"] for vals in all_score_values]
        global_scores = [vals["Global CP slack"] for vals in all_score_values]
        raw_rows: list[dict[str, Any]] | None = None
        global_rows: list[dict[str, Any]] | None = None
        raw_summary: dict[str, Any] | None = None
        global_summary: dict[str, Any] | None = None
        for score_name in SCORES:
            scores = [vals[score_name] for vals in all_score_values]
            rows_full, summary, grid = prefix_curve(model, seed, score_name, rows, test_rows, units, scores)
            summary.update(
                {
                    "baseline_precision": baseline["precision"],
                    "baseline_recall": baseline["recall"],
                    "baseline_f1": baseline["f1"],
                    "n_pred_entities": len(units),
                    "n_gold_entities": sum(len(row.gold_entities) for row in rows if row.idx in test_rows),
                    "auroc": auroc(scores, errors),
                    "auprc": auprc(scores, errors),
                }
            )
            if abs(summary["f1_at_100ret"] - baseline["f1"]) > 1e-12:
                raise RuntimeError(f"100% retention F1 does not match baseline for {model}/{seed}/{score_name}")
            full_prefix.extend(rows_full)
            summary_rows.append(summary)
            for r, item in grid.items():
                grid_rows.append(item)
            if score_name == "Raw Entity Score":
                raw_rows, raw_summary = rows_full, summary
            elif score_name == "Global CP slack":
                global_rows, global_summary = rows_full, summary
        assert raw_rows is not None and global_rows is not None and raw_summary is not None and global_summary is not None
        equiv_rows.append(
            {
                "model": model,
                "seed": seed,
                "spearman": spearman(raw_scores, global_scores),
                "order_equal": exact_order_equal(raw_scores, global_scores),
                "auroc_diff": raw_summary["auroc"] - global_summary["auroc"],
                "auprc_diff": raw_summary["auprc"] - global_summary["auprc"],
                "aurc_diff": raw_summary["aurc"] - global_summary["aurc"],
                "max_abs_f1_curve_diff": max(abs(float(a["f1"]) - float(b["f1"])) for a, b in zip(raw_rows, global_rows)),
                "max_abs_risk_curve_diff": max(abs(float(a["risk"]) - float(b["risk"])) for a, b in zip(raw_rows, global_rows)),
            }
        )
    return full_prefix, summary_rows, grid_rows, equiv_rows


def aggregate_summary(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    by_key: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        by_key[(row["model"], row["score"])].append(row)
    out: list[dict[str, Any]] = []
    for (model, score), vals in by_key.items():
        rec: dict[str, Any] = {"model": model, "score": score}
        numeric_cols = [key for key in vals[0] if key not in {"model", "seed", "score"}]
        for col in numeric_cols:
            xs = [float(row[col]) for row in vals]
            rec[col] = mean(xs)
            rec[col + "_std"] = std(xs)
        out.append(rec)
    return sorted(out, key=lambda r: (r["model"], SCORES.index(r["score"])))


def make_plots(grid_rows: list[dict[str, Any]]) -> None:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        return
    for metric, ylabel, stem in [("risk", "Selective risk", "risk_retention"), ("f1", "End-to-end F1", "f1_retention")]:
        fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.0), sharey=False)
        for ax, model in zip(axes, BACKBONES):
            for score in SCORES:
                rows = [r for r in grid_rows if r["model"] == model and r["score"] == score]
                grouped: dict[float, list[float]] = defaultdict(list)
                for row in rows:
                    grouped[round(float(row["retention"]), 2)].append(float(row[metric]))
                xs = sorted(grouped)
                ys = [mean(grouped[x]) for x in xs]
                linestyle = "--" if score == "Global CP slack" else "-"
                label = score.replace(" (subgroup-adjusted)", "")
                ax.plot(xs, ys, marker="o", linewidth=1.4, linestyle=linestyle, label=label)
            ax.set_title(model)
            ax.set_xlabel("Retention")
            ax.set_ylabel(ylabel)
            ax.legend(fontsize=6)
        fig.tight_layout()
        fig.savefig(OUT / f"{stem}.png", dpi=180)
        fig.savefig(OUT / f"{stem}.pdf")
        plt.close(fig)


def compact_report(summary: list[dict[str, Any]], equiv: list[dict[str, Any]]) -> str:
    lines: list[str] = []
    lines.append("SELECTIVE MNER FULL-PREFIX REPORT")
    lines.append("")
    lines.append("Population: end-to-end top-1 predicted entities. Correctness is exact start/end/type match.")
    lines.append("Calibration: reachable gold entities in each calibration split; pooled tau_global for Global CP slack, so Raw Entity Score and Global CP slack must be ranking-equivalent.")
    lines.append("Larger uncertainty score means more uncertain; retained prefixes sort uncertainty low to high.")
    lines.append("")
    lines.append("Baseline F1")
    for model in BACKBONES:
        base = next(r for r in summary if r["model"] == model and r["score"] == "Raw Entity Score")
        lines.append(f"{model}: P={base['baseline_precision']:.4f}, R={base['baseline_recall']:.4f}, F1={base['baseline_f1']:.4f}")
    lines.append("")
    lines.append("AURC and fixed-risk retention")
    lines.append("Model\tScore\tAURC\tAUROC\tAUPRC\tRet@5%\tRet@10%\tRet@15%")
    for row in summary:
        lines.append(
            f"{row['model']}\t{row['score']}\t{row['aurc']:.4f}\t{row['auroc']:.4f}\t{row['auprc']:.4f}\t"
            f"{row['retention_at_5risk']:.4f}\t{row['retention_at_10risk']:.4f}\t{row['retention_at_15risk']:.4f}"
        )
    lines.append("")
    lines.append("F1-Retention key points")
    lines.append("Model\tScore\tF1@20\tF1@40\tF1@60\tF1@80\tF1@100")
    for row in summary:
        lines.append(
            f"{row['model']}\t{row['score']}\t{row['f1_at_20ret']:.4f}\t{row['f1_at_40ret']:.4f}\t"
            f"{row['f1_at_60ret']:.4f}\t{row['f1_at_80ret']:.4f}\t{row['f1_at_100ret']:.4f}"
        )
    lines.append("")
    lines.append("Raw Entity Score vs Global CP slack equivalence")
    for model in BACKBONES:
        rows = [r for r in equiv if r["model"] == model]
        lines.append(
            f"{model}: Spearman mean={mean([float(r['spearman']) for r in rows]):.12f}; "
            f"order_equal={sum(bool(r['order_equal']) for r in rows)}/{len(rows)}; "
            f"max |AUROC diff|={max(abs(float(r['auroc_diff'])) for r in rows):.3e}; "
            f"max |AUPRC diff|={max(abs(float(r['auprc_diff'])) for r in rows):.3e}; "
            f"max |AURC diff|={max(abs(float(r['aurc_diff'])) for r in rows):.3e}; "
            f"max |F1 curve diff|={max(abs(float(r['max_abs_f1_curve_diff'])) for r in rows):.3e}"
        )
    lines.append("")
    lines.append("Direct answers")
    for model in BACKBONES:
        rows = {r["score"]: r for r in summary if r["model"] == model}
        raw = rows["Raw Entity Score"]
        best_risk = min(rows.values(), key=lambda r: r["aurc"])
        best_f1_80 = max(rows.values(), key=lambda r: r["f1_at_80ret"])
        lines.append(
            f"{model}: Raw Entity Score vs MSP/Entropy/Margin: "
            f"AURC {raw['aurc']:.4f} vs MSP {rows['MSP']['aurc']:.4f}, Entropy {rows['Entropy']['aurc']:.4f}, Margin {rows['Margin']['aurc']:.4f}; "
            f"AUROC {raw['auroc']:.4f} vs MSP {rows['MSP']['auroc']:.4f}."
        )
        lines.append(f"{model}: best Risk-Retention method by AURC is {best_risk['score']} ({best_risk['aurc']:.4f}).")
        lines.append(f"{model}: best F1-Retention method at 80% retention is {best_f1_80['score']} (F1={best_f1_80['f1_at_80ret']:.4f}).")
        stable = raw["f1_at_80ret"] > rows["MSP"]["f1_at_80ret"] and raw["f1_at_60ret"] > rows["MSP"]["f1_at_60ret"]
        lines.append(f"{model}: stable same-retention F1 gain from entity uncertainty over MSP at 60/80% retention: {stable}.")
    lines.append("Raw Entity Score and Global CP slack are theoretically and empirically ranking-equivalent under pooled tau_global; use one curve in the paper and mention the equivalence.")
    lines.append("If Risk-Retention and F1-Retention differ, the reason is denominator choice: selective risk conditions on retained predictions, while end-to-end F1 keeps the full gold denominator, so rejection raises precision but can reduce recall.")
    lines.append("")
    lines.append("Paper/PPT summary table")
    lines.append("Model\tBest risk score\tAURC\tRaw/Global AUROC\tMSP AUROC\tRaw F1@80\tMSP F1@80\tBaseline F1")
    for model in BACKBONES:
        rows = {r["score"]: r for r in summary if r["model"] == model}
        best_risk = min(rows.values(), key=lambda r: r["aurc"])
        raw = rows["Raw Entity Score"]
        lines.append(
            f"{model}\t{best_risk['score']}\t{best_risk['aurc']:.4f}\t{raw['auroc']:.4f}\t"
            f"{rows['MSP']['auroc']:.4f}\t{raw['f1_at_80ret']:.4f}\t{rows['MSP']['f1_at_80ret']:.4f}\t{raw['baseline_f1']:.4f}"
        )
    return "\n".join(lines) + "\n"


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    all_full: list[dict[str, Any]] = []
    all_summary_seed: list[dict[str, Any]] = []
    all_grid: list[dict[str, Any]] = []
    all_equiv: list[dict[str, Any]] = []
    for model, path in BACKBONES.items():
        full, summary_rows, grid_rows, equiv_rows = run_model(model, path)
        all_full.extend(full)
        all_summary_seed.extend(summary_rows)
        all_grid.extend(grid_rows)
        all_equiv.extend(equiv_rows)
    summary = aggregate_summary(all_summary_seed)
    write_csv(OUT / "selective_mner_full_prefix.csv", all_full)
    write_csv(OUT / "selective_mner_summary_by_seed.csv", all_summary_seed)
    write_csv(OUT / "selective_mner_summary.csv", summary)
    write_csv(OUT / "selective_mner_plot_grid.csv", all_grid)
    write_csv(OUT / "raw_global_equivalence.csv", all_equiv)
    make_plots(all_grid)
    report = compact_report(summary, all_equiv)
    (OUT / "summary.txt").write_text(report, encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
