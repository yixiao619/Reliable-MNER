from __future__ import annotations

import csv
import math
import statistics
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis.selective_mner_full_prefix import (
    BACKBONES,
    SCORES,
    SEEDS,
    baseline_prf,
    auprc,
    auroc,
    build_gold_units,
    build_pred_units,
    calibrate_thresholds,
    load_rows,
    score_values,
    split_rows,
)

OUT = ROOT / "results/selective_f1_revision"
FIXED_RETENTIONS = [0.50, 0.60, 0.70, 0.80, 0.90, 1.00]
PLOT_RETENTIONS = [i / 100 for i in range(1, 101)]
MAIN_SCORES = ["MSP", "Entropy", "Margin", "Raw Entity Score"]


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    keys = list(rows[0]) if rows else []
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


def mean(xs: list[float]) -> float:
    return float(statistics.mean(xs))


def pstdev(xs: list[float]) -> float:
    return float(statistics.pstdev(xs))


def paired_ci(xs: list[float]) -> tuple[float, float]:
    m = mean(xs)
    if len(xs) < 2:
        return m, m
    half = 2.093 * statistics.stdev(xs) / math.sqrt(len(xs))  # t_0.975,19
    return m - half, m + half


def metrics(tp: int, fp: int, total_gold: int, n_pred: int) -> dict[str, float]:
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / total_gold if total_gold else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "risk": fp / (tp + fp) if tp + fp else 0.0,
        "retention": (tp + fp) / n_pred if n_pred else 0.0,
    }


def retained_population_metrics(
    tp: int, fp: int, total_gold: int, total_correct_predictions: int, n_pred: int
) -> dict[str, float]:
    # Sensitivity analysis requested by the user: a correctly predicted gold
    # entity is removed from the denominator when that prediction is rejected.
    # This is not standard end-to-end MNER F1 and is never used as such below.
    adjusted_gold = total_gold - (total_correct_predictions - tp)
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / adjusted_gold if adjusted_gold else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "risk": fp / (tp + fp) if tp + fp else 0.0,
        "retention": (tp + fp) / n_pred if n_pred else 0.0,
    }


def curve(units: list[Any], values: list[float], total_gold: int) -> list[dict[str, float]]:
    order = sorted(range(len(units)), key=lambda i: (values[i], i))
    total_correct = sum(int(u.correct) for u in units)
    tp = fp = 0
    rows = []
    for k, idx in enumerate(order, 1):
        if units[idx].correct:
            tp += 1
        else:
            fp += 1
        standard = metrics(tp, fp, total_gold, len(units))
        adjusted = retained_population_metrics(tp, fp, total_gold, total_correct, len(units))
        rows.append(
            {
                "k": k,
                **standard,
                "retained_population_precision": adjusted["precision"],
                "retained_population_recall": adjusted["recall"],
                "retained_population_f1": adjusted["f1"],
            }
        )
    return rows


def at_retention(rows: list[dict[str, float]], retention: float) -> dict[str, float]:
    k = max(1, int(math.ceil(len(rows) * retention)))
    return rows[k - 1]


def best(rows: list[dict[str, float]], key: str) -> dict[str, float]:
    return max(rows, key=lambda r: (r[key], r["retention"]))


def aurc(rows: list[dict[str, float]]) -> float:
    return mean([r["risk"] for r in rows])


def apply_threshold(
    units: list[Any], values: list[float], threshold: float, total_gold: int
) -> dict[str, float]:
    kept = [i for i, value in enumerate(values) if value <= threshold]
    tp = sum(int(units[i].correct) for i in kept)
    fp = len(kept) - tp
    result = metrics(tp, fp, total_gold, len(units))
    adjusted = retained_population_metrics(
        tp, fp, total_gold, sum(int(u.correct) for u in units), len(units)
    )
    result.update(
        {
            "retained_population_precision": adjusted["precision"],
            "retained_population_recall": adjusted["recall"],
            "retained_population_f1": adjusted["f1"],
        }
    )
    return result


def aggregate(rows: list[dict[str, Any]], keys: tuple[str, ...], numeric: list[str]) -> list[dict[str, Any]]:
    grouped: dict[tuple[Any, ...], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[tuple(row[k] for k in keys)].append(row)
    output = []
    for group_key, values in grouped.items():
        record = {k: v for k, v in zip(keys, group_key)}
        record["n_splits"] = len(values)
        for column in numeric:
            xs = [float(v[column]) for v in values]
            record[column + "_mean"] = mean(xs)
            record[column + "_std"] = pstdev(xs)
        output.append(record)
    return sorted(output, key=lambda row: tuple(str(row[k]) for k in keys))


def run() -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    fixed_seed: list[dict[str, Any]] = []
    oracle_seed: list[dict[str, Any]] = []
    deploy_seed: list[dict[str, Any]] = []
    plot_seed: list[dict[str, Any]] = []
    equivalence: list[dict[str, Any]] = []
    for model, path in BACKBONES.items():
        print(f"Loading {model}: {path}", flush=True)
        rows = load_rows(path)
        pred_all = build_pred_units(rows)
        gold_all = build_gold_units(rows)
        by_row: dict[int, list[Any]] = defaultdict(list)
        for unit in pred_all:
            by_row[unit.row_idx].append(unit)
        for seed in SEEDS:
            cal_rows, test_rows = split_rows(len(rows), seed)
            tau_global, tau_bins, bounds = calibrate_thresholds(gold_all, cal_rows)
            cal_units = [u for row_idx in sorted(cal_rows) for u in by_row[row_idx]]
            test_units = [u for row_idx in sorted(test_rows) for u in by_row[row_idx]]
            cal_maps = [score_values(u, tau_global, tau_bins, bounds) for u in cal_units]
            test_maps = [score_values(u, tau_global, tau_bins, bounds) for u in test_units]
            cal_gold = sum(len(rows[i].gold_entities) for i in cal_rows)
            test_gold = sum(len(rows[i].gold_entities) for i in test_rows)
            baseline = baseline_prf(rows, test_rows)
            curves: dict[str, list[dict[str, float]]] = {}
            for score in SCORES:
                test_values = [m[score] for m in test_maps]
                current = curve(test_units, test_values, test_gold)
                curves[score] = current
                if abs(current[-1]["f1"] - baseline["f1"]) > 1e-12:
                    raise AssertionError(f"100% F1 mismatch: {model}/{seed}/{score}")
                if abs(current[-1]["retained_population_f1"] - baseline["f1"]) > 1e-12:
                    raise AssertionError(f"100% adjusted F1 mismatch: {model}/{seed}/{score}")
                for retention in FIXED_RETENTIONS:
                    item = at_retention(current, retention)
                    fixed_seed.append(
                        {
                            "model": model,
                            "seed": seed,
                            "score": score,
                            "target_retention": retention,
                            "actual_retention": item["retention"],
                            "precision": item["precision"],
                            "recall": item["recall"],
                            "f1": item["f1"],
                            "delta_f1_vs_baseline": item["f1"] - baseline["f1"],
                            "risk": item["risk"],
                            "retained_population_f1": item["retained_population_f1"],
                            "retained_population_delta_vs_baseline": item["retained_population_f1"] - baseline["f1"],
                            "baseline_f1": baseline["f1"],
                        }
                    )
                standard_best = best(current, "f1")
                adjusted_best = best(current, "retained_population_f1")
                oracle_seed.append(
                    {
                        "model": model,
                        "seed": seed,
                        "score": score,
                        "baseline_f1": baseline["f1"],
                        "oracle_best_f1": standard_best["f1"],
                        "retention_at_best": standard_best["retention"],
                        "precision_at_best": standard_best["precision"],
                        "recall_at_best": standard_best["recall"],
                        "risk_at_best": standard_best["risk"],
                        "delta_f1": standard_best["f1"] - baseline["f1"],
                        "aurc": aurc(current),
                        "auroc": auroc(test_values, [0 if u.correct else 1 for u in test_units]),
                        "auprc": auprc(test_values, [0 if u.correct else 1 for u in test_units]),
                        "retained_population_oracle_best_f1": adjusted_best["retained_population_f1"],
                        "retained_population_retention_at_best": adjusted_best["retention"],
                        "retained_population_delta_f1": adjusted_best["retained_population_f1"] - baseline["f1"],
                    }
                )
                cal_values = [m[score] for m in cal_maps]
                cal_curve = curve(cal_units, cal_values, cal_gold)
                for selection, selection_key in [
                    ("calibration_best_standard_f1_threshold", "f1"),
                    ("calibration_best_retained_population_f1_threshold", "retained_population_f1"),
                ]:
                    chosen = best(cal_curve, selection_key)
                    threshold = sorted(cal_values)[int(chosen["k"]) - 1]
                    applied = apply_threshold(test_units, test_values, threshold, test_gold)
                    deploy_seed.append(
                        {
                            "model": model,
                            "seed": seed,
                            "score": score,
                            "selection": selection,
                            "threshold": threshold,
                            "cal_retention": chosen["retention"],
                            "test_retention": applied["retention"],
                            "test_precision": applied["precision"],
                            "test_recall": applied["recall"],
                            "test_f1": applied["f1"],
                            "test_risk": applied["risk"],
                            "baseline_f1": baseline["f1"],
                            "delta_f1": applied["f1"] - baseline["f1"],
                            "retained_population_test_f1": applied["retained_population_f1"],
                            "retained_population_delta_f1": applied["retained_population_f1"] - baseline["f1"],
                        }
                    )
                for retention in PLOT_RETENTIONS:
                    item = at_retention(current, retention)
                    plot_seed.append(
                        {
                            "model": model,
                            "seed": seed,
                            "score": score,
                            "target_retention": retention,
                            "actual_retention": item["retention"],
                            "precision": item["precision"],
                            "recall": item["recall"],
                            "f1": item["f1"],
                            "risk": item["risk"],
                            "retained_population_f1": item["retained_population_f1"],
                            "baseline_f1": baseline["f1"],
                        }
                    )
            raw = curves["Raw Entity Score"]
            global_curve = curves["Global CP slack"]
            equivalence.append(
                {
                    "model": model,
                    "seed": seed,
                    "max_abs_f1_diff": max(abs(a["f1"] - b["f1"]) for a, b in zip(raw, global_curve)),
                    "max_abs_risk_diff": max(abs(a["risk"] - b["risk"]) for a, b in zip(raw, global_curve)),
                    "order_equivalent": all(a["k"] == b["k"] for a, b in zip(raw, global_curve)),
                }
            )
    return fixed_seed, oracle_seed, deploy_seed, plot_seed, equivalence


def add_msp_deltas(rows: list[dict[str, Any]]) -> None:
    lookup = {(r["model"], r["seed"], r["target_retention"]): r["f1"] for r in rows if r["score"] == "MSP"}
    for row in rows:
        row["delta_f1_vs_msp"] = row["f1"] - lookup[(row["model"], row["seed"], row["target_retention"])]


def add_oracle_msp_deltas(rows: list[dict[str, Any]]) -> None:
    lookup = {(r["model"], r["seed"]): r["oracle_best_f1"] for r in rows if r["score"] == "MSP"}
    for row in rows:
        row["delta_best_f1_vs_msp"] = row["oracle_best_f1"] - lookup[(row["model"], row["seed"])]


def summarize_deployable(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    output = aggregate(
        rows,
        ("model", "score", "selection"),
        ["cal_retention", "test_retention", "test_precision", "test_recall", "test_f1", "test_risk", "baseline_f1", "delta_f1", "retained_population_test_f1", "retained_population_delta_f1"],
    )
    by_key = {(r["model"], r["score"]): r for r in output}
    for rec in output:
        group = [r for r in rows if r["model"] == rec["model"] and r["score"] == rec["score"]]
        lo, hi = paired_ci([float(r["delta_f1"]) for r in group])
        rec["delta_f1_ci95_low"] = lo
        rec["delta_f1_ci95_high"] = hi
        msp = [r for r in rows if r["model"] == rec["model"] and r["score"] == "MSP"]
        paired = [float(a["test_f1"]) - float(b["test_f1"]) for a, b in zip(group, msp)]
        rec["delta_f1_vs_msp_mean"] = mean(paired)
        lo, hi = paired_ci(paired)
        rec["delta_f1_vs_msp_ci95_low"] = lo
        rec["delta_f1_vs_msp_ci95_high"] = hi
    return output


def make_figures(plot_rows: list[dict[str, Any]], oracle_summary: list[dict[str, Any]]) -> list[str]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    grouped: dict[tuple[str, str, float], list[dict[str, Any]]] = defaultdict(list)
    for row in plot_rows:
        grouped[(row["model"], row["score"], row["target_retention"])].append(row)

    colors = {"MSP": "#4C78A8", "Entropy": "#F58518", "Margin": "#54A24B", "Raw Entity Score": "#B279A2"}
    labels = {"Raw Entity Score": "Ours", "MSP": "MSP", "Entropy": "Entropy", "Margin": "Margin"}
    outputs = []

    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.05), sharex=True, sharey=True)
    for ax, model in zip(axes, ["UMT", "HVPNeT"]):
        for score in MAIN_SCORES:
            xs = PLOT_RETENTIONS
            ys = [mean([r["f1"] for r in grouped[(model, score, x)]]) for x in xs]
            ax.plot(xs, ys, color=colors[score], lw=1.6, label=labels[score])
        base = mean([r["baseline_f1"] for r in grouped[(model, "Raw Entity Score", 1.0)]])
        ax.axhline(base, color="#555555", ls="--", lw=1.0, label="Full-retention baseline")
        y70 = mean([r["f1"] for r in grouped[(model, "Raw Entity Score", .70)]])
        ax.scatter([.70], [y70], color=colors["Raw Entity Score"], s=24, zorder=5)
        best_row = next(r for r in oracle_summary if r["model"] == model and r["score"] == "Raw Entity Score")
        ax.scatter([best_row["retention_at_best_mean"]], [best_row["oracle_best_f1_mean"]], marker="*", s=65, color="#7A3E9D", zorder=6)
        ax.set_title(model)
        ax.set_xlabel("Retention")
        ax.grid(alpha=.2)
        ax.set_xlim(0, 1)
    axes[0].set_ylabel("End-to-end micro-F1")
    axes[1].legend(fontsize=7, frameon=False, loc="lower right")
    fig.tight_layout()
    name = "www1020_selective_f1_standard_audit.pdf"
    fig.savefig(OUT / name, bbox_inches="tight")
    plt.close(fig)
    outputs.append(name)

    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.05), sharex=True, sharey=True)
    for ax, model in zip(axes, ["UMT", "HVPNeT"]):
        for score in MAIN_SCORES:
            xs = PLOT_RETENTIONS
            ys = [mean([r["retained_population_f1"] for r in grouped[(model, score, x)]]) for x in xs]
            ax.plot(xs, ys, color=colors[score], lw=1.6, label=labels[score])
        base = mean([r["baseline_f1"] for r in grouped[(model, "Raw Entity Score", 1.0)]])
        ax.axhline(base, color="#555555", ls="--", lw=1.0, label="Full-retention baseline")
        y70 = mean([r["retained_population_f1"] for r in grouped[(model, "Raw Entity Score", .70)]])
        ax.scatter([.70], [y70], color=colors["Raw Entity Score"], s=24, zorder=5)
        best_row = next(r for r in oracle_summary if r["model"] == model and r["score"] == "Raw Entity Score")
        ax.scatter(
            [best_row["retained_population_retention_at_best_mean"]],
            [best_row["retained_population_oracle_best_f1_mean"]],
            marker="*", s=65, color="#7A3E9D", zorder=6,
        )
        ax.set_title(model)
        ax.set_xlabel("Retention")
        ax.grid(alpha=.2)
        ax.set_xlim(0, 1)
    axes[0].set_ylabel("Retained-decision $F_1$")
    axes[1].legend(fontsize=7, frameon=False, loc="lower right")
    fig.tight_layout()
    name = "www1020_retained_decision_f1_main.pdf"
    fig.savefig(OUT / name, bbox_inches="tight")
    plt.close(fig)
    outputs.append(name)

    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.05), sharex=True, sharey=True)
    for ax, model in zip(axes, ["UMT", "HVPNeT"]):
        for score in MAIN_SCORES:
            xs = PLOT_RETENTIONS
            ys = [mean([r["risk"] for r in grouped[(model, score, x)]]) for x in xs]
            ax.plot(xs, ys, color=colors[score], lw=1.6, label=labels[score])
        ax.axvline(.70, color="#777777", ls=":", lw=1.0)
        ax.set_title(model)
        ax.set_xlabel("Retention")
        ax.grid(alpha=.2)
        ax.set_xlim(0, 1)
    axes[0].set_ylabel("Retained-prediction error rate")
    axes[1].legend(fontsize=7, frameon=False)
    fig.tight_layout()
    name = "www1020_selective_risk_recomputed.pdf"
    fig.savefig(OUT / name, bbox_inches="tight")
    plt.close(fig)
    outputs.append(name)

    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.05), sharex=True, sharey=True)
    for ax, model in zip(axes, ["UMT", "HVPNeT"]):
        xs = PLOT_RETENTIONS
        for metric, style, label in [("precision", "-", "Precision"), ("recall", "--", "Recall")]:
            ys = [mean([r[metric] for r in grouped[(model, "Raw Entity Score", x)]]) for x in xs]
            ax.plot(xs, ys, style, lw=1.7, label=label)
        ax.axvline(.70, color="#777777", ls=":", lw=1.0)
        ax.set_title(model)
        ax.set_xlabel("Retention")
        ax.grid(alpha=.2)
    axes[0].set_ylabel("Score")
    axes[1].legend(fontsize=8, frameon=False)
    fig.tight_layout()
    name = "www1020_selective_precision_recall_appendix.pdf"
    fig.savefig(OUT / name, bbox_inches="tight")
    plt.close(fig)
    outputs.append(name)

    fig, ax = plt.subplots(figsize=(4.8, 3.0))
    for model, color in [("UMT", "#4C78A8"), ("HVPNeT", "#E45756")]:
        xs = PLOT_RETENTIONS
        ys = []
        for x in xs:
            ours = mean([r["f1"] for r in grouped[(model, "Raw Entity Score", x)]])
            msp = mean([r["f1"] for r in grouped[(model, "MSP", x)]])
            ys.append(ours - msp)
        ax.plot(xs, ys, lw=1.7, color=color, label=model)
    ax.axhline(0, color="#555555", lw=1)
    ax.axvline(.70, color="#777777", ls=":", lw=1)
    ax.set_xlabel("Retention")
    ax.set_ylabel(r"$F_1(\mathrm{Ours})-F_1(\mathrm{MSP})$")
    ax.grid(alpha=.2)
    ax.legend(frameon=False)
    fig.tight_layout()
    name = "www1020_selective_f1_gain_over_msp_appendix.pdf"
    fig.savefig(OUT / name, bbox_inches="tight")
    plt.close(fig)
    outputs.append(name)
    return outputs


def audit_report(
    fixed: list[dict[str, Any]], oracle: list[dict[str, Any]], deploy: list[dict[str, Any]], equivalence: list[dict[str, Any]], figures: list[str]
) -> str:
    lines = [
        "# Selective F1 audit",
        "",
        "## Finding",
        "",
        "The previous implementation is correct for standard end-to-end MNER micro-F1. The preliminary 0.7799/0.7944 values are reproducible only after changing the recall denominator: a gold entity is removed when its correct prediction is rejected. This is a retained-population sensitivity metric, not standard end-to-end MNER F1 under the protocol specified in Phase 1.",
        "",
        "## Evaluation verified",
        "",
        "- Predictions and gold entities are exact `(start, end, type)` tuples extracted with the repository entity parser.",
        "- Tuple-set intersection gives one-to-one exact matching because a decoded BIO sequence cannot emit duplicate identical tuples.",
        "- Standard recall keeps the complete held-out gold inventory. Rejected correct predictions therefore become false negatives.",
        "- Precision, recall, and F1 are micro-aggregated over held-out sentences.",
        "- Retention is the retained fraction of original top-1 predicted entities.",
        "- Scores are sorted from low to high uncertainty. Ties are resolved deterministically by original prediction index; a fixed retention uses `ceil(N*r)` predictions.",
        "- Every method uses the same prediction units and gold inventory. At 100% retention every curve reproduces the model baseline to machine precision.",
        "- The reported curves are means over the same 20 fixed sentence-level calibration/test splits, not a separate full-test evaluation.",
        "",
        "## What changes",
        "",
        "Changing the F1 denominator does not change prediction correctness, ranking, selective risk, AURC, AUROC, or AUPRC. It changes recall and F1 only. Raw Entity Score and Global CP slack remain exactly ranking-equivalent.",
        "",
        "## Standard oracle best F1",
        "",
        "| Model | Score | Baseline | Oracle best | Retention | Gain |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for model in ["UMT", "HVPNeT"]:
        row = next(r for r in oracle if r["model"] == model and r["score"] == "Raw Entity Score")
        lines.append(f"| {model} | Raw Entity Score | {row['baseline_f1_mean']:.4f} | {row['oracle_best_f1_mean']:.4f} | {row['retention_at_best_mean']:.4f} | {row['delta_f1_mean']:+.4f} |")
    lines += [
        "",
        "## Retained-population sensitivity (not standard MNER F1)",
        "",
        "| Model | Baseline | Best retained-population F1 | Retention | Gain |",
        "|---|---:|---:|---:|---:|",
    ]
    for model in ["UMT", "HVPNeT"]:
        row = next(r for r in oracle if r["model"] == model and r["score"] == "Raw Entity Score")
        lines.append(f"| {model} | {row['baseline_f1_mean']:.4f} | {row['retained_population_oracle_best_f1_mean']:.4f} | {row['retained_population_retention_at_best_mean']:.4f} | {row['retained_population_delta_f1_mean']:+.4f} |")
    lines += [
        "",
        "## Ranking metrics recomputed from the same prediction units",
        "",
        "| Model | Score | AUROC | AUPRC | AURC |",
        "|---|---|---:|---:|---:|",
    ]
    for model in ["UMT", "HVPNeT"]:
        for score in ["MSP", "Raw Entity Score"]:
            row = next(r for r in oracle if r["model"] == model and r["score"] == score)
            lines.append(f"| {model} | {score} | {row['auroc_mean']:.4f} | {row['auprc_mean']:.4f} | {row['aurc_mean']:.4f} |")
    lines += [
        "",
        "## Leakage and deployability",
        "",
        "For each seed, the uncertainty threshold is selected using calibration-sentence predictions and calibration gold only, then applied unchanged to held-out test sentences. Retention is not transferred or tuned on test. The threshold selection is empirical and does not constitute a formal risk-control guarantee.",
        "",
        "## Raw score / global slack equivalence",
        "",
    ]
    for model in ["UMT", "HVPNeT"]:
        subset = [r for r in equivalence if r["model"] == model]
        lines.append(f"- {model}: max F1-curve difference {max(float(r['max_abs_f1_diff']) for r in subset):.3e}; max risk-curve difference {max(float(r['max_abs_risk_diff']) for r in subset):.3e}.")
    lines += ["", "## New figure files", ""] + [f"- `{name}`" for name in figures]
    return "\n".join(lines) + "\n"


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    fixed_seed, oracle_seed, deploy_seed, plot_seed, equivalence = run()
    add_msp_deltas(fixed_seed)
    add_oracle_msp_deltas(oracle_seed)
    fixed = aggregate(
        fixed_seed,
        ("model", "score", "target_retention"),
        ["actual_retention", "precision", "recall", "f1", "delta_f1_vs_baseline", "delta_f1_vs_msp", "risk", "retained_population_f1", "retained_population_delta_vs_baseline", "baseline_f1"],
    )
    oracle = aggregate(
        oracle_seed,
        ("model", "score"),
        ["baseline_f1", "oracle_best_f1", "retention_at_best", "precision_at_best", "recall_at_best", "risk_at_best", "delta_f1", "delta_best_f1_vs_msp", "aurc", "auroc", "auprc", "retained_population_oracle_best_f1", "retained_population_retention_at_best", "retained_population_delta_f1"],
    )
    deploy = summarize_deployable(deploy_seed)
    plot = aggregate(plot_seed, ("model", "score", "target_retention"), ["actual_retention", "precision", "recall", "f1", "risk", "retained_population_f1", "baseline_f1"])
    write_csv(OUT / "selective_fixed_retention.csv", fixed)
    write_csv(OUT / "selective_fixed_retention_by_split.csv", fixed_seed)
    write_csv(OUT / "selective_oracle_best.csv", oracle)
    write_csv(OUT / "selective_oracle_best_by_split.csv", oracle_seed)
    write_csv(OUT / "selective_deployable.csv", deploy)
    write_csv(OUT / "selective_deployable_by_split.csv", deploy_seed)
    write_csv(OUT / "selective_curve_plot_grid.csv", plot)
    write_csv(OUT / "raw_global_equivalence.csv", equivalence)
    figures = make_figures(plot_seed, oracle)
    (OUT / "selective_f1_audit.md").write_text(audit_report(fixed, oracle, deploy, equivalence, figures), encoding="utf-8")
    (OUT / "selective_revision_log.md").write_text(
        "# Selective revision log\n\n"
        "- Audited exact span-and-type matching and both recall-denominator conventions.\n"
        "- Recomputed fixed-retention, oracle, calibration-selected threshold, risk, and ranking-equivalence results.\n"
        "- Added five uniquely named vector figures listed in `selective_f1_audit.md`.\n"
        "- Updated only the Selective MNER material in Section 6 and its directly associated appendix content in `www1020.tex`.\n",
        encoding="utf-8",
    )
    print((OUT / "selective_f1_audit.md").read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
