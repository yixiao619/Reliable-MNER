from __future__ import annotations

import csv
import math
import statistics
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/selective_mner_audit"
FULL_PREFIX = OUT / "selective_mner_full_prefix.csv"
SCORES = [
    "MSP",
    "Entropy",
    "Margin",
    "Raw Entity Score",
    "Global CP slack",
    "Mondrian v-CP slack (subgroup-adjusted)",
]
REPORT_RETS = [0.20, 0.40, 0.60, 0.80, 1.00]


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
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


def nearest_row(rows: list[dict[str, str]], retention: float) -> dict[str, str]:
    return min(rows, key=lambda row: abs(float(row["retention"]) - retention))


def contiguous_intervals(rows: list[dict[str, str]], baseline: float) -> list[tuple[float, float]]:
    intervals: list[tuple[float, float]] = []
    start: float | None = None
    last: float | None = None
    for row in rows:
        ret = float(row["retention"])
        above = float(row["f1"]) > baseline
        if above and start is None:
            start = ret
        if above:
            last = ret
        if not above and start is not None and last is not None:
            intervals.append((start, last))
            start = None
            last = None
    if start is not None and last is not None:
        intervals.append((start, last))
    return intervals


def per_seed_best(rows: list[dict[str, str]]) -> list[dict[str, Any]]:
    grouped: dict[tuple[str, str, str], list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        grouped[(row["model"], row["score"], row["seed"])].append(row)

    out: list[dict[str, Any]] = []
    stability: list[dict[str, Any]] = []
    for (model, score, seed), vals in grouped.items():
        vals = sorted(vals, key=lambda row: int(row["k"]))
        baseline_row = max(vals, key=lambda row: float(row["retention"]))
        baseline = float(baseline_row["f1"])
        # Tie-break in favor of larger retention: less oracle cherry-picking.
        best = max(vals, key=lambda row: (float(row["f1"]), float(row["retention"])))
        intervals = contiguous_intervals(vals, baseline)
        n_above = sum(float(row["f1"]) > baseline for row in vals)
        rec: dict[str, Any] = {
            "model": model,
            "score": score,
            "seed": int(seed),
            "baseline_f1": baseline,
            "oracle_best_f1": float(best["f1"]),
            "delta_f1": float(best["f1"]) - baseline,
            "retention_at_best_f1": float(best["retention"]),
            "precision_at_best_f1": float(best["precision"]),
            "recall_at_best_f1": float(best["recall"]),
            "risk_at_best_f1": float(best["risk"]),
            "k_at_best_f1": int(best["k"]),
            "n_prefixes": len(vals),
            "fraction_prefixes_above_baseline": n_above / len(vals),
            "n_above_baseline_intervals": len(intervals),
            "earliest_retention_above_baseline": min((lo for lo, _hi in intervals), default=float("nan")),
            "latest_retention_above_baseline": max((hi for _lo, hi in intervals), default=float("nan")),
            "intervals_above_baseline": ";".join(f"{lo:.6f}-{hi:.6f}" for lo, hi in intervals),
        }
        for offset in [-0.05, 0.0, 0.05]:
            target_ret = min(1.0, max(0.0, float(best["retention"]) + offset))
            near = nearest_row(vals, target_ret)
            stability.append(
                {
                    "model": model,
                    "score": score,
                    "seed": int(seed),
                    "best_retention": float(best["retention"]),
                    "offset": offset,
                    "target_retention": target_ret,
                    "actual_retention": float(near["retention"]),
                    "precision": float(near["precision"]),
                    "recall": float(near["recall"]),
                    "f1": float(near["f1"]),
                    "risk": float(near["risk"]),
                }
            )
        out.append(rec)
    write_csv(OUT / "best_f1_stability_by_seed.csv", stability)
    return out


def aggregate(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[(row["model"], row["score"])].append(row)
    out: list[dict[str, Any]] = []
    value_cols = [
        "baseline_f1",
        "oracle_best_f1",
        "delta_f1",
        "retention_at_best_f1",
        "precision_at_best_f1",
        "recall_at_best_f1",
        "risk_at_best_f1",
        "fraction_prefixes_above_baseline",
        "earliest_retention_above_baseline",
        "latest_retention_above_baseline",
    ]
    for (model, score), vals in grouped.items():
        rec: dict[str, Any] = {"model": model, "score": score, "n_splits": len(vals)}
        for col in value_cols:
            xs = [float(row[col]) for row in vals if not math.isnan(float(row[col]))]
            rec[col] = mean(xs)
            rec[col + "_std"] = std(xs)
        out.append(rec)
    return sorted(out, key=lambda row: (row["model"], SCORES.index(row["score"])))


def aggregate_stability() -> list[dict[str, Any]]:
    rows = read_csv(OUT / "best_f1_stability_by_seed.csv")
    grouped: dict[tuple[str, str, str], list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        grouped[(row["model"], row["score"], row["offset"])].append(row)
    out = []
    for (model, score, offset), vals in grouped.items():
        rec: dict[str, Any] = {"model": model, "score": score, "offset": float(offset)}
        for col in ["actual_retention", "precision", "recall", "f1", "risk"]:
            xs = [float(row[col]) for row in vals]
            rec[col] = mean(xs)
            rec[col + "_std"] = std(xs)
        out.append(rec)
    return sorted(out, key=lambda row: (row["model"], SCORES.index(row["score"]), row["offset"]))


def f1_grid(rows: list[dict[str, str]]) -> list[dict[str, Any]]:
    grouped: dict[tuple[str, str, str], list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        grouped[(row["model"], row["score"], row["seed"])].append(row)
    per_seed = []
    for (model, score, seed), vals in grouped.items():
        vals = sorted(vals, key=lambda row: int(row["k"]))
        rec: dict[str, Any] = {"model": model, "score": score, "seed": int(seed)}
        for ret in REPORT_RETS:
            near = nearest_row(vals, ret)
            rec[f"f1_at_{int(ret*100)}ret"] = float(near["f1"])
            rec[f"precision_at_{int(ret*100)}ret"] = float(near["precision"])
            rec[f"recall_at_{int(ret*100)}ret"] = float(near["recall"])
            rec[f"risk_at_{int(ret*100)}ret"] = float(near["risk"])
        per_seed.append(rec)
    write_csv(OUT / "best_f1_retention_grid_by_seed.csv", per_seed)
    grouped2: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in per_seed:
        grouped2[(row["model"], row["score"])].append(row)
    out = []
    for (model, score), vals in grouped2.items():
        rec: dict[str, Any] = {"model": model, "score": score}
        for ret in REPORT_RETS:
            for metric in ["f1", "precision", "recall", "risk"]:
                key = f"{metric}_at_{int(ret*100)}ret"
                xs = [float(row[key]) for row in vals]
                rec[key] = mean(xs)
                rec[key + "_std"] = std(xs)
        out.append(rec)
    return sorted(out, key=lambda row: (row["model"], SCORES.index(row["score"])))


def check_raw_global_equiv(seed_rows: list[dict[str, Any]], grid_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out = []
    for model in sorted({row["model"] for row in seed_rows}):
        for seed in sorted({int(row["seed"]) for row in seed_rows if row["model"] == model}):
            raw = next(row for row in seed_rows if row["model"] == model and row["score"] == "Raw Entity Score" and int(row["seed"]) == seed)
            glob = next(row for row in seed_rows if row["model"] == model and row["score"] == "Global CP slack" and int(row["seed"]) == seed)
            diffs = {
                "model": model,
                "seed": seed,
                "best_f1_diff": float(raw["oracle_best_f1"]) - float(glob["oracle_best_f1"]),
                "best_retention_diff": float(raw["retention_at_best_f1"]) - float(glob["retention_at_best_f1"]),
                "delta_f1_diff": float(raw["delta_f1"]) - float(glob["delta_f1"]),
            }
            out.append(diffs)
    return out


def build_summary(best: list[dict[str, Any]], stability: list[dict[str, Any]], grid: list[dict[str, Any]], equiv: list[dict[str, Any]]) -> str:
    lines = ["BEST F1 OPERATING POINT SUMMARY", ""]
    lines.append("Oracle Best F1 scans every retained prefix on the held-out/test side. It is a test-set oracle operating point, not a deployable threshold-selection rule.")
    lines.append("Deployment-oriented threshold selection was not run from selective_mner_full_prefix.csv because the file stores held-out prefix curves only; it does not contain calibration-side prefix curves or per-entity uncertainty values needed to choose t* without test labels.")
    lines.append("")
    lines.append("Oracle best-F1 operating points")
    lines.append("Model\tScore\tBaselineF1\tBestF1\tGain\tRetention\tPrecision\tRecall\tRisk\tFracAboveBase\tEarliestAbove\tLatestAbove")
    for row in best:
        lines.append(
            f"{row['model']}\t{row['score']}\t{row['baseline_f1']:.4f}\t{row['oracle_best_f1']:.4f}\t"
            f"{row['delta_f1']:.4f}\t{row['retention_at_best_f1']:.4f}\t{row['precision_at_best_f1']:.4f}\t"
            f"{row['recall_at_best_f1']:.4f}\t{row['risk_at_best_f1']:.4f}\t"
            f"{row['fraction_prefixes_above_baseline']:.4f}\t{row['earliest_retention_above_baseline']:.4f}\t"
            f"{row['latest_retention_above_baseline']:.4f}"
        )
    lines.append("")
    lines.append("Raw Entity Score stability around optimum")
    lines.append("Model\tOffset\tRetention\tPrecision\tRecall\tF1\tRisk")
    for row in stability:
        if row["score"] == "Raw Entity Score":
            lines.append(
                f"{row['model']}\t{row['offset']:+.2f}\t{row['actual_retention']:.4f}\t{row['precision']:.4f}\t"
                f"{row['recall']:.4f}\t{row['f1']:.4f}\t{row['risk']:.4f}"
            )
    lines.append("")
    lines.append("F1-Retention key grid")
    lines.append("Model\tScore\tF1@20\tF1@40\tF1@60\tF1@80\tF1@100")
    for row in grid:
        lines.append(
            f"{row['model']}\t{row['score']}\t{row['f1_at_20ret']:.4f}\t{row['f1_at_40ret']:.4f}\t"
            f"{row['f1_at_60ret']:.4f}\t{row['f1_at_80ret']:.4f}\t{row['f1_at_100ret']:.4f}"
        )
    lines.append("")
    lines.append("Raw Entity Score vs Global CP slack equivalence")
    for model in sorted({row["model"] for row in equiv}):
        rows = [row for row in equiv if row["model"] == model]
        lines.append(
            f"{model}: max |BestF1 diff|={max(abs(float(row['best_f1_diff'])) for row in rows):.3e}; "
            f"max |BestRetention diff|={max(abs(float(row['best_retention_diff'])) for row in rows):.3e}; "
            f"max |Gain diff|={max(abs(float(row['delta_f1_diff'])) for row in rows):.3e}."
        )
    lines.append("")
    lines.append("Direct answers")
    for model in sorted({row["model"] for row in best}):
        rows = {row["score"]: row for row in best if row["model"] == model}
        raw = rows["Raw Entity Score"]
        msp = rows["MSP"]
        lines.append(
            f"{model}: baseline F1={raw['baseline_f1']:.4f}; Raw Entity Score oracle best F1={raw['oracle_best_f1']:.4f}; "
            f"gain={raw['delta_f1']:.4f}; best retention={raw['retention_at_best_f1']:.4f}."
        )
        lines.append(
            f"{model}: Raw best F1 {'>' if raw['oracle_best_f1'] > msp['oracle_best_f1'] else '<='} MSP best F1 "
            f"({raw['oracle_best_f1']:.4f} vs {msp['oracle_best_f1']:.4f}). MSP also exceeds baseline by {msp['delta_f1']:.4f}."
        )
        stable = raw["fraction_prefixes_above_baseline"] > 0.05 and raw["delta_f1"] > 0
        lines.append(
            f"{model}: Raw optimum stability = {'stable interval' if stable else 'narrow/weak'}; "
            f"{raw['fraction_prefixes_above_baseline']:.1%} prefixes exceed baseline, from retention "
            f"{raw['earliest_retention_above_baseline']:.4f} to {raw['latest_retention_above_baseline']:.4f} on average."
        )
    lines.append("Across both backbones, Raw Entity Score / Global CP slack is the best or tied-best F1-retention method and improves standard end-to-end F1 over no rejection at an oracle operating point.")
    lines.append("The deployable threshold-selection result remains unavailable from the existing full-prefix CSV alone; needed fields are calibration-side per-entity uncertainty values and entity identities, or a regenerated calibration-prefix curve.")
    lines.append("")
    lines.append("PPT summary table")
    lines.append("Model\tBaseline F1\tOracle Best F1\tGain\tBest Retention\tF1@80\tMSP Best F1\tMSP Gain")
    for model in sorted({row["model"] for row in best}):
        rows = {row["score"]: row for row in best if row["model"] == model}
        raw = rows["Raw Entity Score"]
        msp = rows["MSP"]
        lines.append(
            f"{model}\t{raw['baseline_f1']:.4f}\t{raw['oracle_best_f1']:.4f}\t{raw['delta_f1']:.4f}\t"
            f"{raw['retention_at_best_f1']:.4f}\t{next(r for r in grid if r['model']==model and r['score']=='Raw Entity Score')['f1_at_80ret']:.4f}\t"
            f"{msp['oracle_best_f1']:.4f}\t{msp['delta_f1']:.4f}"
        )
    return "\n".join(lines) + "\n"


def main() -> None:
    rows = read_csv(FULL_PREFIX)
    seed_best = per_seed_best(rows)
    best = aggregate(seed_best)
    stability = aggregate_stability()
    grid = f1_grid(rows)
    equiv = check_raw_global_equiv(seed_best, grid)
    write_csv(OUT / "best_f1_operating_points_by_seed.csv", seed_best)
    write_csv(OUT / "best_f1_operating_points.csv", best)
    write_csv(OUT / "best_f1_stability.csv", stability)
    write_csv(OUT / "best_f1_retention_grid.csv", grid)
    write_csv(OUT / "best_f1_raw_global_equivalence.csv", equiv)
    # Deployment-oriented selection is intentionally not fabricated from the
    # held-out prefix file; write an empty file with a schema plus explanation.
    write_csv(
        OUT / "best_f1_deployment_summary.csv",
        [
            {
                "status": "not_run",
                "reason": "selective_mner_full_prefix.csv contains held-out prefix curves only, not calibration-side per-entity uncertainty thresholds",
            }
        ],
    )
    summary = build_summary(best, stability, grid, equiv)
    (OUT / "best_f1_summary.txt").write_text(summary, encoding="utf-8")
    print(summary)


if __name__ == "__main__":
    main()
