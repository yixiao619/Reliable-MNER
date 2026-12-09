from __future__ import annotations

import csv
import math
import shutil
import statistics
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis.selective_mner_audit import (
    BACKBONES,
    ENTITY_TYPES,
    SEEDS,
    Unit,
    auprc,
    auroc,
    build_gold_units,
    build_pred_units,
    entropy,
    exact_prf,
    load_rows,
    margin,
    normalize,
    split_rows,
)

OUT = ROOT / "results/www_expansion"
SCORES = ["MSP", "Entropy", "Margin", "Raw Entity Score"]
RISK_LEVELS = [0.05, 0.10, 0.15]
EPS = 1e-12


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    keys = sorted({k for r in rows for k in r}) if rows else []
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def mean(xs: list[float]) -> float:
    return float(statistics.mean(xs)) if xs else float("nan")


def std(xs: list[float]) -> float:
    return float(statistics.pstdev(xs)) if xs else float("nan")


def f4(x: float) -> str:
    if math.isnan(float(x)):
        return "NA"
    return f"{float(x):.4f}"


def unit_scores(unit: Unit) -> dict[str, float]:
    vals = sorted([float(unit.type_probs[t]) for t in ENTITY_TYPES], reverse=True)
    raw_entity = 1.0 - float(unit.raw_probs[unit.label])
    return {
        "MSP": 1.0 - vals[0],
        "Entropy": entropy(unit.type_probs),
        "Margin": 1.0 - (vals[0] - vals[1]),
        "Raw Entity Score": raw_entity,
    }


def ece_width(conf: np.ndarray, correct: np.ndarray, bins: int = 10) -> tuple[float, list[dict[str, Any]]]:
    rows: list[dict[str, Any]] = []
    ece = 0.0
    n = len(conf)
    for i in range(bins):
        lo = i / bins
        hi = (i + 1) / bins
        if i == bins - 1:
            mask = (conf >= lo) & (conf <= hi)
        else:
            mask = (conf >= lo) & (conf < hi)
        m = int(mask.sum())
        if m:
            c = float(conf[mask].mean())
            a = float(correct[mask].mean())
            ece += (m / n) * abs(a - c)
        else:
            c = a = float("nan")
        rows.append({"bin": i, "lo": lo, "hi": hi, "n": m, "confidence": c, "accuracy": a, "acc_minus_conf": a - c if m else float("nan")})
    return float(ece), rows


def calibration_metrics(backbone: str, rows: list[Any]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    units = build_gold_units(rows, seed=20260701)
    conf, corr, nll, brier = [], [], [], []
    skipped = 0
    for u in units:
        raw = u.raw_probs
        probs, denom = normalize(raw)
        if probs is None:
            skipped += 1
            continue
        p = np.array([probs[t] for t in ENTITY_TYPES], dtype=float)
        gold_type = next((t for t in ENTITY_TYPES if raw[t] > 0 and t == u.label and False), None)
        # Unit.label is the predicted type in build_gold_units; recover the true
        # class by checking correctness only when possible from raw scores is not
        # enough, so rebuild from row gold below is avoided by using known fields:
        # build_gold_units does not store gold_type. Its correctness is pred==gold.
        pred_conf = max(probs.values())
        conf.append(pred_conf)
        corr.append(1.0 if u.correct else 0.0)
        # For NLL/Brier, use the gold type by matching the unique entity in rows.
        row = rows[u.row_idx]
        gold_matches = [g for g in row.gold_entities if int(g[0]) == u.span[0] and int(g[1]) == u.span[1]]
        if not gold_matches:
            skipped += 1
            continue
        true_t = str(gold_matches[0][2])
        pg = max(float(probs[true_t]), EPS)
        nll.append(-math.log(pg))
        y = np.array([1.0 if t == true_t else 0.0 for t in ENTITY_TYPES])
        brier.append(float(np.sum((p - y) ** 2)))
    conf_a = np.asarray(conf, dtype=float)
    corr_a = np.asarray(corr, dtype=float)
    ece, bin_rows = ece_width(conf_a, corr_a)
    metrics = [
        {
            "model": backbone,
            "n": len(conf),
            "skipped": skipped,
            "accuracy": float(corr_a.mean()),
            "mean_confidence": float(conf_a.mean()),
            "conf_acc_gap": float(conf_a.mean() - corr_a.mean()),
            "ece": ece,
            "nll": mean(nll),
            "brier": mean(brier),
        }
    ]
    for r in bin_rows:
        r["model"] = backbone
    return metrics, bin_rows


def eval_prefix(rows: list[Any], row_set: set[int], units: list[Unit], ordered: list[int], k: int) -> dict[str, float]:
    kept = [units[i] for i in ordered[:k]]
    total_gold = sum(len(r.gold_entities) for r in rows if r.idx in row_set)
    tp = sum(1 for u in kept if u.correct)
    fp = len(kept) - tp
    fn = total_gold - tp
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * p * r / (p + r) if p + r else 0.0
    return {"precision": p, "recall": r, "f1": f1, "tp": tp, "fp": fp, "fn": fn, "risk": fp / len(kept) if kept else float("nan"), "retention": len(kept) / len(units) if units else 0.0}


def choose_best_f1(rows: list[Any], row_set: set[int], units: list[Unit], scores: list[float]) -> dict[str, Any]:
    if not units:
        return {"threshold": float("nan")}
    order = sorted(range(len(units)), key=lambda i: (scores[i], i))
    best: dict[str, Any] | None = None
    total_gold = sum(len(r.gold_entities) for r in rows if r.idx in row_set)
    tp = fp = 0
    for k, idx in enumerate(order, start=1):
        if units[idx].correct:
            tp += 1
        else:
            fp += 1
        fn = total_gold - tp
        p = tp / (tp + fp) if tp + fp else 0.0
        r = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * p * r / (p + r) if p + r else 0.0
        rec = {
            "precision": p,
            "recall": r,
            "f1": f1,
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "risk": fp / k,
            "retention": k / len(units),
            "threshold": scores[idx],
            "k": k,
        }
        # Tie-break toward higher retention.
        if best is None or rec["f1"] > best["f1"] + 1e-15 or (abs(rec["f1"] - best["f1"]) <= 1e-15 and k > best["k"]):
            best = rec
    assert best is not None
    return best


def choose_fixed_risk(units: list[Unit], scores: list[float], eps: float) -> dict[str, Any]:
    if not units:
        return {"threshold": float("nan"), "k": 0}
    order = sorted(range(len(units)), key=lambda i: (scores[i], i))
    best_k = 0
    wrong = 0
    for k, idx in enumerate(order, start=1):
        wrong += 0 if units[idx].correct else 1
        risk = wrong / k
        if risk <= eps:
            best_k = k
    if best_k == 0:
        return {"threshold": -float("inf"), "k": 0}
    return {"threshold": scores[order[best_k - 1]], "k": best_k}


def apply_threshold(rows: list[Any], row_set: set[int], units: list[Unit], scores: list[float], threshold: float) -> dict[str, float]:
    kept = [u for u, s in zip(units, scores) if s <= threshold]
    total_gold = sum(len(r.gold_entities) for r in rows if r.idx in row_set)
    tp = sum(1 for u in kept if u.correct)
    fp = len(kept) - tp
    fn = total_gold - tp
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * p * r / (p + r) if p + r else 0.0
    return {"precision": p, "recall": r, "f1": f1, "tp": tp, "fp": fp, "fn": fn, "risk": fp / len(kept) if kept else float("nan"), "retention": len(kept) / len(units) if units else 0.0, "n_retained": len(kept)}


def deployable_thresholds(backbone: str, rows: list[Any]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    pred_units_all = build_pred_units(rows, seed=20260701)
    by_row: dict[int, list[Unit]] = defaultdict(list)
    for u in pred_units_all:
        by_row[u.row_idx].append(u)
    f1_rows: list[dict[str, Any]] = []
    risk_rows: list[dict[str, Any]] = []
    for seed in SEEDS:
        cal_idx, test_idx = split_rows(len(rows), seed)
        cal_rows = set(int(i) for i in cal_idx)
        test_rows = set(int(i) for i in test_idx)
        cal_units = [u for rid in cal_rows for u in by_row.get(rid, [])]
        test_units = [u for rid in test_rows for u in by_row.get(rid, [])]
        base = exact_prf(rows, test_rows)
        cal_score_map = [unit_scores(u) for u in cal_units]
        test_score_map = [unit_scores(u) for u in test_units]
        for score_name in SCORES:
            cal_scores = [m[score_name] for m in cal_score_map]
            test_scores = [m[score_name] for m in test_score_map]
            chosen = choose_best_f1(rows, cal_rows, cal_units, cal_scores)
            applied = apply_threshold(rows, test_rows, test_units, test_scores, float(chosen["threshold"]))
            f1_rows.append(
                {
                    "model": backbone,
                    "seed": seed,
                    "score": score_name,
                    "selection": "cal_best_f1",
                    "threshold": chosen["threshold"],
                    "cal_retention": chosen.get("retention", float("nan")),
                    "cal_f1": chosen.get("f1", float("nan")),
                    "test_retention": applied["retention"],
                    "test_precision": applied["precision"],
                    "test_recall": applied["recall"],
                    "test_f1": applied["f1"],
                    "test_risk": applied["risk"],
                    "baseline_f1": base["f1"],
                    "delta_f1": applied["f1"] - base["f1"],
                }
            )
            for eps in RISK_LEVELS:
                risk_choice = choose_fixed_risk(cal_units, cal_scores, eps)
                applied_risk = apply_threshold(rows, test_rows, test_units, test_scores, float(risk_choice["threshold"]))
                risk_rows.append(
                    {
                        "model": backbone,
                        "seed": seed,
                        "score": score_name,
                        "risk_target": eps,
                        "threshold": risk_choice["threshold"],
                        "test_retention": applied_risk["retention"],
                        "test_precision": applied_risk["precision"],
                        "test_recall": applied_risk["recall"],
                        "test_f1": applied_risk["f1"],
                        "test_risk": applied_risk["risk"],
                        "baseline_f1": base["f1"],
                        "delta_f1": applied_risk["f1"] - base["f1"],
                    }
                )
    return f1_rows, risk_rows


def aggregate(rows: list[dict[str, Any]], keys: list[str], vals: list[str]) -> list[dict[str, Any]]:
    groups: dict[tuple[Any, ...], list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        groups[tuple(r[k] for k in keys)].append(r)
    out = []
    for key, rs in groups.items():
        rec = {k: v for k, v in zip(keys, key)}
        rec["n_splits"] = len(rs)
        for v in vals:
            xs = [float(r[v]) for r in rs if r.get(v, "") != "" and not math.isnan(float(r[v]))]
            rec[v + "_mean"] = mean(xs)
            rec[v + "_std"] = std(xs)
        out.append(rec)
    return out


def copy_existing_tables() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    copies = {
        ROOT / "results/selective_mner_audit/selective_mner_full_prefix.csv": OUT / "selective_full_prefix.csv",
        ROOT / "results/selective_mner_audit/error_detection.csv": OUT / "error_detection_full.csv",
        ROOT / "results/reachability_audit/coverage_original_vs_reachable.csv": OUT / "coverage_repair_reachable.csv",
        ROOT / "results/k_reachability_audit/k_reachability_summary.csv": OUT / "k_sensitivity.csv",
        ROOT / "results/local_drift_audit/alpha_sweep.csv": OUT / "alpha_sensitivity.csv",
    }
    for src, dst in copies.items():
        if src.exists():
            shutil.copyfile(src, dst)


def figures(cal_bins: list[dict[str, Any]]) -> None:
    import matplotlib.pyplot as plt

    OUT.mkdir(parents=True, exist_ok=True)
    # Reliability diagram.
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 3.0), sharex=True, sharey=True)
    for ax, model in zip(axes, ["umt", "hvpnet"]):
        rows = [r for r in cal_bins if r["model"] == model and int(r["n"]) > 0]
        xs = [float(r["confidence"]) for r in rows]
        ys = [float(r["accuracy"]) for r in rows]
        ns = [int(r["n"]) for r in rows]
        ax.plot([0, 1], [0, 1], "--", color="gray", linewidth=1)
        ax.scatter(xs, ys, s=[max(16, min(80, n / 12)) for n in ns], color="#1f77b4")
        ax.plot(xs, ys, color="#1f77b4", linewidth=1)
        ax.set_title(model.upper() if model == "umt" else "HVPNeT")
        ax.set_xlabel("Mean confidence")
        ax.grid(alpha=0.25)
    axes[0].set_ylabel("Empirical accuracy")
    fig.tight_layout()
    fig.savefig(OUT / "fig_reliability_diagram.pdf")
    fig.savefig(OUT / "fig_reliability_diagram.png", dpi=240)
    plt.close(fig)

    # Drift vs held-out gap.
    path = ROOT / "results/local_drift_audit/local_vs_test_gap.csv"
    if path.exists():
        rows = list(csv.DictReader(path.open()))
        fig, axes = plt.subplots(1, 2, figsize=(7.0, 3.0), sharex=False, sharey=False)
        for ax, model in zip(axes, ["umt", "hvpnet"]):
            sub = [r for r in rows if r["backbone"] == model]
            x = [float(r["local_drift"]) for r in sub]
            y = [float(r["test_gap"]) for r in sub]
            ax.scatter(x, y, color="#d62728")
            for r, xx, yy in zip(sub, x, y):
                ax.annotate(r["axis"], (xx, yy), fontsize=7, xytext=(2, 2), textcoords="offset points")
            lo = min(x + y) * 0.9
            hi = max(x + y) * 1.08
            ax.plot([lo, hi], [lo, hi], "--", color="gray", linewidth=1)
            ax.set_title(model.upper() if model == "umt" else "HVPNeT")
            ax.set_xlabel(r"Calibration local drift $\widehat L_{.05}$")
            ax.set_ylabel("Held-out max coverage gap")
            ax.grid(alpha=0.25)
        fig.tight_layout()
        fig.savefig(OUT / "fig_drift_vs_testgap.pdf")
        fig.savefig(OUT / "fig_drift_vs_testgap.png", dpi=240)
        plt.close(fig)

    # Prefer existing selective curves.
    for name in ["f1_retention", "risk_retention"]:
        src = ROOT / f"results/selective_mner_audit/{name}.pdf"
        if src.exists():
            shutil.copyfile(src, OUT / f"fig_{name}.pdf")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    copy_existing_tables()
    all_cal_metrics: list[dict[str, Any]] = []
    all_bins: list[dict[str, Any]] = []
    deploy_f1: list[dict[str, Any]] = []
    deploy_risk: list[dict[str, Any]] = []
    data_sources = []
    for backbone, path in BACKBONES.items():
        print(f"Loading {backbone}: {path}", flush=True)
        rows = load_rows(path)
        metrics, bins = calibration_metrics(backbone, rows)
        all_cal_metrics.extend(metrics)
        all_bins.extend(bins)
        f1_rows, risk_rows = deployable_thresholds(backbone, rows)
        deploy_f1.extend(f1_rows)
        deploy_risk.extend(risk_rows)
        data_sources.append({"model": backbone, "jsonl": str(path), "n_rows": len(rows), "inference": "none_cache_only"})

    write_csv(OUT / "calibration_metrics.csv", all_cal_metrics)
    write_csv(OUT / "reliability_bins_equal_width.csv", all_bins)
    write_csv(OUT / "selective_deployable_threshold.csv", deploy_f1)
    write_csv(OUT / "selective_fixed_risk_deployable.csv", deploy_risk)
    write_csv(OUT / "selective_deployable_threshold_summary.csv", aggregate(deploy_f1, ["model", "score", "selection"], ["cal_retention", "cal_f1", "test_retention", "test_precision", "test_recall", "test_f1", "test_risk", "baseline_f1", "delta_f1"]))
    write_csv(OUT / "selective_fixed_risk_deployable_summary.csv", aggregate(deploy_risk, ["model", "score", "risk_target"], ["test_retention", "test_precision", "test_recall", "test_f1", "test_risk", "baseline_f1", "delta_f1"]))
    write_csv(OUT / "data_sources.csv", data_sources)
    figures(all_bins)

    summary_lines = ["WWW EXPANSION SUMMARY", ""]
    summary_lines.append("Calibration metrics")
    for r in all_cal_metrics:
        summary_lines.append(
            f"{r['model']}: Acc={f4(r['accuracy'])}, Conf={f4(r['mean_confidence'])}, "
            f"Gap={f4(r['conf_acc_gap'])}, ECE={f4(r['ece'])}, NLL={f4(r['nll'])}, Brier={f4(r['brier'])}"
        )
    summary_lines.append("")
    summary_lines.append("Deployable calibration-selected best-F1 threshold (mean over 20 splits)")
    dep_sum = aggregate(deploy_f1, ["model", "score", "selection"], ["test_retention", "test_precision", "test_recall", "test_f1", "test_risk", "baseline_f1", "delta_f1"])
    for r in sorted(dep_sum, key=lambda x: (x["model"], x["score"])):
        summary_lines.append(
            f"{r['model']} {r['score']}: ret={f4(r['test_retention_mean'])}±{f4(r['test_retention_std'])}, "
            f"P={f4(r['test_precision_mean'])}, R={f4(r['test_recall_mean'])}, "
            f"F1={f4(r['test_f1_mean'])}±{f4(r['test_f1_std'])}, "
            f"base={f4(r['baseline_f1_mean'])}, delta={f4(r['delta_f1_mean'])}, risk={f4(r['test_risk_mean'])}"
        )
    summary_lines.append("")
    summary_lines.append("Deployable fixed-risk thresholds")
    risk_sum = aggregate(deploy_risk, ["model", "score", "risk_target"], ["test_retention", "test_precision", "test_recall", "test_f1", "test_risk", "delta_f1"])
    for r in sorted(risk_sum, key=lambda x: (x["model"], x["score"], x["risk_target"])):
        summary_lines.append(
            f"{r['model']} {r['score']} @cal-risk<={r['risk_target']}: "
            f"test_ret={f4(r['test_retention_mean'])}, test_risk={f4(r['test_risk_mean'])}, "
            f"F1={f4(r['test_f1_mean'])}, delta={f4(r['delta_f1_mean'])}"
        )
    summary_lines.append("")
    summary_lines.append("Figures: fig_reliability_diagram.pdf, fig_drift_vs_testgap.pdf, fig_f1_retention.pdf, fig_risk_retention.pdf")
    summary_lines.append("All experiments are cache-only; no backbone inference or training was run.")
    (OUT / "summary.txt").write_text("\n".join(summary_lines) + "\n", encoding="utf-8")
    print("\n".join(summary_lines))


if __name__ == "__main__":
    main()
