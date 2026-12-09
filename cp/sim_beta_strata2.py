from __future__ import annotations

import csv
import math
import os
from pathlib import Path
from typing import Any

import numpy as np
from scipy import stats


ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "cache"
FIGS = ROOT / "figs"


def read_csv(path: Path) -> list[dict[str, Any]]:
    out = []
    with path.open("r", encoding="utf-8") as f:
        for raw in csv.DictReader(f):
            row = {}
            for key, value in raw.items():
                if value in {"True", "False"}:
                    row[key] = value == "True"
                else:
                    try:
                        row[key] = float(value)
                    except ValueError:
                        row[key] = value
            out.append(row)
    return out


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def trimmed_mean(values: list[float], trim: float = 0.10) -> float:
    arr = np.sort(np.array(values, dtype=np.float64))
    k = int(math.floor(len(arr) * trim))
    if 2 * k >= len(arr):
        return float(np.mean(arr))
    return float(np.mean(arr[k : len(arr) - k]))


def iqr(values: list[float]) -> float:
    arr = np.array(values, dtype=np.float64)
    return float(np.percentile(arr, 75) - np.percentile(arr, 25))


def summarize(values: list[float]) -> dict[str, float]:
    return {
        "mean": float(np.mean(values)),
        "median": float(np.median(values)),
        "trimmed_mean": trimmed_mean(values),
        "iqr": iqr(values),
    }


def sign(value: float) -> int:
    if value > 0:
        return 1
    if value < 0:
        return -1
    return 0


def infer_a_v_sq(row: dict[str, Any]) -> float:
    beta_raw = float(row["beta_raw"])
    gamma = float(row["gamma"])
    sigma_t = float(row["sigma_t"])
    sigma_mm = float(row["sigma_mm"])
    rho = float(row["rho"])
    c = rho * sigma_t * sigma_mm
    denom = beta_raw * gamma * gamma - gamma
    numer = sigma_t * sigma_t - c - beta_raw * (sigma_mm * sigma_mm + sigma_t * sigma_t - 2.0 * c)
    if abs(denom) < 1e-12:
        return float(row["s_v"]) ** 2
    return float(numer / denom)


def merge_rows() -> list[dict[str, Any]]:
    scatter = {int(row["config_id"]): row for row in read_csv(CACHE / "sim_beta_scatter.csv")}
    regret = {int(row["config_id"]): row for row in read_csv(CACHE / "sim_beta_regret.csv")}
    rows = []
    for config_id, reg in regret.items():
        sc = scatter[config_id]
        residual = float(sc["beta_hat_size"]) - float(sc["beta_clip"])
        d_value = float(sc["d_value"])
        if not bool(sc["is_inner"]):
            group = "boundary"
        elif d_value < -0.5:
            group = "D<-0.5"
        elif abs(d_value) <= 0.5:
            group = "|D|<=0.5"
        else:
            group = "D>0.5"
        row = {
            **{k: sc[k] for k in ["config_id", "gamma", "s_v", "s_t", "sigma_t", "sigma_mm", "rho", "beta_clip", "beta_hat_size", "d_value", "size_range", "size_std_beta05", "qc_keep", "is_inner"]},
            "a_v_sq": infer_a_v_sq(sc),
            "residual": residual,
            "abs_residual": abs(residual),
            "sign_correct": sign(float(sc["beta_hat_size"]) - 0.5) == sign(d_value),
            "snr": float(sc["size_range"]) / max(float(sc["size_std_beta05"]), 1e-12),
            "group": group,
            **{k: reg[k] for k in ["reg_star", "reg_half", "reg_text", "reg_mm"]},
        }
        rows.append(row)
    return rows


def group_stats(rows: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "n": len(rows),
        "median_residual": float(np.median([row["residual"] for row in rows])) if rows else math.nan,
        "mae": float(np.mean([row["abs_residual"] for row in rows])) if rows else math.nan,
        "median_reg_star": float(np.median([row["reg_star"] for row in rows])) if rows else math.nan,
        "p90_reg_star": float(np.percentile([row["reg_star"] for row in rows], 90)) if rows else math.nan,
        "max_reg_star": float(np.max([row["reg_star"] for row in rows])) if rows else math.nan,
        "median_reg_half": float(np.median([row["reg_half"] for row in rows])) if rows else math.nan,
        "sign_accuracy": float(np.mean([row["sign_correct"] for row in rows])) if rows else math.nan,
    }


def c1_scaling_stats(rows: list[dict[str, Any]]) -> dict[str, Any]:
    scaling = read_csv(CACHE / "sim_beta_scaling.csv")
    by_n = {}
    for n in [10_000, 50_000, 250_000]:
        vals = [float(row["beta_hat_size"]) - float(row["beta_clip"]) for row in scaling if int(row["n_test"]) == n]
        by_n[str(n)] = summarize(vals)
    inner_vals = [row["residual"] for row in rows if row["is_inner"]]
    by_n["inner_119_10k"] = summarize(inner_vals)
    return by_n


def c3_sign_errors(rows: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    inner = [row for row in rows if row["is_inner"]]
    wrong = [row for row in inner if not row["sign_correct"]]
    neg = [row for row in inner if row["d_value"] < 0]
    neg_abs_q25 = float(np.percentile([abs(row["d_value"]) for row in neg], 25)) if neg else math.nan
    table = {
        "D<0": {
            "correct": sum(1 for row in inner if row["d_value"] < 0 and row["sign_correct"]),
            "wrong": sum(1 for row in inner if row["d_value"] < 0 and not row["sign_correct"]),
        },
        "D>0": {
            "correct": sum(1 for row in inner if row["d_value"] > 0 and row["sign_correct"]),
            "wrong": sum(1 for row in inner if row["d_value"] > 0 and not row["sign_correct"]),
        },
    }
    fisher_matrix = [
        [table["D<0"]["correct"], table["D<0"]["wrong"]],
        [table["D>0"]["correct"], table["D>0"]["wrong"]],
    ]
    _odds, p_value = stats.fisher_exact(fisher_matrix)
    info = {
        "all_wrong_d_negative": all(row["d_value"] < 0 for row in wrong),
        "neg_abs_d_q25": neg_abs_q25,
        "all_wrong_abs_d_below_neg_q25": all(abs(row["d_value"]) < neg_abs_q25 for row in wrong) if wrong else True,
        "table": table,
        "fisher_p": float(p_value),
    }
    return wrong, info


def quantile_bucket(values: np.ndarray, n_bins: int) -> list[tuple[float, float]]:
    qs = [float(np.quantile(values, i / n_bins)) for i in range(1, n_bins)]
    bounds = []
    for idx in range(n_bins):
        lo = -math.inf if idx == 0 else qs[idx - 1]
        hi = math.inf if idx == n_bins - 1 else qs[idx]
        bounds.append((lo, hi))
    return bounds


def c4_snr_absd(rows: list[dict[str, Any]]) -> dict[str, Any]:
    inner = [row for row in rows if row["is_inner"]]
    snr_bounds = quantile_bucket(np.array([row["snr"] for row in inner]), 4)
    absd_bounds = quantile_bucket(np.array([abs(row["d_value"]) for row in inner]), 5)
    cells = []
    for i, (slo, shi) in enumerate(snr_bounds):
        for j, (dlo, dhi) in enumerate(absd_bounds):
            subset = [
                row
                for row in inner
                if slo <= row["snr"] <= shi and dlo <= abs(row["d_value"]) <= dhi
            ]
            cells.append(
                {
                    "snr_bucket": i + 1,
                    "abs_d_bucket": j + 1,
                    "n": len(subset),
                    "mae": float(np.mean([row["abs_residual"] for row in subset])) if subset else math.nan,
                }
            )
    highest = [cell for cell in cells if cell["snr_bucket"] == 4]
    high_low_prop = next(cell["n"] for cell in highest if cell["abs_d_bucket"] == 1) / max(sum(cell["n"] for cell in highest), 1)
    other = [cell for cell in cells if cell["snr_bucket"] != 4]
    other_low_prop = sum(cell["n"] for cell in other if cell["abs_d_bucket"] == 1) / max(sum(cell["n"] for cell in other), 1)
    rho, p_value = stats.spearmanr([row["snr"] for row in inner], [abs(row["d_value"]) for row in inner])
    return {
        "cells": cells,
        "highest_snr_low_absd_prop": float(high_low_prop),
        "other_snr_low_absd_prop": float(other_low_prop),
        "spearman_snr_absd": float(rho),
        "spearman_p": float(p_value),
    }


def standardize(x: np.ndarray) -> np.ndarray:
    return (x - np.mean(x)) / np.std(x, ddof=0)


def c5_regression(rows: list[dict[str, Any]]) -> dict[str, Any]:
    inner = [row for row in rows if row["is_inner"]]
    y = standardize(np.array([row["residual"] for row in inner], dtype=np.float64))
    names = ["gamma", "a_v_sq", "sigma_t", "sigma_mm", "rho", "abs_d"]
    raw_x = []
    for row in inner:
        raw_x.append([
            row["gamma"],
            row["a_v_sq"],
            row["sigma_t"],
            row["sigma_mm"],
            row["rho"],
            abs(row["d_value"]),
        ])
    x = np.column_stack([np.ones(len(inner)), *[standardize(np.array([r[i] for r in raw_x], dtype=np.float64)) for i in range(len(names))]])
    beta = np.linalg.lstsq(x, y, rcond=None)[0]
    pred = x @ beta
    resid = y - pred
    n, p = x.shape
    sigma2 = float((resid @ resid) / (n - p))
    cov = sigma2 * np.linalg.inv(x.T @ x)
    se = np.sqrt(np.diag(cov))
    t_vals = beta / se
    p_vals = 2.0 * stats.t.sf(np.abs(t_vals), df=n - p)
    ss_res = float(np.sum(resid**2))
    ss_tot = float(np.sum((y - np.mean(y)) ** 2))
    r2 = 1.0 - ss_res / ss_tot

    # partial corr(residual, sigma_mm | others)
    sigma_mm = standardize(np.array([row["sigma_mm"] for row in inner], dtype=np.float64))
    controls = np.column_stack([
        np.ones(len(inner)),
        *[
            standardize(np.array(vals, dtype=np.float64))
            for vals in [
                [row["gamma"] for row in inner],
                [row["a_v_sq"] for row in inner],
                [row["sigma_t"] for row in inner],
                [row["rho"] for row in inner],
                [abs(row["d_value"]) for row in inner],
            ]
        ],
    ])
    y_resid = y - controls @ np.linalg.lstsq(controls, y, rcond=None)[0]
    x_resid = sigma_mm - controls @ np.linalg.lstsq(controls, sigma_mm, rcond=None)[0]
    partial_r, partial_p = stats.pearsonr(x_resid, y_resid)
    return {
        "coefficients": {
            name: {
                "coef": float(beta[idx + 1]),
                "p": float(p_vals[idx + 1]),
            }
            for idx, name in enumerate(names)
        },
        "intercept": float(beta[0]),
        "r2": float(r2),
        "partial_sigma_mm": {"r": float(partial_r), "p": float(partial_p)},
    }


def make_plot(rows: list[dict[str, Any]], wrong: list[dict[str, Any]]) -> None:
    os.environ.setdefault("MPLCONFIGDIR", str(ROOT / "data/.mplconfig"))
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    FIGS.mkdir(exist_ok=True)
    inner = [row for row in rows if row["is_inner"]]
    wrong_ids = {row["config_id"] for row in wrong}
    plt.figure(figsize=(6, 4))
    plt.scatter([row["d_value"] for row in inner], [row["residual"] for row in inner], s=16, alpha=0.65, label="correct")
    wrong_rows = [row for row in inner if row["config_id"] in wrong_ids]
    if wrong_rows:
        plt.scatter([row["d_value"] for row in wrong_rows], [row["residual"] for row in wrong_rows], s=36, color="red", label="sign wrong")
    plt.axvline(-0.5, color="gray", linestyle="--", linewidth=1)
    plt.axvline(0.5, color="gray", linestyle="--", linewidth=1)
    plt.axhline(0.0, color="black", linewidth=1)
    plt.xlabel("D")
    plt.ylabel("beta_hat_size - beta_clip")
    plt.legend()
    plt.tight_layout()
    plt.savefig(FIGS / "sim_beta_resid_vs_D.pdf")
    plt.close()


def main() -> None:
    rows = merge_rows()
    inner = [row for row in rows if row["is_inner"]]
    boundary = [row for row in rows if not row["is_inner"]]
    write_csv(CACHE / "sim_beta_t1c.csv", rows)
    c1 = c1_scaling_stats(rows)
    c2 = {group: group_stats([row for row in rows if row["group"] == group]) for group in ["D<-0.5", "|D|<=0.5", "D>0.5", "boundary"]}
    wrong, c3 = c3_sign_errors(rows)
    c4 = c4_snr_absd(rows)
    c5 = c5_regression(rows)
    make_plot(rows, wrong)

    table_lines = [
        "| group | n | median reg_star | p90 reg_star | median reg_half | sign accuracy | median residual |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for group in ["D<-0.5", "|D|<=0.5", "D>0.5", "boundary"]:
        item = c2[group]
        table_lines.append(
            f"| {group} | {item['n']} | {item['median_reg_star']:.6f} | {item['p90_reg_star']:.6f} | "
            f"{item['median_reg_half']:.6f} | {item['sign_accuracy']:.4f} | {item['median_residual']:.6f} |"
        )
    (CACHE / "sim_beta_t1c_table.md").write_text("\n".join(table_lines) + "\n", encoding="utf-8")

    pred_c2 = (
        c2["|D|<=0.5"]["mae"] > c2["D<-0.5"]["mae"]
        and c2["|D|<=0.5"]["mae"] > c2["D>0.5"]["mae"]
        and c2["D<-0.5"]["mae"] < 0.06
        and c2["D<-0.5"]["sign_accuracy"] >= 0.95
    )
    pred_c4 = c4["highest_snr_low_absd_prop"] > c4["other_snr_low_absd_prop"]
    sigma_mm = c5["coefficients"]["sigma_mm"]
    pred_c5 = sigma_mm["coef"] > 0 and sigma_mm["p"] < 0.05
    significant = sorted(
        [(name, vals["coef"], vals["p"]) for name, vals in c5["coefficients"].items()],
        key=lambda item: item[2],
    )

    lines = ["T1c residual structure summary", ""]
    lines.append("C1 residual summaries")
    for key, vals in c1.items():
        lines.append(
            f"  {key}: mean={vals['mean']:.6f} median={vals['median']:.6f} "
            f"trimmed_mean={vals['trimmed_mean']:.6f} IQR={vals['iqr']:.6f}"
        )
    lines += ["", f"C2 prediction_hit={pred_c2}"]
    for group, vals in c2.items():
        lines.append(
            f"  {group}: n={vals['n']} median_residual={vals['median_residual']:.6f} "
            f"MAE={vals['mae']:.6f} median_reg_star={vals['median_reg_star']:.6f} "
            f"p90_reg_star={vals['p90_reg_star']:.6f} max_reg_star={vals['max_reg_star']:.6f} "
            f"sign_acc={vals['sign_accuracy']:.4f}"
        )
    lines += ["", "C3 sign errors"]
    for row in wrong:
        lines.append(
            f"  config={int(row['config_id'])} D={row['d_value']:.6f} beta_clip={row['beta_clip']:.6f} "
            f"beta_hat_size={row['beta_hat_size']:.6f} reg_star={row['reg_star']:.6f} "
            f"size_range={row['size_range']:.6f}"
        )
    lines.append(f"  all_wrong_d_negative={c3['all_wrong_d_negative']}")
    lines.append(f"  neg_abs_d_q25={c3['neg_abs_d_q25']:.6f}")
    lines.append(f"  all_wrong_abs_d_below_neg_q25={c3['all_wrong_abs_d_below_neg_q25']}")
    lines.append(f"  fisher_table={c3['table']} p={c3['fisher_p']:.6g}")
    lines += ["", f"C4 prediction_hit={pred_c4}"]
    lines.append(
        f"  highest_snr_low_absD_prop={c4['highest_snr_low_absd_prop']:.6f}, "
        f"other_snr_low_absD_prop={c4['other_snr_low_absd_prop']:.6f}"
    )
    lines.append(f"  Spearman(SNR,|D|)={c4['spearman_snr_absd']:.6f} p={c4['spearman_p']:.6g}")
    for cell in c4["cells"]:
        lines.append(
            f"  cell snr={cell['snr_bucket']} absD={cell['abs_d_bucket']} n={cell['n']} MAE={cell['mae']:.6f}"
        )
    lines += ["", f"C5 sigma_mm_prediction_hit={pred_c5}"]
    lines.append(f"  OLS R2={c5['r2']:.6f}")
    for name, vals in c5["coefficients"].items():
        lines.append(f"  {name}: coef={vals['coef']:.6f} p={vals['p']:.6g}")
    lines.append(
        f"  partial_corr(residual,sigma_mm|others) r={c5['partial_sigma_mm']['r']:.6f} "
        f"p={c5['partial_sigma_mm']['p']:.6g}"
    )
    lines.append(f"  most_significant={significant[0][0]} coef={significant[0][1]:.6f} p={significant[0][2]:.6g}")
    if c5["r2"] < 0.2:
        lines.append("  mechanism_note=偏差机制未由一阶参数解释")
    elif not pred_c5:
        lines.append(f"  mechanism_note=sigma_mm不显著; 实际最显著变量为 {significant[0][0]}")
    else:
        lines.append("  mechanism_note=sigma_mm正向显著, 支持预注册机制H")
    (CACHE / "sim_beta_t1c_summary.out").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
