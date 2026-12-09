from __future__ import annotations

import csv
import math
from pathlib import Path
from typing import Iterable

import numpy as np

from sim_beta import (
    BETAS,
    L,
    MAIN_TARGET,
    N_TEST,
    SEEDS,
    Config,
    conformal_quantile,
    generate_dataset,
    pearson,
    stable_softmax,
)


ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "cache"
FIGS = ROOT / "figs"
SCALING_NS = [10_000, 50_000, 250_000]
SCALING_BETAS = np.linspace(0.0, 1.0, 101)


def read_t1_rows() -> list[dict]:
    rows = []
    with (CACHE / "sim_beta_scatter.csv").open("r", encoding="utf-8") as f:
        for raw in csv.DictReader(f):
            row = {}
            for key, value in raw.items():
                if value in {"True", "False"}:
                    row[key] = value == "True"
                else:
                    row[key] = float(value)
            rows.append(row)
    return rows


def row_to_config(row: dict) -> Config:
    return Config(
        config_id=int(row["config_id"]),
        gamma=float(row["gamma"]),
        s_v=float(row["s_v"]),
        s_t=float(row["s_t"]),
        sigma_t=float(row["sigma_t"]),
        sigma_mm=float(row["sigma_mm"]),
        rho=float(row["rho"]),
    )


def mode_a_sizes(
    u_text: np.ndarray,
    u_mm: np.ndarray,
    labels: np.ndarray,
    betas: np.ndarray,
    target_cov: float,
    beta_chunk: int = 64,
) -> np.ndarray:
    sizes = np.zeros(len(betas), dtype=np.float64)
    n = labels.shape[0]
    for start in range(0, len(betas), beta_chunk):
        end = min(start + beta_chunk, len(betas))
        beta_view = betas[start:end][None, :, None]
        u_beta = u_text[:, None, :] + beta_view * (u_mm[:, None, :] - u_text[:, None, :])
        probs = stable_softmax(u_beta)
        gold_prob = probs[np.arange(n), :, labels]
        scores = 1.0 - gold_prob
        for local_idx, beta_idx in enumerate(range(start, end)):
            tau = conformal_quantile(scores[:, local_idx], target_cov)
            sizes[beta_idx] = float(np.mean(np.sum(probs[:, local_idx, :] >= 1.0 - tau, axis=1)))
    return sizes


def config_size_curve(cfg: Config, betas: np.ndarray, n_test: int = N_TEST) -> tuple[np.ndarray, np.ndarray]:
    seed_sizes = []
    for seed in SEEDS:
        rng = np.random.default_rng(seed + 1009 * cfg.config_id)
        test = generate_dataset(rng, cfg, n_test)
        sizes = mode_a_sizes(
            test["u_text"],  # type: ignore[arg-type]
            test["u_mm"],  # type: ignore[arg-type]
            test["labels"],  # type: ignore[arg-type]
            betas,
            MAIN_TARGET,
        )
        seed_sizes.append(sizes)
    arr = np.stack(seed_sizes)
    return np.mean(arr, axis=0), np.std(arr, axis=0, ddof=0)


def nearest_index(values: np.ndarray, target: float) -> int:
    return int(np.argmin(np.abs(values - target)))


def write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def signed_rank_pvalue(values: list[float]) -> tuple[float, float]:
    nonzero = [v for v in values if abs(v) > 1e-12]
    if not nonzero:
        return 1.0, 0.0
    abs_vals = [abs(v) for v in nonzero]
    order = sorted(range(len(abs_vals)), key=lambda idx: abs_vals[idx])
    ranks = [0.0] * len(abs_vals)
    i = 0
    while i < len(order):
        j = i + 1
        while j < len(order) and abs_vals[order[j]] == abs_vals[order[i]]:
            j += 1
        rank = (i + 1 + j) / 2.0
        for pos in range(i, j):
            ranks[order[pos]] = rank
        i = j
    w_plus = sum(rank for rank, value in zip(ranks, nonzero) if value > 0)
    n = len(nonzero)
    mean = n * (n + 1) / 4.0
    var = n * (n + 1) * (2 * n + 1) / 24.0
    z = (w_plus - mean) / math.sqrt(var)
    p_two_sided = math.erfc(abs(z) / math.sqrt(2.0))
    return p_two_sided, float(np.median(nonzero))


def quantile_stats(values: list[float]) -> dict[str, float]:
    arr = np.array(values, dtype=np.float64)
    return {
        "median": float(np.nanmedian(arr)),
        "p90": float(np.nanpercentile(arr, 90)),
        "max": float(np.nanmax(arr)),
    }


def select_scaling_configs(inner_rows: list[dict]) -> list[dict]:
    ordered = sorted(inner_rows, key=lambda row: abs(float(row["d_value"])))
    chunks = np.array_split(np.array(ordered, dtype=object), 5)
    selected = []
    for chunk in chunks:
        chunk_list = list(chunk)
        if not chunk_list:
            continue
        idxs = np.linspace(0, len(chunk_list) - 1, min(8, len(chunk_list))).round().astype(int)
        selected.extend([chunk_list[int(idx)] for idx in idxs])
    return selected[:40]


def run_regret(rows: list[dict]) -> list[dict]:
    out = []
    kept = [row for row in rows if row["qc_keep"]]
    for idx, row in enumerate(kept):
        cfg = row_to_config(row)
        beta_clip = float(row["beta_clip"])
        betas = np.array(sorted(set(float(x) for x in np.concatenate([BETAS, np.array([beta_clip])]))), dtype=np.float64)
        size_mean, _size_std = config_size_curve(cfg, betas)
        s_opt = float(np.min(size_mean))
        s_worst = float(np.max(size_mean))
        denom = s_worst - s_opt
        s_star = float(size_mean[nearest_index(betas, beta_clip)])
        s_half = float(size_mean[nearest_index(betas, 0.5)])
        s_text = float(size_mean[nearest_index(betas, 0.0)])
        s_mm = float(size_mean[nearest_index(betas, 1.0)])
        regrets = {
            "reg_star": s_star - s_opt,
            "reg_half": s_half - s_opt,
            "reg_text": s_text - s_opt,
            "reg_mm": s_mm - s_opt,
        }
        for key, value in regrets.items():
            if value < -1e-8:
                raise RuntimeError(f"negative regret for config {row['config_id']}: {key}={value}")
        rec = {
            "config_id": int(row["config_id"]),
            "is_inner": bool(row["is_inner"]),
            "beta_clip": beta_clip,
            "beta_hat_size_t1": float(row["beta_hat_size"]),
            "d_value": float(row["d_value"]),
            "size_range": float(row["size_range"]),
            "size_std_beta05": float(row["size_std_beta05"]),
            "snr": float(row["size_range"]) / max(float(row["size_std_beta05"]), 1e-12),
            "s_opt": s_opt,
            "s_star": s_star,
            "s_half": s_half,
            "s_text": s_text,
            "s_mm": s_mm,
            "s_worst": s_worst,
            **regrets,
        }
        for key, value in regrets.items():
            rec[f"{key}_norm"] = math.nan if denom < 1e-6 else value / denom
        out.append(rec)
        if (idx + 1) % 20 == 0:
            print(f"regret configs {idx + 1}/{len(kept)}", flush=True)
    return out


def run_scaling(inner_rows: list[dict]) -> list[dict]:
    selected = select_scaling_configs(inner_rows)
    out = []
    for idx, row in enumerate(selected):
        cfg = row_to_config(row)
        beta_clip = float(row["beta_clip"])
        for n_test in SCALING_NS:
            size_mean, _std = config_size_curve(cfg, SCALING_BETAS, n_test=n_test)
            beta_hat = float(SCALING_BETAS[int(np.argmin(size_mean))])
            out.append(
                {
                    "config_id": int(row["config_id"]),
                    "n_test": int(n_test),
                    "beta_clip": beta_clip,
                    "beta_hat_size": beta_hat,
                    "err": abs(beta_hat - beta_clip),
                    "d_value": float(row["d_value"]),
                }
            )
        print(f"scaling configs {idx + 1}/{len(selected)}", flush=True)
    return out


def bucket_by_quantiles(rows: list[dict], key: str, n_bins: int) -> list[tuple[str, list[dict]]]:
    vals = np.array([float(row[key]) for row in rows], dtype=np.float64)
    qs = [float(np.quantile(vals, i / n_bins)) for i in range(1, n_bins)]
    buckets = []
    for idx in range(n_bins):
        lo = -math.inf if idx == 0 else qs[idx - 1]
        hi = math.inf if idx == n_bins - 1 else qs[idx]
        subset = [row for row in rows if lo <= float(row[key]) <= hi]
        buckets.append((f"{idx + 1}:{lo:.4g},{hi:.4g}", subset))
    return buckets


def run_strata(inner_rows: list[dict]) -> list[dict]:
    out = []
    abs_d_rows = [{**row, "abs_d": abs(float(row["d_value"]))} for row in inner_rows]
    for bucket, subset in bucket_by_quantiles(abs_d_rows, "abs_d", 5):
        acc = np.mean([
            np.sign(float(row["beta_hat_size"]) - 0.5) == np.sign(float(row["d_value"]))
            for row in subset
        ])
        out.append({"analysis": "sign_vs_abs_d", "bucket": bucket, "n": len(subset), "value": float(acc)})
    snr_rows = [{**row, "snr": float(row["size_range"]) / max(float(row["size_std_beta05"]), 1e-12)} for row in inner_rows]
    for bucket, subset in bucket_by_quantiles(snr_rows, "snr", 4):
        mae = np.mean([abs(float(row["beta_hat_size"]) - float(row["beta_clip"])) for row in subset])
        out.append({"analysis": "mae_vs_snr", "bucket": bucket, "n": len(subset), "value": float(mae)})
    x = np.array([float(row["beta_clip"]) for row in inner_rows], dtype=np.float64)
    y = np.array([float(row["beta_hat_size"]) - float(row["beta_clip"]) for row in inner_rows], dtype=np.float64)
    slope, intercept = np.polyfit(x, y, deg=1)
    out.append({"analysis": "residual_regression", "bucket": "slope", "n": len(inner_rows), "value": float(slope)})
    out.append({"analysis": "residual_regression", "bucket": "intercept", "n": len(inner_rows), "value": float(intercept)})
    return out


def fit_scaling(scaling_rows: list[dict]) -> dict[str, float | str]:
    by_n = {}
    for n in SCALING_NS:
        errs = [float(row["err"]) for row in scaling_rows if int(row["n_test"]) == n]
        by_n[n] = float(np.mean(errs))
    x = np.log(np.array(SCALING_NS, dtype=np.float64))
    y = np.log(np.array([by_n[n] for n in SCALING_NS], dtype=np.float64))
    slope, intercept = np.polyfit(x, y, deg=1)
    pred = slope * x + intercept
    ss_res = float(np.sum((y - pred) ** 2))
    ss_tot = float(np.sum((y - np.mean(y)) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0
    drop = (by_n[10_000] - by_n[250_000]) / by_n[10_000] if by_n[10_000] > 0 else 0.0
    median_bias = float(np.median([
        float(row["beta_hat_size"]) - float(row["beta_clip"])
        for row in scaling_rows
        if int(row["n_test"]) == 250_000
    ]))
    if abs(slope + 0.5) <= 0.2 and by_n[250_000] < 0.05:
        verdict = "sampling_noise"
    elif drop < 0.30:
        verdict = "proxy_bias"
    else:
        verdict = "mixed_noise_and_bias"
    return {
        "mae_10000": by_n[10_000],
        "mae_50000": by_n[50_000],
        "mae_250000": by_n[250_000],
        "slope": float(slope),
        "r2": float(r2),
        "relative_drop_10k_to_250k": float(drop),
        "median_bias_250k": median_bias,
        "verdict": verdict,
    }


def make_plots(regret_rows: list[dict], scaling_rows: list[dict], strata_rows: list[dict]) -> None:
    import os

    mpl_dir = ROOT / "data/.mplconfig"
    mpl_dir.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("MPLCONFIGDIR", str(mpl_dir))
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    FIGS.mkdir(exist_ok=True)
    inner = [row for row in regret_rows if row["is_inner"]]
    data = [[row[key] for row in inner] for key in ["reg_star", "reg_half", "reg_text", "reg_mm"]]
    plt.figure(figsize=(6, 4))
    plt.boxplot(data, labels=["star", "half", "text", "mm"], showfliers=False)
    plt.ylabel("regret")
    plt.title("Mode-A regret, inner QC configs")
    plt.tight_layout()
    plt.savefig(FIGS / "sim_beta_regret_box.pdf")
    plt.close()

    scaling = fit_scaling(scaling_rows)
    plt.figure(figsize=(5, 4))
    xs = np.array(SCALING_NS, dtype=np.float64)
    ys = np.array([scaling[f"mae_{n}"] for n in SCALING_NS], dtype=np.float64)
    plt.loglog(xs, ys, marker="o")
    plt.xlabel("N_test")
    plt.ylabel("MAE")
    plt.title("Argmin scaling")
    plt.tight_layout()
    plt.savefig(FIGS / "sim_beta_scaling.pdf")
    plt.close()

    fig, axes = plt.subplots(1, 2, figsize=(9, 4))
    sign_rows = [row for row in strata_rows if row["analysis"] == "sign_vs_abs_d"]
    snr_rows = [row for row in strata_rows if row["analysis"] == "mae_vs_snr"]
    axes[0].plot(range(1, len(sign_rows) + 1), [row["value"] for row in sign_rows], marker="o")
    axes[0].set_xlabel("|D| quantile bucket")
    axes[0].set_ylabel("sign accuracy")
    axes[1].plot(range(1, len(snr_rows) + 1), [row["value"] for row in snr_rows], marker="o")
    axes[1].set_xlabel("size SNR bucket")
    axes[1].set_ylabel("MAE")
    fig.tight_layout()
    fig.savefig(FIGS / "sim_beta_strata.pdf")
    plt.close(fig)


def main() -> None:
    rows = read_t1_rows()
    kept = [row for row in rows if row["qc_keep"]]
    inner = [row for row in kept if row["is_inner"]]
    boundary = [row for row in kept if not row["is_inner"]]
    regret_rows = run_regret(rows)
    write_csv(CACHE / "sim_beta_regret.csv", regret_rows)
    scaling_rows = run_scaling(inner)
    write_csv(CACHE / "sim_beta_scaling.csv", scaling_rows)
    strata_rows = run_strata(inner)
    write_csv(CACHE / "sim_beta_strata.csv", strata_rows)
    make_plots(regret_rows, scaling_rows, strata_rows)

    def group_stats(group: list[dict], key: str) -> dict[str, float]:
        return quantile_stats([float(row[key]) for row in group])

    inner_reg = [row for row in regret_rows if row["is_inner"]]
    boundary_reg = [row for row in regret_rows if not row["is_inner"]]
    p_value, median_diff = signed_rank_pvalue([float(row["reg_star"]) - float(row["reg_half"]) for row in inner_reg])
    scaling = fit_scaling(scaling_rows)
    residual = {row["bucket"]: row["value"] for row in strata_rows if row["analysis"] == "residual_regression"}
    lines = [
        "Beta regret diagnostics",
        f"QC kept={len(kept)}, inner={len(inner)}, boundary={len(boundary)}",
        "",
        "B1 regret stats (median / p90 / max)",
    ]
    for group_name, group in [("inner", inner_reg), ("boundary", boundary_reg)]:
        lines.append(f"{group_name}:")
        for key in ["reg_star", "reg_half", "reg_text", "reg_mm", "reg_star_norm", "reg_half_norm"]:
            stats = group_stats(group, key)
            lines.append(f"  {key}: median={stats['median']:.6f} p90={stats['p90']:.6f} max={stats['max']:.6f}")
    lines += [
        f"Wilcoxon signed-rank inner reg_star-reg_half: p={p_value:.6g}, median_diff={median_diff:.6f}",
        "",
        "B2 scaling:",
        f"  MAE(10k)={scaling['mae_10000']:.6f}",
        f"  MAE(50k)={scaling['mae_50000']:.6f}",
        f"  MAE(250k)={scaling['mae_250000']:.6f}",
        f"  log-log slope={scaling['slope']:.4f}, R2={scaling['r2']:.4f}",
        f"  relative_drop_10k_to_250k={scaling['relative_drop_10k_to_250k']:.4f}",
        f"  median_bias_250k={scaling['median_bias_250k']:.6f}",
        f"  VERDICT={scaling['verdict']}",
        "",
        "B3 strata:",
    ]
    for row in strata_rows:
        lines.append(f"  {row['analysis']} {row['bucket']} n={row['n']} value={row['value']:.6f}")
    lines.append(f"Residual regression slope={residual['slope']:.6f}, intercept={residual['intercept']:.6f}")
    (CACHE / "sim_beta_regret_summary.out").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
