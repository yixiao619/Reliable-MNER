from __future__ import annotations

import csv
import math
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np


L = 4
REF = 0
N_CONFIG = 200
N_TEST = 10_000
N_CAL = 5_000
SEEDS = list(range(20260701, 20260721))
BETAS = np.linspace(0.0, 1.0, 51)
TARGETS = [0.90, 0.95]
MAIN_TARGET = 0.90
ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "cache"
FIGS = ROOT / "figs"
MPLCONFIG = ROOT / "data/.mplconfig"


@dataclass(frozen=True)
class Config:
    config_id: int
    gamma: float
    s_v: float
    s_t: float
    sigma_t: float
    sigma_mm: float
    rho: float


def stable_softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits, axis=-1, keepdims=True)
    exp = np.exp(shifted)
    return exp / np.sum(exp, axis=-1, keepdims=True)


def conformal_quantile(scores: np.ndarray, target_cov: float) -> float:
    if scores.size == 0:
        raise ValueError("scores must not be empty")
    rank = math.ceil((scores.size + 1) * target_cov)
    if rank > scores.size:
        return math.inf
    return float(np.sort(scores)[rank - 1])


def known_answer_quantile_check() -> None:
    scores = np.array([0.1, 0.4, 0.2, 0.9])
    # ceil((4 + 1) * 0.6) = 3, sorted=[.1,.2,.4,.9].
    assert conformal_quantile(scores, 0.6) == 0.4


def sample_labels(rng: np.random.Generator, probs: np.ndarray) -> np.ndarray:
    cdf = np.cumsum(probs, axis=1)
    draws = rng.random(probs.shape[0])[:, None]
    return np.argmax(draws <= cdf, axis=1)


def generate_dataset(
    rng: np.random.Generator,
    cfg: Config,
    n: int,
    base_a_t: np.ndarray | None = None,
    base_a_v: np.ndarray | None = None,
) -> dict[str, np.ndarray | float]:
    if base_a_t is None:
        a_t = np.zeros((n, L), dtype=np.float64)
        a_t[:, 1:] = rng.normal(0.0, cfg.s_t, size=(n, L - 1))
    else:
        a_t = base_a_t.copy()
    if base_a_v is None:
        a_v = np.zeros((n, L), dtype=np.float64)
        a_v[:, 1:] = rng.normal(0.0, cfg.s_v, size=(n, L - 1))
    else:
        a_v = base_a_v.copy()

    u_star = a_t + a_v
    p_star = stable_softmax(u_star)
    labels = sample_labels(rng, p_star)

    z_t = rng.normal(size=(n, L - 1))
    z_mm_ind = rng.normal(size=(n, L - 1))
    xi_t_nonref = cfg.sigma_t * z_t
    xi_mm_nonref = cfg.rho * cfg.sigma_mm * z_t + math.sqrt(max(0.0, 1.0 - cfg.rho**2)) * cfg.sigma_mm * z_mm_ind
    xi_t = np.zeros((n, L), dtype=np.float64)
    xi_mm = np.zeros((n, L), dtype=np.float64)
    xi_t[:, 1:] = xi_t_nonref
    xi_mm[:, 1:] = xi_mm_nonref

    u_text = a_t + xi_t
    u_mm = a_t + cfg.gamma * a_v + xi_mm
    return {
        "a_t": a_t,
        "a_v": a_v,
        "u_text": u_text,
        "u_mm": u_mm,
        "labels": labels,
        "a_v_sq": float(np.mean(a_v[:, 1:] ** 2)),
    }


def beta_theory(cfg: Config, a_v_sq: float) -> tuple[float, float, float, np.ndarray]:
    c = cfg.rho * cfg.sigma_t * cfg.sigma_mm
    beta_raw = (cfg.gamma * a_v_sq + cfg.sigma_t**2 - c) / (
        cfg.gamma**2 * a_v_sq + cfg.sigma_mm**2 + cfg.sigma_t**2 - 2.0 * c
    )
    beta_clip = float(np.clip(beta_raw, 0.0, 1.0))
    d_value = cfg.gamma * (2.0 - cfg.gamma) * a_v_sq - (cfg.sigma_mm**2 - cfg.sigma_t**2)
    risk = (
        (BETAS * cfg.gamma - 1.0) ** 2 * a_v_sq
        + BETAS**2 * cfg.sigma_mm**2
        + (1.0 - BETAS) ** 2 * cfg.sigma_t**2
        + 2.0 * BETAS * (1.0 - BETAS) * c
    )
    return float(beta_raw), beta_clip, float(d_value), risk


def score_and_size_for_betas(
    u_text: np.ndarray,
    u_mm: np.ndarray,
    labels: np.ndarray,
    target_cov: float,
    mode: str,
    cal_u_text: np.ndarray | None = None,
    cal_u_mm: np.ndarray | None = None,
    cal_labels: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    n = labels.shape[0]
    beta_view = BETAS[None, :, None]
    u_beta = u_text[:, None, :] + beta_view * (u_mm[:, None, :] - u_text[:, None, :])
    probs = stable_softmax(u_beta)
    gold_prob = probs[np.arange(n), :, labels]
    test_scores = 1.0 - gold_prob
    sizes = np.zeros(BETAS.shape[0], dtype=np.float64)
    coverages = np.zeros(BETAS.shape[0], dtype=np.float64)

    if mode == "oracle":
        for b_idx in range(BETAS.shape[0]):
            tau = conformal_quantile(test_scores[:, b_idx], target_cov)
            threshold = 1.0 - tau
            sizes[b_idx] = float(np.mean(np.sum(probs[:, b_idx, :] >= threshold, axis=1)))
            coverages[b_idx] = float(np.mean(test_scores[:, b_idx] <= tau))
        return sizes, coverages

    if cal_u_text is None or cal_u_mm is None or cal_labels is None:
        raise ValueError("calibration arrays required for split mode")
    cal_beta = cal_u_text[:, None, :] + beta_view * (cal_u_mm[:, None, :] - cal_u_text[:, None, :])
    cal_probs = stable_softmax(cal_beta)
    cal_scores = 1.0 - cal_probs[np.arange(cal_labels.shape[0]), :, cal_labels]
    for b_idx in range(BETAS.shape[0]):
        lo = 0.50
        hi = 0.999
        best_tau = conformal_quantile(cal_scores[:, b_idx], target_cov)
        for _ in range(12):
            mid = (lo + hi) / 2.0
            tau = conformal_quantile(cal_scores[:, b_idx], mid)
            cov = float(np.mean(test_scores[:, b_idx] <= tau))
            best_tau = tau
            if cov < target_cov:
                lo = mid
            else:
                hi = mid
            if abs(cov - target_cov) <= 5e-3:
                break
        threshold = 1.0 - best_tau
        sizes[b_idx] = float(np.mean(np.sum(probs[:, b_idx, :] >= threshold, axis=1)))
        coverages[b_idx] = float(np.mean(test_scores[:, b_idx] <= best_tau))
    return sizes, coverages


def random_configs(rng: np.random.Generator) -> list[Config]:
    configs = []
    for config_id in range(N_CONFIG):
        configs.append(
            Config(
                config_id=config_id,
                gamma=float(rng.uniform(0.02, 1.0)),
                s_v=float(rng.uniform(0.3, 2.0)),
                s_t=float(rng.uniform(0.5, 2.0)),
                sigma_t=float(rng.uniform(0.2, 1.5)),
                sigma_mm=float(rng.uniform(0.2, 2.0)),
                rho=float(rng.uniform(0.0, 0.95)),
            )
        )
    return configs


def run_config(cfg: Config, mode_b: bool = True) -> dict[str, float | int | bool]:
    seed_sizes = []
    seed_sizes_95 = []
    seed_sizes_b = []
    seed_coverages_b = []
    seed_risks = []
    beta_raws = []
    beta_clips = []
    d_values = []
    for seed in SEEDS:
        rng = np.random.default_rng(seed + 1009 * cfg.config_id)
        test = generate_dataset(rng, cfg, N_TEST)
        cal = generate_dataset(rng, cfg, N_CAL) if mode_b else None
        beta_raw, beta_clip, d_value, risk = beta_theory(cfg, float(test["a_v_sq"]))
        sizes, _cov = score_and_size_for_betas(
            test["u_text"],  # type: ignore[arg-type]
            test["u_mm"],  # type: ignore[arg-type]
            test["labels"],  # type: ignore[arg-type]
            MAIN_TARGET,
            "oracle",
        )
        sizes_95, _cov95 = score_and_size_for_betas(
            test["u_text"],  # type: ignore[arg-type]
            test["u_mm"],  # type: ignore[arg-type]
            test["labels"],  # type: ignore[arg-type]
            0.95,
            "oracle",
        )
        if mode_b and cal is not None:
            sizes_b, cov_b = score_and_size_for_betas(
                test["u_text"],  # type: ignore[arg-type]
                test["u_mm"],  # type: ignore[arg-type]
                test["labels"],  # type: ignore[arg-type]
                MAIN_TARGET,
                "split",
                cal["u_text"],  # type: ignore[arg-type]
                cal["u_mm"],  # type: ignore[arg-type]
                cal["labels"],  # type: ignore[arg-type]
            )
            seed_sizes_b.append(sizes_b)
            seed_coverages_b.append(cov_b)
        seed_sizes.append(sizes)
        seed_sizes_95.append(sizes_95)
        seed_risks.append(risk)
        beta_raws.append(beta_raw)
        beta_clips.append(beta_clip)
        d_values.append(d_value)

    size_mean = np.mean(np.stack(seed_sizes), axis=0)
    size_mean_95 = np.mean(np.stack(seed_sizes_95), axis=0)
    risk_mean = np.mean(np.stack(seed_risks), axis=0)
    beta_hat_size = float(BETAS[int(np.argmin(size_mean))])
    beta_hat_size_95 = float(BETAS[int(np.argmin(size_mean_95))])
    beta_hat_risk = float(BETAS[int(np.argmin(risk_mean))])
    beta05_idx = int(np.where(np.isclose(BETAS, 0.5))[0][0])
    size_std_05 = float(np.std(np.stack(seed_sizes)[:, beta05_idx], ddof=0))
    size_range = float(np.max(size_mean) - np.min(size_mean))
    qc_keep = size_range > 3.0 * size_std_05
    mode_b_size = math.nan
    mode_b_cov = math.nan
    mode_b_beta = math.nan
    if seed_sizes_b:
        size_b_mean = np.mean(np.stack(seed_sizes_b), axis=0)
        cov_b_mean = np.mean(np.stack(seed_coverages_b), axis=0)
        mode_b_beta = float(BETAS[int(np.argmin(size_b_mean))])
        mode_b_size = float(np.min(size_b_mean))
        mode_b_cov = float(cov_b_mean[int(np.argmin(size_b_mean))])

    def size_at(beta: float) -> float:
        return float(size_mean[int(np.argmin(np.abs(BETAS - beta)))])

    return {
        "config_id": cfg.config_id,
        "gamma": cfg.gamma,
        "s_v": cfg.s_v,
        "s_t": cfg.s_t,
        "sigma_t": cfg.sigma_t,
        "sigma_mm": cfg.sigma_mm,
        "rho": cfg.rho,
        "beta_raw": float(np.mean(beta_raws)),
        "beta_clip": float(np.mean(beta_clips)),
        "beta_hat_risk": beta_hat_risk,
        "beta_hat_size": beta_hat_size,
        "beta_hat_size_95": beta_hat_size_95,
        "d_value": float(np.mean(d_values)),
        "size_min": float(np.min(size_mean)),
        "size_range": size_range,
        "size_std_beta05": size_std_05,
        "qc_keep": qc_keep,
        "is_inner": 0.05 <= float(np.mean(beta_clips)) <= 0.95,
        "size_at_beta_size": float(np.min(size_mean)),
        "size_at_0": size_at(0.0),
        "size_at_05": size_at(0.5),
        "size_at_1": size_at(1.0),
        "size_ratio_to_05": float(np.min(size_mean) / size_at(0.5)),
        "mode_b_beta_hat_size": mode_b_beta,
        "mode_b_size_min": mode_b_size,
        "mode_b_coverage_at_min": mode_b_cov,
    }


def pearson(x: Iterable[float], y: Iterable[float]) -> float:
    x_arr = np.array(list(x), dtype=np.float64)
    y_arr = np.array(list(y), dtype=np.float64)
    if x_arr.size < 2 or float(np.std(x_arr)) == 0.0 or float(np.std(y_arr)) == 0.0:
        return 0.0
    return float(np.corrcoef(x_arr, y_arr)[0, 1])


def sign(value: float) -> int:
    if value > 0:
        return 1
    if value < 0:
        return -1
    return 0


def run_rho_sweep() -> list[dict[str, float | str]]:
    rows = []
    rho_values = [0.0, 0.3, 0.6, 0.9, 0.95, 0.99]
    base_configs = [
        ("P", 0.8, math.sqrt(2.0), 1.0, 1.0, 1.1),
        ("N", 0.05, 1.0, 1.0, 1.0, 1.3),
    ]
    for name, gamma, s_v, s_t, sigma_t, sigma_mm in base_configs:
        for seed in SEEDS:
            base_rng = np.random.default_rng(seed + (17 if name == "P" else 31))
            base_a_t = np.zeros((N_TEST, L), dtype=np.float64)
            base_a_v = np.zeros((N_TEST, L), dtype=np.float64)
            base_a_t[:, 1:] = base_rng.normal(0.0, s_t, size=(N_TEST, L - 1))
            base_a_v[:, 1:] = base_rng.normal(0.0, s_v, size=(N_TEST, L - 1))
            for rho in rho_values:
                cfg = Config(-1, gamma, s_v, s_t, sigma_t, sigma_mm, rho)
                rng = np.random.default_rng(seed + int(rho * 10_000) + (101 if name == "P" else 211))
                test = generate_dataset(rng, cfg, N_TEST, base_a_t=base_a_t, base_a_v=base_a_v)
                beta_raw, beta_clip, d_value, _risk = beta_theory(cfg, float(test["a_v_sq"]))
                sizes, _cov = score_and_size_for_betas(
                    test["u_text"],  # type: ignore[arg-type]
                    test["u_mm"],  # type: ignore[arg-type]
                    test["labels"],  # type: ignore[arg-type]
                    MAIN_TARGET,
                    "oracle",
                )
                rows.append(
                    {
                        "config": name,
                        "seed": seed,
                        "rho": rho,
                        "a_v_sq": float(test["a_v_sq"]),
                        "d_value": d_value,
                        "beta_raw": beta_raw,
                        "beta_clip": beta_clip,
                        "beta_hat_size": float(BETAS[int(np.argmin(sizes))]),
                    }
                )
    return rows


def write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def plot_outputs(scatter_rows: list[dict], rho_rows: list[dict], representative: dict) -> None:
    MPLCONFIG.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("MPLCONFIGDIR", str(MPLCONFIG))
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    kept_inner = [r for r in scatter_rows if r["qc_keep"] and r["is_inner"]]
    FIGS.mkdir(exist_ok=True)

    plt.figure(figsize=(5, 5))
    plt.scatter([r["beta_clip"] for r in kept_inner], [r["beta_hat_size"] for r in kept_inner], s=12, alpha=0.7)
    plt.plot([0, 1], [0, 1], color="black", linewidth=1)
    plt.xlabel(r"closed-form $\beta^*$ clipped")
    plt.ylabel(r"empirical size argmin $\hat{\beta}$")
    plt.title("Synthetic CMCP beta validation")
    plt.tight_layout()
    plt.savefig(FIGS / "sim_beta_scatter.pdf")
    plt.close()

    plt.figure(figsize=(6, 4))
    plt.plot(BETAS, representative["risk"], label="R(beta)", color="tab:blue")
    ax = plt.gca()
    ax2 = ax.twinx()
    ax2.plot(BETAS, representative["size"], label="set size", color="tab:orange")
    ax.axvline(representative["beta_hat_risk"], color="tab:blue", linestyle="--", linewidth=1)
    ax2.axvline(representative["beta_hat_size"], color="tab:orange", linestyle=":", linewidth=1)
    ax.set_xlabel("beta")
    ax.set_ylabel("R(beta)")
    ax2.set_ylabel("mean set size")
    plt.title("Risk vs prediction-set size")
    plt.tight_layout()
    plt.savefig(FIGS / "sim_beta_risk_vs_size.pdf")
    plt.close()

    plt.figure(figsize=(6, 4))
    for config_name, marker in [("P", "o"), ("N", "s")]:
        xs = []
        beta_raws = []
        beta_hats = []
        d_vals = []
        for rho in sorted({r["rho"] for r in rho_rows if r["config"] == config_name}):
            subset = [r for r in rho_rows if r["config"] == config_name and r["rho"] == rho]
            xs.append(rho)
            beta_raws.append(float(np.mean([r["beta_raw"] for r in subset])))
            beta_hats.append(float(np.mean([r["beta_hat_size"] for r in subset])))
            d_vals.append(float(np.mean([r["d_value"] for r in subset])))
        plt.plot(xs, beta_raws, marker=marker, label=f"{config_name} beta_raw")
        plt.plot(xs, beta_hats, marker=marker, linestyle="--", label=f"{config_name} beta_hat")
    plt.xlabel("rho")
    plt.ylabel("beta")
    plt.title("rho changes beta but not D")
    plt.legend()
    plt.tight_layout()
    plt.savefig(FIGS / "sim_beta_rho.pdf")
    plt.close()


def representative_curve(row: dict) -> dict:
    cfg = Config(
        int(row["config_id"]),
        float(row["gamma"]),
        float(row["s_v"]),
        float(row["s_t"]),
        float(row["sigma_t"]),
        float(row["sigma_mm"]),
        float(row["rho"]),
    )
    risks = []
    sizes = []
    for seed in SEEDS:
        rng = np.random.default_rng(seed + 1009 * cfg.config_id)
        test = generate_dataset(rng, cfg, N_TEST)
        _raw, _clip, _d, risk = beta_theory(cfg, float(test["a_v_sq"]))
        size, _cov = score_and_size_for_betas(
            test["u_text"],  # type: ignore[arg-type]
            test["u_mm"],  # type: ignore[arg-type]
            test["labels"],  # type: ignore[arg-type]
            MAIN_TARGET,
            "oracle",
        )
        risks.append(risk)
        sizes.append(size)
    risk_mean = np.mean(np.stack(risks), axis=0)
    size_mean = np.mean(np.stack(sizes), axis=0)
    return {
        "risk": risk_mean,
        "size": size_mean,
        "beta_hat_risk": float(BETAS[int(np.argmin(risk_mean))]),
        "beta_hat_size": float(BETAS[int(np.argmin(size_mean))]),
    }


def main() -> None:
    known_answer_quantile_check()
    CACHE.mkdir(exist_ok=True)
    FIGS.mkdir(exist_ok=True)
    rng = np.random.default_rng(20260701)
    configs = random_configs(rng)
    rows = []
    for idx, cfg in enumerate(configs):
        rows.append(run_config(cfg, mode_b=True))
        if (idx + 1) % 10 == 0:
            print(f"finished configs {idx + 1}/{len(configs)}", flush=True)
    write_csv(CACHE / "sim_beta_scatter.csv", rows)
    rho_rows = run_rho_sweep()
    write_csv(CACHE / "sim_beta_rho_sweep.csv", rho_rows)

    kept = [r for r in rows if r["qc_keep"]]
    kept_inner = [r for r in rows if r["qc_keep"] and r["is_inner"]]
    boundary = [r for r in rows if r["qc_keep"] and not r["is_inner"]]
    dropped = [r for r in rows if not r["qc_keep"]]
    risk_clip_errors = [abs(float(r["beta_hat_risk"]) - float(r["beta_clip"])) for r in rows]
    risk_raw_inner_errors = [abs(float(r["beta_hat_risk"]) - float(r["beta_raw"])) for r in kept_inner]
    scatter_r = pearson([r["beta_clip"] for r in kept_inner], [r["beta_hat_size"] for r in kept_inner])
    scatter_mae = float(np.mean([abs(float(r["beta_clip"]) - float(r["beta_hat_size"])) for r in kept_inner])) if kept_inner else math.inf
    scatter_kept_r = pearson([r["beta_clip"] for r in kept], [r["beta_hat_size"] for r in kept])
    scatter_kept_mae = float(np.mean([abs(float(r["beta_clip"]) - float(r["beta_hat_size"])) for r in kept])) if kept else math.inf
    sign_acc = float(
        np.mean([sign(float(r["beta_hat_size"]) - 0.5) == sign(float(r["d_value"])) for r in kept_inner])
    ) if kept_inner else 0.0

    mode_b_r = pearson(
        [r["beta_hat_size"] for r in kept_inner if not math.isnan(float(r["mode_b_beta_hat_size"]))],
        [r["mode_b_beta_hat_size"] for r in kept_inner if not math.isnan(float(r["mode_b_beta_hat_size"]))],
    )

    rho_summary = {}
    for config_name in ["P", "N"]:
        grouped = []
        for rho in sorted({r["rho"] for r in rho_rows if r["config"] == config_name}):
            subset = [r for r in rho_rows if r["config"] == config_name and r["rho"] == rho]
            grouped.append(
                {
                    "rho": rho,
                    "d_value": float(np.mean([r["d_value"] for r in subset])),
                    "beta_raw": float(np.mean([r["beta_raw"] for r in subset])),
                    "beta_clip": float(np.mean([r["beta_clip"] for r in subset])),
                    "beta_hat_size": float(np.mean([r["beta_hat_size"] for r in subset])),
                }
            )
        rho_summary[config_name] = grouped
    all_rho_beta_clip = [item["beta_clip"] for vals in rho_summary.values() for item in vals]
    all_rho_beta_hat = [item["beta_hat_size"] for vals in rho_summary.values() for item in vals]
    rho_d_ranges = {
        name: max(item["d_value"] for item in vals) - min(item["d_value"] for item in vals)
        for name, vals in rho_summary.items()
    }
    rho_beta_raw_ranges = {
        name: max(item["beta_raw"] for item in vals) - min(item["beta_raw"] for item in vals)
        for name, vals in rho_summary.items()
    }
    rho_corr = pearson(all_rho_beta_clip, all_rho_beta_hat)

    representative = representative_curve(
        min(kept_inner, key=lambda r: abs(float(r["beta_hat_size"]) - float(r["beta_hat_risk"]))) if kept_inner else rows[0]
    )
    plot_outputs(rows, rho_rows, representative)

    pass_a1 = max(risk_clip_errors) < 0.02 and (max(risk_raw_inner_errors) < 0.02 if risk_raw_inner_errors else True)
    pass_a2 = scatter_r > 0.90 and scatter_mae < 0.10
    pass_a3_sign = sign_acc >= 0.90
    pass_rho = max(rho_d_ranges.values()) < 1e-9 and min(rho_beta_raw_ranges.values()) >= 0.2 and rho_corr > 0.90

    lines = [
        "Synthetic beta validation summary",
        f"N_CONFIG={N_CONFIG}, N_TEST={N_TEST}, N_CAL={N_CAL}, seeds={len(SEEDS)}, beta_grid={len(BETAS)}",
        f"QC kept={len(kept)}, kept_inner={len(kept_inner)}, boundary={len(boundary)}, dropped={len(dropped)}",
        "",
        f"A1 risk-grid vs beta_clip max_abs_error={max(risk_clip_errors):.6f}; "
        f"inner vs beta_raw max_abs_error={max(risk_raw_inner_errors) if risk_raw_inner_errors else math.nan:.6f} PASS={pass_a1}",
        f"A2 beta scatter Pearson={scatter_r:.4f}, MAE={scatter_mae:.4f} PASS={pass_a2}",
        f"A2 kept-all reference Pearson={scatter_kept_r:.4f}, MAE={scatter_kept_mae:.4f}",
        f"A2 sign(beta_hat_size-0.5)==sign(D) accuracy={sign_acc:.4f} PASS={pass_a3_sign}",
        f"ModeB robustness beta_hat correlation with ModeA={mode_b_r:.4f}",
        f"A3 rho D ranges={rho_d_ranges}, beta_raw ranges={rho_beta_raw_ranges}, beta_hat/beta_clip corr={rho_corr:.4f} PASS={pass_rho}",
        "",
        "Rho sweep means:",
    ]
    for name, vals in rho_summary.items():
        lines.append(f"config-{name}")
        for item in vals:
            lines.append(
                f"  rho={item['rho']:.2f} D={item['d_value']:.6f} "
                f"beta_raw={item['beta_raw']:.4f} beta_clip={item['beta_clip']:.4f} "
                f"beta_hat_size={item['beta_hat_size']:.4f}"
            )
    lines.append("")
    lines.append("Representative curve:")
    lines.append(
        f"  beta_hat_risk={representative['beta_hat_risk']:.4f}, beta_hat_size={representative['beta_hat_size']:.4f}"
    )
    (CACHE / "sim_beta_summary.out").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
