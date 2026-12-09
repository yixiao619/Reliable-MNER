from __future__ import annotations

import csv
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np


L = 4
N = 300_000
KAPPAS = [0.0, 0.5, 0.9, -0.7]
ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "cache"


@dataclass(frozen=True)
class Params:
    gamma: float = 0.65
    s_t: float = 1.30
    s_v: float = 1.10
    sigma_t: float = 0.75
    sigma_mm: float = 0.95
    rho_noise: float = 0.35


def sample_correlated_signals(rng: np.random.Generator, params: Params, kappa: float) -> tuple[np.ndarray, np.ndarray]:
    cov = np.array(
        [
            [params.s_t**2, kappa * params.s_t * params.s_v],
            [kappa * params.s_t * params.s_v, params.s_v**2],
        ],
        dtype=np.float64,
    )
    chol = np.linalg.cholesky(cov)
    z = rng.normal(size=(N, L - 1, 2))
    paired = z @ chol.T
    a_t = np.zeros((N, L), dtype=np.float64)
    a_v = np.zeros((N, L), dtype=np.float64)
    a_t[:, 1:] = paired[:, :, 0]
    a_v[:, 1:] = paired[:, :, 1]
    return a_t, a_v


def sample_correlated_noise(rng: np.random.Generator, params: Params) -> tuple[np.ndarray, np.ndarray]:
    z_t = rng.normal(size=(N, L - 1))
    z_ind = rng.normal(size=(N, L - 1))
    xi_t_nonref = params.sigma_t * z_t
    xi_mm_nonref = (
        params.rho_noise * params.sigma_mm * z_t
        + math.sqrt(max(0.0, 1.0 - params.rho_noise**2)) * params.sigma_mm * z_ind
    )
    xi_t = np.zeros((N, L), dtype=np.float64)
    xi_mm = np.zeros((N, L), dtype=np.float64)
    xi_t[:, 1:] = xi_t_nonref
    xi_mm[:, 1:] = xi_mm_nonref
    return xi_t, xi_mm


def beta_raw_closed_form(params: Params, a_v_sq: float) -> float:
    c = params.rho_noise * params.sigma_t * params.sigma_mm
    numerator = params.gamma * a_v_sq + params.sigma_t**2 - c
    denominator = params.gamma**2 * a_v_sq + params.sigma_mm**2 + params.sigma_t**2 - 2.0 * c
    return float(numerator / denominator)


def empirical_argmin_beta(u_text: np.ndarray, u_mm: np.ndarray, u_star: np.ndarray) -> tuple[float, float, float]:
    d = (u_mm - u_text)[:, 1:]
    b = (u_text - u_star)[:, 1:]
    denom = float(np.mean(d * d))
    beta_hat = -float(np.mean(d * b)) / denom
    err_hat = float(np.mean((beta_hat * d + b) ** 2))
    return beta_hat, denom, err_hat


def run_one(kappa: float, params: Params, seed: int) -> dict[str, float]:
    rng = np.random.default_rng(seed)
    a_t, a_v = sample_correlated_signals(rng, params, kappa)
    xi_t, xi_mm = sample_correlated_noise(rng, params)

    u_star = a_t + a_v
    u_text = a_t + xi_t
    u_mm = a_t + params.gamma * a_v + xi_mm

    a_v_sq = float(np.mean(a_v[:, 1:] ** 2))
    beta_raw = beta_raw_closed_form(params, a_v_sq)
    beta_emp, denom, risk_emp = empirical_argmin_beta(u_text, u_mm, u_star)
    d = (u_mm - u_text)[:, 1:]
    b = (u_text - u_star)[:, 1:]
    risk_raw = float(np.mean((beta_raw * d + b) ** 2))
    diff = abs(beta_emp - beta_raw)
    return {
        "kappa": kappa,
        "beta_raw": beta_raw,
        "beta_empirical_argmin": beta_emp,
        "abs_diff": diff,
        "a_v_sq": a_v_sq,
        "denom": denom,
        "risk_at_beta_raw": risk_raw,
        "risk_at_beta_empirical": risk_emp,
    }


def main() -> None:
    CACHE.mkdir(parents=True, exist_ok=True)
    params = Params()
    rows = [run_one(kappa, params, 20260717 + idx * 7919) for idx, kappa in enumerate(KAPPAS)]

    csv_path = CACHE / "sim_kappa.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    max_diff = max(float(row["abs_diff"]) for row in rows)
    pass_all = max_diff < 2e-3
    hard_fail = max_diff > 1e-2

    lines = [
        "TICKET sim_kappa",
        f"params: gamma={params.gamma}, s_t={params.s_t}, s_v={params.s_v}, sigma_t={params.sigma_t}, "
        f"sigma_mm={params.sigma_mm}, rho_noise={params.rho_noise}, N={N}",
        "kappa,beta_raw,beta_empirical_argmin,abs_diff,risk_raw,risk_empirical",
    ]
    for row in rows:
        lines.append(
            f"{row['kappa']:.1f},{row['beta_raw']:.6f},{row['beta_empirical_argmin']:.6f},"
            f"{row['abs_diff']:.6g},{row['risk_at_beta_raw']:.6f},{row['risk_at_beta_empirical']:.6f}"
        )
    lines.extend(
        [
            f"max_abs_diff={max_diff:.6g}",
            f"pre_registered_threshold_pass(<2e-3)={pass_all}",
            f"hard_stop_threshold_triggered(>1e-2)={hard_fail}",
            "verdict: PASS - a_t cancels from eta_beta - eta_star across all kappa values."
            if pass_all
            else "verdict: FAIL - at least one kappa exceeds the preregistered tolerance.",
        ]
    )
    summary = "\n".join(lines) + "\n"
    (CACHE / "sim_kappa_summary.out").write_text(summary, encoding="utf-8")
    print(summary)


if __name__ == "__main__":
    main()
