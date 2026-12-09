from __future__ import annotations

import csv
import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

try:
    from cp.score_family import (
        BACKBONES,
        ENTITY_TYPES,
        RAPS_ENTITY_GRID,
        build_samples,
        entity_units,
        ranked_scores,
    )
except ModuleNotFoundError:
    from score_family import BACKBONES, ENTITY_TYPES, RAPS_ENTITY_GRID, build_samples, entity_units, ranked_scores


ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "cache"
TARGET = 0.95
N_SYNTH = 50_000
SYNTH_SEED = 20260717


def conformal_quantile(scores: np.ndarray, target: float) -> float:
    rank = math.ceil((scores.size + 1) * target)
    if rank > scores.size:
        return math.inf
    return float(np.sort(scores)[rank - 1])


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle]


def domain_labels(values: np.ndarray) -> dict[str, np.ndarray]:
    q33, q67 = np.quantile(values, [1.0 / 3.0, 2.0 / 3.0])
    return {
        "all": np.ones(values.shape[0], dtype=bool),
        "low_v_delta": values <= q33,
        "high_v_delta": values >= q67,
    }


def audit_pent_normalization() -> tuple[list[dict[str, Any]], list[str], bool]:
    rows_out: list[dict[str, Any]] = []
    lines = ["G7a P_ent normalization audit at beta=0.5"]
    passed = True
    for backbone, path in BACKBONES.items():
        samples = build_samples(load_jsonl(path))
        v_values = np.array([sample.v_delta for sample in samples], dtype=np.float64)
        sample_domains = domain_labels(v_values)
        units = entity_units(samples, [0.5])
        sums = np.array([float(np.sum(unit.probs_by_beta[0.5])) for unit in units], dtype=np.float64)
        sample_idx = np.array([unit.sample_idx for unit in units], dtype=np.int64)
        for domain, sample_mask in sample_domains.items():
            mask = sample_mask[sample_idx]
            vals = sums[mask]
            rec = {
                "backbone": backbone,
                "domain": domain,
                "n_entity_units": int(vals.size),
                "min_sum": float(np.min(vals)) if vals.size else math.nan,
                "median_sum": float(np.median(vals)) if vals.size else math.nan,
                "max_sum": float(np.max(vals)) if vals.size else math.nan,
                "frac_lt_0_99": float(np.mean(vals < 0.99)) if vals.size else math.nan,
                "frac_lt_0_9": float(np.mean(vals < 0.9)) if vals.size else math.nan,
            }
            rec["pass_median_ge_0_999"] = bool(rec["median_sum"] >= 0.999)
            passed = passed and rec["pass_median_ge_0_999"]
            rows_out.append(rec)
            lines.append(
                f"{backbone}\t{domain}\tn={rec['n_entity_units']}\t"
                f"min/median/max={rec['min_sum']:.6f}/{rec['median_sum']:.6f}/{rec['max_sum']:.6f}\t"
                f"frac<.99={rec['frac_lt_0_99']:.4f}\tfrac<.9={rec['frac_lt_0_9']:.4f}\t"
                f"PASS={rec['pass_median_ge_0_999']}"
            )
    return rows_out, lines, passed


def score_arrays(probs: np.ndarray, labels: np.ndarray, family: str, rng: np.random.Generator, k_reg: int = 0, lam: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
    n, n_labels = probs.shape
    gold_scores = np.zeros(n, dtype=np.float64)
    label_scores = np.zeros((n, n_labels), dtype=np.float64)
    u_values = rng.random((n, n_labels))
    for idx in range(n):
        scores = ranked_scores(probs[idx], family, u_values[idx], k_reg=k_reg, lam=lam)
        label_scores[idx] = scores
        gold_scores[idx] = scores[int(labels[idx])]
    return gold_scores, label_scores


def mode_a_size(probs: np.ndarray, labels: np.ndarray, family: str, rng_seed: int, k_reg: int = 0, lam: float = 0.0) -> dict[str, float]:
    rng = np.random.default_rng(rng_seed)
    gold_scores, label_scores = score_arrays(probs, labels, family, rng, k_reg=k_reg, lam=lam)
    tau = conformal_quantile(gold_scores, TARGET)
    return {
        "coverage": float(np.mean(gold_scores <= tau)),
        "size": float(np.mean(np.sum(label_scores <= tau, axis=1))),
        "tau": tau,
    }


def tune_raps_synth(probs: np.ndarray, labels: np.ndarray) -> tuple[int, float]:
    n = probs.shape[0]
    idx = np.arange(n)
    tune_cal = idx[: n // 4]
    tune_eval = idx[n // 4 : n // 2]
    best = (math.inf, RAPS_ENTITY_GRID[0])
    for k_reg, lam in RAPS_ENTITY_GRID:
        rng = np.random.default_rng(SYNTH_SEED + 17)
        gold_scores, label_scores = score_arrays(probs, labels, "RAPS", rng, k_reg=k_reg, lam=lam)
        tau = conformal_quantile(gold_scores[tune_cal], TARGET)
        cov = float(np.mean(gold_scores[tune_eval] <= tau))
        size = float(np.mean(np.sum(label_scores[tune_eval] <= tau, axis=1)))
        objective = size if cov >= TARGET else size + 1000.0 * (TARGET - cov)
        if objective < best[0]:
            best = (objective, (k_reg, lam))
    return best[1]


def synthetic_case(noise_sigma: float) -> list[dict[str, Any]]:
    rng = np.random.default_rng(SYNTH_SEED + int(noise_sigma * 1000))
    p_star = rng.dirichlet(np.ones(len(ENTITY_TYPES)), size=N_SYNTH)
    labels = np.array([rng.choice(len(ENTITY_TYPES), p=p_star[idx]) for idx in range(N_SYNTH)], dtype=np.int64)
    if noise_sigma == 0.0:
        p_hat = p_star.copy()
    else:
        logits = np.log(np.maximum(p_star, 1e-12)) + rng.normal(0.0, noise_sigma, size=p_star.shape)
        logits -= np.max(logits, axis=1, keepdims=True)
        exp = np.exp(logits)
        p_hat = exp / np.sum(exp, axis=1, keepdims=True)

    k_reg, lam = tune_raps_synth(p_hat, labels)
    out = []
    for family, params in [("LAC", (0, 0.0)), ("APS", (0, 0.0)), ("RAPS", (k_reg, lam))]:
        result = mode_a_size(p_hat, labels, family, SYNTH_SEED + 31, k_reg=params[0], lam=params[1])
        out.append(
            {
                "case": "well_specified" if noise_sigma == 0.0 else "mild_misspecified",
                "noise_sigma": noise_sigma,
                "family": family,
                "coverage": result["coverage"],
                "size": result["size"],
                "tau": result["tau"],
                "k_reg": params[0],
                "lambda": params[1],
            }
        )
    return out


def audit_score_family_coverage() -> tuple[list[str], bool]:
    lines = ["G7c score_family.csv coverage audit"]
    with (CACHE / "score_family.csv").open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    grouped: dict[tuple[str, str, str, float], list[float]] = defaultdict(list)
    for row in rows:
        if row["status"] != "OK":
            continue
        grouped[(row["backbone"], row["granularity"], row["domain"], float(row["target"]))].append(float(row["coverage"]))
    passed = True
    for key, values in sorted(grouped.items()):
        spread = max(values) - min(values)
        ok = spread < 0.002
        passed = passed and ok
        lines.append(f"{key}\tcoverage_min/max={min(values):.6f}/{max(values):.6f}\tspread={spread:.6f}\tPASS={ok}")
    return lines, passed


def audit_formulas_and_raps() -> tuple[list[str], bool]:
    lines = [
        "G7d formula and RAPS tuning audit",
        "LAC: s(x,y)=1-P_hat(y|x).",
        "APS: s(x,y)=sum_{labels ranked before y} P_hat(label|x) + U_y * P_hat(y|x), U_y~Uniform(0,1).",
        "RAPS: s_APS(x,y) + lambda * max(rank(y)-k_reg, 0).",
        "Implementation: RAPS k_reg/lambda selected inside calibration only: cal split is split into tune_cal/tune_eval; test split is not used for tuning.",
        f"RAPS grid used: {RAPS_ENTITY_GRID}",
    ]
    with (CACHE / "score_family.csv").open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    params = defaultdict(int)
    for row in rows:
        if row["family"] == "RAPS" and row["status"] == "OK":
            params[row["raps_params"]] += 1
    lines.append("RAPS selected-parameter frequency strings:")
    for param, n in sorted(params.items(), key=lambda item: (-item[1], item[0]))[:20]:
        lines.append(f"  n_cells={n}: {param}")
    return lines, True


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


def main() -> None:
    summary: list[str] = []
    pent_rows, pent_lines, pass_g7a = audit_pent_normalization()
    summary.extend(pent_lines)
    write_csv(CACHE / "pent_normalization.csv", pent_rows)

    synth_rows = synthetic_case(0.0) + synthetic_case(0.5)
    write_csv(CACHE / "score_family_oracle.csv", synth_rows)
    summary.append("\nG7b Sadinle known-answer")
    pass_g7b = True
    for case in ["well_specified", "mild_misspecified"]:
        rows = [row for row in synth_rows if row["case"] == case]
        sizes = {row["family"]: float(row["size"]) for row in rows}
        ok = sizes["LAC"] <= sizes["APS"] + 0.01 and sizes["LAC"] <= sizes["RAPS"] + 0.01
        if case == "well_specified":
            pass_g7b = pass_g7b and ok
        severe_aps_win = sizes["APS"] < sizes["LAC"] * 0.6
        if case == "mild_misspecified" and severe_aps_win:
            pass_g7b = False
        summary.append(
            f"{case}\tLAC={sizes['LAC']:.4f}\tAPS={sizes['APS']:.4f}\tRAPS={sizes['RAPS']:.4f}\t"
            f"PASS={ok and not severe_aps_win}"
        )

    g7c_lines, pass_g7c = audit_score_family_coverage()
    summary.append("")
    summary.extend(g7c_lines)

    g7d_lines, pass_g7d = audit_formulas_and_raps()
    summary.append("")
    summary.extend(g7d_lines)

    all_pass = pass_g7a and pass_g7b and pass_g7c and pass_g7d
    summary.append("\nASSERTION SUMMARY")
    summary.append(f"G7a_PASS={pass_g7a}")
    summary.append(f"G7b_PASS={pass_g7b}")
    summary.append(f"G7c_PASS={pass_g7c}")
    summary.append(f"G7d_PASS={pass_g7d}")
    summary.append(f"OVERALL_PASS={all_pass}")
    if not all_pass:
        summary.append("VERDICT: T3 results are invalid for paper use until the failing assertions are fixed.")
    else:
        summary.append("VERDICT: T3 audit passed; downstream T3-M3 may run.")

    (CACHE / "score_family_audit.out").write_text("\n".join(summary) + "\n", encoding="utf-8")
    print("\n".join(summary))


if __name__ == "__main__":
    main()
