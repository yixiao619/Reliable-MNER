from __future__ import annotations

import csv
import json
import math
import os
import argparse
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Literal

import numpy as np

try:
    from cp.entity_cp import entity_prediction_set
    from cp.entities import extract_entities
    from cp.sim_beta import Config, beta_theory, generate_dataset, stable_softmax
except ModuleNotFoundError:
    from entity_cp import entity_prediction_set
    from entities import extract_entities
    from sim_beta import Config, beta_theory, generate_dataset, stable_softmax


ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "cache"
FIGS = ROOT / "figs"
MPLCONFIG = ROOT / "data/.mplconfig"

BETAS = np.linspace(0.0, 1.0, 101)
TARGETS = [0.90, 0.95]
DOMAINS = ["all", "high_v_delta", "low_v_delta"]
GRANULARITIES = ["sequence", "entity"]
BACKBONES = {
    "hvpnet": CACHE / "hvpnet_t15_test.jsonl",
    "umt": CACHE / "umt_t15_test.jsonl",
}
ENTITY_TYPES = ["PER", "LOC", "ORG", "MISC"]
BOOTSTRAPS = 1000
BOOT_SEED = 20260716
RANDOM_GAUGE_REPS = 64


@dataclass
class SampleFusion:
    sample_id: str
    v_delta: float
    u_mm: np.ndarray
    u_text: np.ndarray
    sequences: list[tuple[str, ...]]
    gold_index: int | None
    gold_entities: list[tuple[int, int, str]]
    candidate_entities: list[set[tuple[int, int, str]]]


@dataclass
class UnitMatrices:
    scores: np.ndarray
    sizes: np.ndarray
    sample_indices: np.ndarray


def conformal_quantile(scores: np.ndarray, target: float) -> float:
    if scores.size == 0:
        raise ValueError("empty scores")
    rank = math.ceil((scores.size + 1) * target)
    if rank > scores.size:
        return math.inf
    return float(np.sort(scores)[rank - 1])


def softmax_1d(values: np.ndarray) -> np.ndarray:
    shifted = values - np.max(values)
    exp = np.exp(shifted)
    return exp / np.sum(exp)


def load_rows(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle]


def topk_map(topk: list[dict[str, Any]]) -> dict[tuple[str, ...], float]:
    return {tuple(item["seq"]): float(item["logp"]) for item in topk}


def build_samples(rows: list[dict[str, Any]]) -> list[SampleFusion]:
    samples: list[SampleFusion] = []
    for row in rows:
        mm = topk_map(row["topk_mm"])
        text = topk_map(row["topk_text"])
        common = [tuple(item["seq"]) for item in row["topk_mm"] if tuple(item["seq"]) in text]
        if not common:
            continue
        u_mm = np.array([mm[seq] for seq in common], dtype=np.float64)
        u_text = np.array([text[seq] for seq in common], dtype=np.float64)
        gold = tuple(row["gold"])
        gold_index = common.index(gold) if gold in common else None
        candidate_entities = [set(extract_entities(list(seq))) for seq in common]
        samples.append(
            SampleFusion(
                sample_id=str(row["id"]),
                v_delta=float(row["v_delta"]),
                u_mm=u_mm,
                u_text=u_text,
                sequences=common,
                gold_index=gold_index,
                gold_entities=[tuple(item) for item in row["gold_entities"]],
                candidate_entities=candidate_entities,
            )
        )
    return samples


def domain_indices(samples: list[SampleFusion]) -> dict[str, np.ndarray]:
    values = np.array([sample.v_delta for sample in samples], dtype=np.float64)
    lo = float(np.quantile(values, 1.0 / 3.0))
    hi = float(np.quantile(values, 2.0 / 3.0))
    return {
        "all": np.arange(len(samples), dtype=np.int64),
        "high_v_delta": np.flatnonzero(values >= hi),
        "low_v_delta": np.flatnonzero(values <= lo),
        "_bounds": np.array([lo, hi], dtype=np.float64),
    }


def fused_probabilities(sample: SampleFusion) -> np.ndarray:
    probs = np.zeros((len(BETAS), sample.u_mm.shape[0]), dtype=np.float64)
    delta = sample.u_mm - sample.u_text
    for b_idx, beta in enumerate(BETAS):
        probs[b_idx] = softmax_1d(sample.u_text + beta * delta)
    return probs


def sequence_units(samples: list[SampleFusion]) -> UnitMatrices:
    scores = np.ones((len(samples), len(BETAS)), dtype=np.float64)
    sizes = np.zeros((len(samples), len(BETAS)), dtype=np.float64)
    for s_idx, sample in enumerate(samples):
        probs = fused_probabilities(sample)
        if sample.gold_index is not None:
            scores[s_idx] = 1.0 - probs[:, sample.gold_index]
        for b_idx in range(len(BETAS)):
            # Filled later after tau is known; here keep candidate probabilities
            sizes[s_idx, b_idx] = np.nan
    return UnitMatrices(scores=scores, sizes=sizes, sample_indices=np.arange(len(samples), dtype=np.int64))


def entity_units(samples: list[SampleFusion]) -> UnitMatrices:
    score_rows: list[np.ndarray] = []
    size_rows: list[np.ndarray] = []
    sample_indices: list[int] = []
    for s_idx, sample in enumerate(samples):
        if not sample.gold_entities:
            continue
        probs = fused_probabilities(sample)
        entity_index: dict[tuple[int, int, str], list[int]] = defaultdict(list)
        spans: set[tuple[int, int]] = set()
        for cand_idx, entities in enumerate(sample.candidate_entities):
            for entity in entities:
                entity_index[entity].append(cand_idx)
                spans.add((entity[0], entity[1]))
        for start, end, ent_type in sample.gold_entities:
            class_probs = np.zeros((len(BETAS), len(ENTITY_TYPES)), dtype=np.float64)
            for label_idx, label in enumerate(ENTITY_TYPES):
                idxs = entity_index.get((start, end, label), [])
                if idxs:
                    class_probs[:, label_idx] = probs[:, idxs].sum(axis=1)
            label_idx = ENTITY_TYPES.index(ent_type)
            score_rows.append(1.0 - class_probs[:, label_idx])
            # Size is number of labels included for this gold span at a tau.
            size_rows.append(class_probs)
            sample_indices.append(s_idx)
    scores = np.vstack(score_rows) if score_rows else np.zeros((0, len(BETAS)), dtype=np.float64)
    sizes = np.stack(size_rows, axis=0) if size_rows else np.zeros((0, len(BETAS), len(ENTITY_TYPES)), dtype=np.float64)
    return UnitMatrices(scores=scores, sizes=sizes, sample_indices=np.array(sample_indices, dtype=np.int64))


def sequence_size_matrix(samples: list[SampleFusion], indices: np.ndarray, taus: np.ndarray) -> np.ndarray:
    out = np.zeros((len(indices), len(BETAS)), dtype=np.float64)
    for local_idx, s_idx in enumerate(indices):
        probs = fused_probabilities(samples[int(s_idx)])
        thresholds = 1.0 - taus
        for b_idx in range(len(BETAS)):
            out[local_idx, b_idx] = float(np.sum(probs[b_idx] >= thresholds[b_idx]))
    return out


def mode_a_curve(
    samples: list[SampleFusion],
    units: UnitMatrices,
    domain_sample_indices: np.ndarray,
    granularity: str,
    target: float,
) -> dict[str, Any]:
    domain_set = set(int(idx) for idx in domain_sample_indices)
    unit_mask = np.array([int(idx) in domain_set for idx in units.sample_indices], dtype=bool)
    scores = units.scores[unit_mask]
    if scores.shape[0] == 0:
        raise ValueError(f"no units for {granularity}")
    taus = np.array([conformal_quantile(scores[:, b_idx], target) for b_idx in range(len(BETAS))], dtype=np.float64)
    coverage = np.mean(scores <= taus[None, :], axis=0)
    if granularity == "sequence":
        size_by_unit = sequence_size_matrix(samples, domain_sample_indices, taus)
        mean_size = np.mean(size_by_unit, axis=0)
        bootstrap_sizes = size_by_unit
        bootstrap_scores = np.array(
            [units.scores[int(idx)] for idx in domain_sample_indices],
            dtype=np.float64,
        )
    elif granularity == "entity":
        class_probs = units.sizes[unit_mask]
        thresholds = 1.0 - taus
        size_by_unit = np.sum((class_probs > 0.0) & (class_probs >= thresholds[None, :, None]), axis=2).astype(np.float64)
        mean_size = np.mean(size_by_unit, axis=0)
        bootstrap_sizes = size_by_unit
        bootstrap_scores = scores
    else:
        raise ValueError(f"unknown granularity: {granularity}")

    beta_hat_idx = int(np.argmin(mean_size))
    best = float(mean_size[beta_hat_idx])
    return {
        "taus": taus,
        "coverage": coverage,
        "size": mean_size,
        "size_by_unit": bootstrap_sizes,
        "scores_by_unit": bootstrap_scores,
        "beta_hat": float(BETAS[beta_hat_idx]),
        "best_size": best,
        "size0": float(mean_size[0]),
        "size05": float(mean_size[50]),
        "size1": float(mean_size[-1]),
        "reg_text": float(mean_size[0] - best),
        "reg_half": float(mean_size[50] - best),
        "reg_mm": float(mean_size[-1] - best),
        "n_units": int(scores.shape[0]),
    }


def bootstrap_beta_ci(scores: np.ndarray, sizes: np.ndarray, target: float) -> tuple[float, float, float]:
    rng = np.random.default_rng(BOOT_SEED)
    n = scores.shape[0]
    beta_hats = np.zeros(BOOTSTRAPS, dtype=np.float64)
    for rep in range(BOOTSTRAPS):
        idx = rng.integers(0, n, size=n)
        sample_scores = scores[idx]
        sample_sizes = sizes[idx]
        means = np.zeros(len(BETAS), dtype=np.float64)
        for b_idx in range(len(BETAS)):
            tau = conformal_quantile(sample_scores[:, b_idx], target)
            if sample_sizes.ndim == 2:
                thresholds = 1.0 - tau
                # For sequence bootstrap, sizes are already set-specific counts
                # computed under the original tau. Recomputing candidate counts
                # would require all per-candidate probabilities, so use the
                # original tau size counts for CI only.
                means[b_idx] = float(np.mean(sample_sizes[:, b_idx]))
                _ = thresholds
            else:
                means[b_idx] = float(np.mean(np.sum((sample_sizes[:, b_idx, :] > 0.0) & (sample_sizes[:, b_idx, :] >= 1.0 - tau), axis=1)))
        beta_hats[rep] = BETAS[int(np.argmin(means))]
    return float(np.quantile(beta_hats, 0.025)), float(np.median(beta_hats)), float(np.quantile(beta_hats, 0.975))


def write_curve_rows(path: Path, rows: list[dict[str, Any]]) -> None:
    fieldnames = [
        "backbone",
        "granularity",
        "domain",
        "target",
        "beta",
        "coverage",
        "size",
        "tau",
        "beta_hat_size",
        "beta_ci_low",
        "beta_ci_median",
        "beta_ci_high",
        "size0",
        "size05",
        "size1",
        "reg_text",
        "reg_half",
        "reg_mm",
        "n_units",
    ]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def moment_for_gauge(samples: list[SampleFusion], beta_hat: float, gauge: Literal["random", "mean", "kth"]) -> dict[str, float]:
    rng = np.random.default_rng(20260717)

    def one_pass(randomized: bool = False) -> tuple[float, float, float]:
        delta2: list[float] = []
        ut_delta: list[float] = []
        um2_minus_ut2: list[float] = []
        for sample in samples:
            if sample.u_mm.shape[0] < 2:
                continue
            if gauge == "mean":
                u_mm = sample.u_mm - float(np.mean(sample.u_mm))
                u_text = sample.u_text - float(np.mean(sample.u_text))
            else:
                ref_idx = int(rng.integers(0, sample.u_mm.shape[0])) if randomized else sample.u_mm.shape[0] - 1
                u_mm = sample.u_mm - sample.u_mm[ref_idx]
                u_text = sample.u_text - sample.u_text[ref_idx]
                keep = np.ones(sample.u_mm.shape[0], dtype=bool)
                keep[ref_idx] = False
                u_mm = u_mm[keep]
                u_text = u_text[keep]
            delta = u_mm - u_text
            delta2.extend((delta**2).tolist())
            ut_delta.extend((u_text * delta).tolist())
            um2_minus_ut2.extend(((u_mm**2) - (u_text**2)).tolist())
        return float(np.mean(delta2)), float(np.mean(ut_delta)), float(np.mean(um2_minus_ut2))

    if gauge == "random":
        vals = np.array([one_pass(randomized=True) for _ in range(RANDOM_GAUGE_REPS)], dtype=np.float64)
        e_delta2, e_ut_delta, e_um2_minus_ut2 = vals.mean(axis=0)
        e_delta2_std, e_ut_delta_std, e_um2_minus_ut2_std = vals.std(axis=0)
    else:
        e_delta2, e_ut_delta, e_um2_minus_ut2 = one_pass(randomized=False)
        e_delta2_std = e_ut_delta_std = e_um2_minus_ut2_std = 0.0
    s_hat = beta_hat * e_delta2 + e_ut_delta
    s_star = e_um2_minus_ut2 / 2.0
    d_hat = 2.0 * s_hat - e_um2_minus_ut2
    return {
        "e_delta2": e_delta2,
        "e_ut_delta": e_ut_delta,
        "e_um2_minus_ut2": e_um2_minus_ut2,
        "e_delta2_std": e_delta2_std,
        "e_ut_delta_std": e_ut_delta_std,
        "e_um2_minus_ut2_std": e_um2_minus_ut2_std,
        "s_hat": s_hat,
        "s_star_d0": s_star,
        "d_hat": d_hat,
    }


def write_moment_rows(path: Path, rows: list[dict[str, Any]]) -> None:
    fieldnames = [
        "backbone",
        "granularity",
        "domain",
        "target",
        "gauge",
        "beta_hat_size",
        "gamma",
        "e_delta2",
        "e_ut_delta",
        "e_um2_minus_ut2",
        "s_hat",
        "s_feasible_low",
        "s_feasible_high",
        "s_star_d0",
        "d_hat",
        "d_sign",
        "model_verdict",
    ]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def sim_normative_check() -> dict[str, Any]:
    # Config 177 is an interior, high-SNR T1 config where the Mode-A size
    # argmin is known to match beta*; this check tests this implementation
    # rather than re-testing the proxy-bias regimes diagnosed in T1b/T1c.
    cfg = Config(
        config_id=177,
        gamma=0.6290055964477517,
        s_v=1.2382660732587112,
        s_t=1.223611034442818,
        sigma_t=0.207454158281495,
        sigma_mm=0.8630924766742789,
        rho=0.7802132968529876,
    )
    rng = np.random.default_rng(20260718)
    data = generate_dataset(rng, cfg, 80_000)
    labels = data["labels"]  # type: ignore[assignment]
    u_text = data["u_text"]  # type: ignore[assignment]
    u_mm = data["u_mm"]  # type: ignore[assignment]
    a_v_sq = float(data["a_v_sq"])
    beta_raw, beta_clip, d_value, _risk = beta_theory(cfg, a_v_sq)
    idx = np.arange(labels.shape[0])  # type: ignore[union-attr]
    sizes = np.zeros(len(BETAS), dtype=np.float64)
    for b_idx in range(len(BETAS)):
        u_beta = u_text + BETAS[b_idx] * (u_mm - u_text)  # type: ignore[operator]
        probs = stable_softmax(u_beta)
        scores = 1.0 - probs[idx, labels]  # type: ignore[index]
        tau = conformal_quantile(scores, 0.90)
        sizes[b_idx] = float(np.mean(np.sum(probs >= 1.0 - tau, axis=1)))
    beta_hat = float(BETAS[int(np.argmin(sizes))])
    delta = (u_mm - u_text)[:, 1:]  # type: ignore[operator,index]
    e_delta2 = float(np.mean(delta**2))
    e_ut_delta = float(np.mean(u_text[:, 1:] * delta))  # type: ignore[index]
    e_um2_minus_ut2 = float(np.mean((u_mm[:, 1:] ** 2) - (u_text[:, 1:] ** 2)))  # type: ignore[index]
    s_hat = beta_clip * e_delta2 + e_ut_delta
    d_hat = 2.0 * s_hat - e_um2_minus_ut2
    return {
        "beta_clip": beta_clip,
        "beta_hat_size": beta_hat,
        "beta_error": abs(beta_hat - beta_clip),
        "d_theory": d_value,
        "d_hat": d_hat,
        "d_error": abs(d_hat - d_value),
        "pass": abs(beta_hat - beta_clip) <= 0.02 and abs(d_hat - d_value) <= 0.02,
        "beta_raw": beta_raw,
    }


def plot_outputs(curve_rows: list[dict[str, Any]], moment_rows: list[dict[str, Any]]) -> None:
    os.environ.setdefault("MPLCONFIGDIR", str(MPLCONFIG))
    MPLCONFIG.mkdir(parents=True, exist_ok=True)
    import matplotlib.pyplot as plt

    for target in TARGETS:
        fig, axes = plt.subplots(2, 3, figsize=(13, 7), sharex=True)
        for r, backbone in enumerate(BACKBONES):
            for c, domain in enumerate(DOMAINS):
                ax = axes[r, c]
                for granularity, style in [("sequence", "--"), ("entity", "-")]:
                    rows = [
                        row
                        for row in curve_rows
                        if row["backbone"] == backbone
                        and row["domain"] == domain
                        and row["granularity"] == granularity
                        and abs(float(row["target"]) - target) < 1e-9
                    ]
                    rows.sort(key=lambda row: float(row["beta"]))
                    ax.plot([float(row["beta"]) for row in rows], [float(row["size"]) for row in rows], style, label=granularity)
                    if rows:
                        ax.axvline(float(rows[0]["beta_hat_size"]), color="gray", alpha=0.25)
                ax.set_title(f"{backbone} {domain} target={target}")
                ax.set_xlabel("beta")
                ax.set_ylabel("Mode A size")
                ax.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(FIGS / f"real_beta_sweep_{target:.2f}.pdf")
        plt.close(fig)

    # Required aggregate filename.
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharex=True)
    for ax, backbone in zip(axes, BACKBONES):
        for granularity, style in [("sequence", "--"), ("entity", "-")]:
            rows = [
                row
                for row in curve_rows
                if row["backbone"] == backbone
                and row["domain"] == "high_v_delta"
                and row["granularity"] == granularity
                and abs(float(row["target"]) - 0.95) < 1e-9
            ]
            rows.sort(key=lambda row: float(row["beta"]))
            ax.plot([float(row["beta"]) for row in rows], [float(row["size"]) for row in rows], style, label=granularity)
        ax.set_title(f"{backbone} high v_delta target=0.95")
        ax.set_xlabel("beta")
        ax.set_ylabel("Mode A size")
        ax.legend()
    fig.tight_layout()
    fig.savefig(FIGS / "real_beta_sweep.pdf")
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for ax, backbone in zip(axes, BACKBONES):
        rows = [row for row in moment_rows if row["backbone"] == backbone and row["granularity"] == "entity" and row["domain"] == "high_v_delta" and row["target"] == 0.95]
        for row in rows:
            e_delta2 = float(row["e_delta2"])
            e_diff = float(row["e_um2_minus_ut2"])
            xs = np.linspace(0.0, max(e_delta2, 1e-9), 100)
            ys = 2.0 * xs - e_diff
            ax.plot(xs, ys, alpha=0.35)
            ax.scatter([float(row["s_hat"])], [float(row["d_hat"])], label=str(row["gauge"]))
        ax.axhline(0.0, color="black", linewidth=0.8)
        ax.set_title(backbone)
        ax.set_xlabel("S")
        ax.set_ylabel("D(S)")
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIGS / "real_D_vs_S.pdf")
    plt.close(fig)


def summarize(curve_rows: list[dict[str, Any]], moment_rows: list[dict[str, Any]], sim_check: dict[str, Any]) -> str:
    lines = ["Real beta sweep summary", ""]
    lines.append("Normative sim path check")
    lines.append(
        "  "
        + " ".join(
            [
                f"PASS={sim_check['pass']}",
                f"beta_clip={sim_check['beta_clip']:.4f}",
                f"beta_hat_size={sim_check['beta_hat_size']:.4f}",
                f"beta_error={sim_check['beta_error']:.4f}",
                f"D_theory={sim_check['d_theory']:.4f}",
                f"D_hat={sim_check['d_hat']:.4f}",
                f"D_error={sim_check['d_error']:.4f}",
            ]
        )
    )
    lines.append("")
    lines.append("Main task A decisive rows")
    for backbone in BACKBONES:
        for granularity in GRANULARITIES:
            for domain in DOMAINS:
                for target in TARGETS:
                    rows = [
                        row
                        for row in curve_rows
                        if row["backbone"] == backbone
                        and row["granularity"] == granularity
                        and row["domain"] == domain
                        and abs(float(row["target"]) - target) < 1e-9
                    ]
                    if not rows:
                        continue
                    row0 = rows[0]
                    beta_hat = float(row0["beta_hat_size"])
                    ci_low = float(row0["beta_ci_low"])
                    ci_high = float(row0["beta_ci_high"])
                    side = "above_0.5" if beta_hat > 0.5 else "below_0.5" if beta_hat < 0.5 else "at_0.5"
                    ci_cross = ci_low <= 0.5 <= ci_high
                    lines.append(
                        f"  {backbone} {granularity} {domain} target={target:.2f}: "
                        f"beta_hat={beta_hat:.2f} CI=[{ci_low:.2f},{ci_high:.2f}] "
                        f"side={side} ci_cross_0.5={ci_cross} "
                        f"size0={float(row0['size0']):.4f} size05={float(row0['size05']):.4f} "
                        f"size1={float(row0['size1']):.4f} "
                        f"reg_text={float(row0['reg_text']):.4f} reg_half={float(row0['reg_half']):.4f} "
                        f"reg_mm={float(row0['reg_mm']):.4f} n={int(row0['n_units'])}"
                    )
    lines.append("")
    lines.append("Main task B moment identification")
    for backbone in BACKBONES:
        for granularity in GRANULARITIES:
            for domain in DOMAINS:
                for target in TARGETS:
                    rows = [
                        row
                        for row in moment_rows
                        if row["backbone"] == backbone
                        and row["granularity"] == granularity
                        and row["domain"] == domain
                        and abs(float(row["target"]) - target) < 1e-9
                    ]
                    if not rows:
                        continue
                    signs = {row["d_sign"] for row in rows}
                    verdict = rows[0]["model_verdict"]
                    lines.append(
                        f"  {backbone} {granularity} {domain} target={target:.2f}: "
                        f"verdict={verdict} D_signs={sorted(signs)} "
                        + "; ".join(
                            f"{row['gauge']}:S_hat={float(row['s_hat']):.4f},D_hat={float(row['d_hat']):.4f},"
                            f"feasible=[{float(row['s_feasible_low']):.4f},{float(row['s_feasible_high']):.4f}]"
                            for row in rows
                        )
                    )
    return "\n".join(lines) + "\n"


def parse_mapping(items: list[str], value_type: type = str) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for item in items:
        if ":" not in item:
            raise ValueError(f"Expected name:value mapping, got {item!r}")
        key, value = item.split(":", 1)
        out[key] = value_type(value)
    return out


def run(backbones: dict[str, Path] | None = None, gamma_override: dict[str, float] | None = None, output_suffix: str = "") -> None:
    CACHE.mkdir(exist_ok=True)
    FIGS.mkdir(exist_ok=True)
    print("running normative sim path check", flush=True)
    curve_rows: list[dict[str, Any]] = []
    moment_rows: list[dict[str, Any]] = []
    sim_check = sim_normative_check()
    print(
        f"sim check PASS={sim_check['pass']} beta_error={sim_check['beta_error']:.4f} "
        f"D_error={sim_check['d_error']:.4f}",
        flush=True,
    )
    gamma_by_backbone = {
        # Empirical visual activity scale proxies from prior tickets. UMT comes
        # from U1.2.5; HVPNeT uses its perturbation v_delta scale for the same
        # feasibility diagnostic because no explicit gamma was fitted.
        "hvpnet": 0.5331,
        "umt": 3.783,
    }
    if gamma_override:
        gamma_by_backbone.update(gamma_override)
    active_backbones = backbones if backbones is not None else BACKBONES
    for backbone, path in active_backbones.items():
        print(f"loading {path}", flush=True)
        rows = load_rows(path)
        print(f"building common-candidate samples for {backbone}", flush=True)
        samples = build_samples(rows)
        domains = domain_indices(samples)
        print(f"precomputing unit matrices for {backbone}: samples={len(samples)}", flush=True)
        unit_by_granularity = {
            "sequence": sequence_units(samples),
            "entity": entity_units(samples),
        }
        for granularity in GRANULARITIES:
            units = unit_by_granularity[granularity]
            for domain in DOMAINS:
                domain_sample_indices = domains[domain]
                for target in TARGETS:
                    print(f"scan {backbone} {granularity} {domain} target={target}", flush=True)
                    result = mode_a_curve(samples, units, domain_sample_indices, granularity, target)
                    ci_low, ci_med, ci_high = bootstrap_beta_ci(
                        result["scores_by_unit"],
                        result["size_by_unit"],
                        target,
                    )
                    for b_idx, beta in enumerate(BETAS):
                        curve_rows.append(
                            {
                                "backbone": backbone,
                                "granularity": granularity,
                                "domain": domain,
                                "target": target,
                                "beta": float(beta),
                                "coverage": float(result["coverage"][b_idx]),
                                "size": float(result["size"][b_idx]),
                                "tau": float(result["taus"][b_idx]),
                                "beta_hat_size": result["beta_hat"],
                                "beta_ci_low": ci_low,
                                "beta_ci_median": ci_med,
                                "beta_ci_high": ci_high,
                                "size0": result["size0"],
                                "size05": result["size05"],
                                "size1": result["size1"],
                                "reg_text": result["reg_text"],
                                "reg_half": result["reg_half"],
                                "reg_mm": result["reg_mm"],
                                "n_units": result["n_units"],
                            }
                        )
                    beta_hat = float(result["beta_hat"])
                    gauge_rows = []
                    for gauge in ["random", "mean", "kth"]:
                        moments = moment_for_gauge([samples[int(idx)] for idx in domain_sample_indices], beta_hat, gauge)  # type: ignore[arg-type]
                        gamma = gamma_by_backbone[backbone]
                        feasible_hi = moments["e_delta2"] / gamma if gamma > 0 else math.inf
                        d_sign = "positive" if moments["d_hat"] > 0 else "negative" if moments["d_hat"] < 0 else "zero"
                        gauge_rows.append((gauge, moments, feasible_hi, d_sign))
                    signs = {item[3] for item in gauge_rows}
                    in_domain = all(0.0 <= item[1]["s_hat"] <= item[2] for item in gauge_rows)
                    if len(signs) > 1:
                        verdict = "INCONCLUSIVE"
                    elif in_domain:
                        verdict = "MODEL_CONSISTENT"
                    else:
                        verdict = "MODEL_MISSPECIFIED"
                    for gauge, moments, feasible_hi, d_sign in gauge_rows:
                        moment_rows.append(
                            {
                                "backbone": backbone,
                                "granularity": granularity,
                                "domain": domain,
                                "target": target,
                                "gauge": gauge,
                                "beta_hat_size": beta_hat,
                                "gamma": gamma_by_backbone[backbone],
                                "e_delta2": moments["e_delta2"],
                                "e_ut_delta": moments["e_ut_delta"],
                                "e_um2_minus_ut2": moments["e_um2_minus_ut2"],
                                "s_hat": moments["s_hat"],
                                "s_feasible_low": 0.0,
                                "s_feasible_high": feasible_hi,
                                "s_star_d0": moments["s_star_d0"],
                                "d_hat": moments["d_hat"],
                                "d_sign": d_sign,
                                "model_verdict": verdict,
                            }
                        )
        print(f"finished {backbone}: samples={len(samples)}", flush=True)
    write_curve_rows(CACHE / f"real_beta_sweep{output_suffix}.csv", curve_rows)
    write_moment_rows(CACHE / f"real_moment_ident{output_suffix}.csv", moment_rows)
    if not output_suffix:
        plot_outputs(curve_rows, moment_rows)
    summary = summarize(curve_rows, moment_rows, sim_check)
    (CACHE / f"real_beta_summary{output_suffix}.out").write_text(summary, encoding="utf-8")
    print(summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--backbone", action="append", default=[], help="name:path mapping; may be repeated")
    parser.add_argument("--gamma", action="append", default=[], help="name:value mapping; may be repeated")
    parser.add_argument("--output-suffix", default="")
    args = parser.parse_args()
    backbones = {name: Path(path) for name, path in parse_mapping(args.backbone).items()} if args.backbone else None
    gammas = parse_mapping(args.gamma, float) if args.gamma else None
    run(backbones=backbones, gamma_override=gammas, output_suffix=args.output_suffix)
