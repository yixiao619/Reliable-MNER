from __future__ import annotations

import csv
import json
import math
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import matplotlib.pyplot as plt
import numpy as np

try:
    from cp.cp_core import conformal_quantile
    from cp.entities import extract_entities
    from cp.entity_cp import ENTITY_TYPES, entity_prediction_set
except ModuleNotFoundError:
    from cp_core import conformal_quantile
    from entities import extract_entities
    from entity_cp import ENTITY_TYPES, entity_prediction_set


ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "cache"
FIGS = ROOT / "figs"
SEEDS = [20260701 + idx for idx in range(20)]
BACKBONES = {
    "hvpnet": CACHE / "hvpnet_t15_test.jsonl",
    "umt": CACHE / "umt_t15_test.jsonl",
}
TARGETS = [0.90, 0.95]
DOMAINS = ["all", "high_v_delta", "low_v_delta"]
GRANULARITIES = ["entity", "sequence"]
FAMILIES = ["LAC", "APS", "RAPS"]
BASE_BETAS = [0.0, 0.5, 1.0]
RAPS_ENTITY_GRID = [(k, lam) for k in [0, 1, 2, 3] for lam in [0.0, 0.01, 0.1]]
RAPS_SEQUENCE_GRID = [(k, lam) for k in [0, 5, 20] for lam in [0.0, 0.01, 0.1]]
BOOT_SEED = 20260717
KNOWN_TOL = 1e-9


ScoreFamily = Literal["LAC", "APS", "RAPS"]


@dataclass(frozen=True)
class Sample:
    sample_id: str
    v_delta: float
    u_mm: np.ndarray
    u_text: np.ndarray
    seqs: list[tuple[str, ...]]
    gold_index: int | None
    gold_entities: list[tuple[int, int, str]]
    cand_entities: list[set[tuple[int, int, str]]]


@dataclass(frozen=True)
class Unit:
    sample_idx: int
    label_index: int | None
    probs_by_beta: dict[float, np.ndarray]


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def softmax(values: np.ndarray) -> np.ndarray:
    shifted = values - np.max(values)
    exp = np.exp(shifted)
    return exp / np.sum(exp)


def topk_logp(topk: list[dict[str, Any]]) -> dict[tuple[str, ...], float]:
    return {tuple(item["seq"]): float(item["logp"]) for item in topk}


def build_samples(rows: list[dict[str, Any]]) -> list[Sample]:
    samples: list[Sample] = []
    for row in rows:
        mm = topk_logp(row["topk_mm"])
        text = topk_logp(row["topk_text"])
        common = [tuple(item["seq"]) for item in row["topk_mm"] if tuple(item["seq"]) in text]
        if not common:
            continue
        gold = tuple(row["gold"])
        samples.append(
            Sample(
                sample_id=str(row["id"]),
                v_delta=float(row["v_delta"]),
                u_mm=np.array([mm[seq] for seq in common], dtype=np.float64),
                u_text=np.array([text[seq] for seq in common], dtype=np.float64),
                seqs=common,
                gold_index=common.index(gold) if gold in common else None,
                gold_entities=[tuple(item) for item in row["gold_entities"]],
                cand_entities=[set(extract_entities(list(seq))) for seq in common],
            )
        )
    return samples


def domain_sample_indices(samples: list[Sample]) -> dict[str, np.ndarray]:
    vals = np.array([sample.v_delta for sample in samples], dtype=np.float64)
    q33, q67 = float(np.quantile(vals, 1.0 / 3.0)), float(np.quantile(vals, 2.0 / 3.0))
    return {
        "all": np.arange(len(samples), dtype=np.int64),
        "high_v_delta": np.flatnonzero(vals >= q67),
        "low_v_delta": np.flatnonzero(vals <= q33),
    }


def beta_probs(sample: Sample, beta: float) -> np.ndarray:
    return softmax(sample.u_text + beta * (sample.u_mm - sample.u_text))


def sequence_units(samples: list[Sample], betas: list[float]) -> list[Unit]:
    units = []
    for sample_idx, sample in enumerate(samples):
        probs = {beta: beta_probs(sample, beta) for beta in betas}
        units.append(Unit(sample_idx=sample_idx, label_index=sample.gold_index, probs_by_beta=probs))
    return units


def entity_units(samples: list[Sample], betas: list[float]) -> list[Unit]:
    units = []
    for sample_idx, sample in enumerate(samples):
        if not sample.gold_entities:
            continue
        seq_probs = {beta: beta_probs(sample, beta) for beta in betas}
        index: dict[tuple[int, int, str], list[int]] = defaultdict(list)
        for cand_idx, entities in enumerate(sample.cand_entities):
            for entity in entities:
                index[entity].append(cand_idx)
        for start, end, ent_type in sample.gold_entities:
            label_index = ENTITY_TYPES.index(ent_type)
            probs_by_beta = {}
            for beta, probs in seq_probs.items():
                class_probs = np.zeros(len(ENTITY_TYPES), dtype=np.float64)
                for label_idx, label in enumerate(ENTITY_TYPES):
                    idxs = index.get((start, end, label), [])
                    if idxs:
                        class_probs[label_idx] = float(np.sum(probs[idxs]))
                probs_by_beta[beta] = class_probs
            units.append(Unit(sample_idx=sample_idx, label_index=label_index, probs_by_beta=probs_by_beta))
    return units


def ranked_scores(probs: np.ndarray, family: ScoreFamily, u_values: np.ndarray, k_reg: int = 0, lam: float = 0.0) -> np.ndarray:
    order = sorted(range(len(probs)), key=lambda idx: (-float(probs[idx]), idx))
    scores = np.ones(len(probs), dtype=np.float64) * math.inf
    cumulative = 0.0
    for rank0, label_idx in enumerate(order):
        p = float(probs[label_idx])
        rank = rank0 + 1
        if family == "LAC":
            score = 1.0 - p
        elif family == "APS":
            score = cumulative + float(u_values[label_idx]) * p
        elif family == "RAPS":
            score = cumulative + float(u_values[label_idx]) * p + lam * max(rank - k_reg, 0)
        else:
            raise ValueError(f"unknown family: {family}")
        scores[label_idx] = score
        cumulative += p
    return scores


def unit_scores_and_sizes(
    units: list[Unit],
    beta: float,
    family: ScoreFamily,
    granularity: str,
    seed_offset: int,
    k_reg: int = 0,
    lam: float = 0.0,
) -> tuple[np.ndarray, list[np.ndarray]]:
    scores = np.zeros(len(units), dtype=np.float64)
    all_label_scores: list[np.ndarray] = []
    for unit_idx, unit in enumerate(units):
        probs = unit.probs_by_beta[beta]
        rng = np.random.default_rng(BOOT_SEED + seed_offset * 1000003 + unit_idx)
        u_values = rng.random(len(probs))
        label_scores = ranked_scores(probs, family, u_values, k_reg=k_reg, lam=lam)
        scores[unit_idx] = 1.0 if unit.label_index is None else label_scores[unit.label_index]
        if granularity == "entity":
            label_scores = np.where(probs > 0.0, label_scores, math.inf)
        all_label_scores.append(label_scores)
    return scores, all_label_scores


def mean_set_size(label_scores: list[np.ndarray], tau: float) -> float:
    if not label_scores:
        return float("nan")
    return float(np.mean([np.sum(scores <= tau) for scores in label_scores]))


def select_scores(label_scores: list[np.ndarray], indices: np.ndarray) -> list[np.ndarray]:
    return [label_scores[int(idx)] for idx in indices]


def split_indices_by_sample(units: list[Unit], sample_domain: np.ndarray, seed: int) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    sample_perm = rng.permutation(sample_domain)
    cal_samples = set(int(idx) for idx in sample_perm[: len(sample_perm) // 2])
    test_samples = set(int(idx) for idx in sample_perm[len(sample_perm) // 2 :])
    cal_units = np.array([idx for idx, unit in enumerate(units) if unit.sample_idx in cal_samples], dtype=np.int64)
    test_units = np.array([idx for idx, unit in enumerate(units) if unit.sample_idx in test_samples], dtype=np.int64)
    return cal_units, test_units


def tune_raps(
    scores_cache: dict[tuple[int, float], tuple[np.ndarray, np.ndarray]],
    units: list[Unit],
    sample_domain: np.ndarray,
    beta: float,
    target: float,
    granularity: str,
    seed: int,
) -> tuple[int, float]:
    cal_units, _ = split_indices_by_sample(units, sample_domain, seed)
    rng = np.random.default_rng(seed + 177)
    shuffled = rng.permutation(cal_units)
    tune_cal = shuffled[: len(shuffled) // 2]
    tune_eval = shuffled[len(shuffled) // 2 :]
    grid = RAPS_ENTITY_GRID if granularity == "entity" else RAPS_SEQUENCE_GRID
    best = (math.inf, grid[0])
    for k_reg, lam in grid:
        scores, label_scores = scores_cache[(k_reg, lam)]
        if tune_cal.size == 0 or tune_eval.size == 0:
            continue
        tau = conformal_quantile(scores[tune_cal].tolist(), target)
        cov = float(np.mean(scores[tune_eval] <= tau))
        size = mean_set_size(select_scores(label_scores, tune_eval), tau)
        penalty = 0.0 if cov >= target - 1e-12 else 1000.0 * (target - cov)
        objective = size + penalty
        if objective < best[0]:
            best = (objective, (k_reg, lam))
    return best[1]


def run_split_protocol(
    samples: list[Sample],
    units: list[Unit],
    sample_domain: np.ndarray,
    beta: float,
    family: ScoreFamily,
    granularity: str,
    target: float,
) -> dict[str, Any]:
    fold_cov = []
    fold_size = []
    selected_params = []
    fold_size_range = []
    fixed_scores_cache: dict[tuple[int, float], tuple[np.ndarray, list[np.ndarray]]] | None = None
    fixed_scores: np.ndarray | None = None
    fixed_label_scores: list[np.ndarray] | None = None
    if family == "RAPS":
        grid = RAPS_ENTITY_GRID if granularity == "entity" else RAPS_SEQUENCE_GRID
        fixed_scores_cache = {
            (k_reg, lam): unit_scores_and_sizes(units, beta, family, granularity, 0, k_reg, lam)
            for k_reg, lam in grid
        }
    else:
        fixed_scores, fixed_label_scores = unit_scores_and_sizes(units, beta, family, granularity, 0)
    for seed_idx, seed in enumerate(SEEDS):
        if family == "RAPS":
            assert fixed_scores_cache is not None
            scores_cache = fixed_scores_cache
            k_reg, lam = tune_raps(scores_cache, units, sample_domain, beta, target, granularity, seed)
            scores, label_scores = scores_cache[(k_reg, lam)]
            selected_params.append((k_reg, lam))
        else:
            assert fixed_scores is not None and fixed_label_scores is not None
            scores, label_scores = fixed_scores, fixed_label_scores
            selected_params.append((0, 0.0))
        cal_units, test_units = split_indices_by_sample(units, sample_domain, seed)
        if cal_units.size == 0 or test_units.size == 0:
            continue
        tau = conformal_quantile(scores[cal_units].tolist(), target)
        fold_cov.append(float(np.mean(scores[test_units] <= tau)))
        selected_label_scores = select_scores(label_scores, test_units)
        fold_size.append(mean_set_size(selected_label_scores, tau))
        counts = [float(np.sum(item <= tau)) for item in selected_label_scores]
        fold_size_range.append(float(max(counts) - min(counts)) if counts else 0.0)
    if not fold_size:
        return {"coverage": math.nan, "size": math.nan, "size_std": math.nan, "status": "EMPTY", "params": ""}
    counts: dict[tuple[int, float], int] = defaultdict(int)
    for param in selected_params:
        counts[param] += 1
    status = "DEGENERATE" if max(fold_size) - min(fold_size) < 1e-9 else "OK"
    return {
        "coverage": float(np.mean(fold_cov)),
        "coverage_std": float(np.std(fold_cov)),
        "size": float(np.mean(fold_size)),
        "size_std": float(np.std(fold_size)),
        "status": status,
        "params": ";".join(f"k={k},lambda={lam}:n={n}" for (k, lam), n in sorted(counts.items())),
        "mean_unit_size_range": float(np.mean(fold_size_range)),
    }


def oracle_lac_size(units: list[Unit], beta: float, target: float, granularity: str) -> tuple[float, float]:
    probs_by_unit = [unit.probs_by_beta[beta] for unit in units]
    scores = np.array(
        [1.0 if unit.label_index is None else 1.0 - float(unit.probs_by_beta[beta][unit.label_index]) for unit in units],
        dtype=np.float64,
    )
    tau = conformal_quantile(scores.tolist(), target)
    threshold = 1.0 - tau
    if granularity == "entity":
        sizes = [float(np.sum((probs > 0.0) & (probs >= threshold))) for probs in probs_by_unit]
    else:
        sizes = [float(np.sum(probs >= threshold)) for probs in probs_by_unit]
    return float(np.mean(scores <= tau)), float(np.mean(sizes))


def read_beta_hats() -> dict[tuple[str, str, str, float], float]:
    out = {}
    with (CACHE / "real_beta_sweep_v2.csv").open("r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            out[(row["backbone"], row["granularity"], row["domain"], float(row["target"]))] = float(row["beta_hat_size"])
    return out


def read_known_sizes() -> dict[tuple[str, str, str, float], float]:
    out = {}
    with (CACHE / "real_beta_sweep_v2.csv").open("r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            if abs(float(row["beta"]) - 0.5) < 1e-12:
                out[(row["backbone"], row["granularity"], row["domain"], float(row["target"]))] = float(row["size"])
    return out


def read_real_beta_sizes() -> dict[tuple[str, str, str, float, float], float]:
    out = {}
    with (CACHE / "real_beta_sweep_v2.csv").open("r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            out[(row["backbone"], row["granularity"], row["domain"], float(row["target"]), float(row["beta"]))] = float(row["size"])
    return out


def nearest_real_size(real_sizes: dict[tuple[str, str, str, float, float], float], backbone: str, granularity: str, domain: str, target: float, beta: float) -> float:
    candidates = [
        (abs(key_beta - beta), size)
        for (bb, gr, dm, tg, key_beta), size in real_sizes.items()
        if bb == backbone and gr == granularity and dm == domain and abs(tg - target) < 1e-12
    ]
    return min(candidates, key=lambda item: item[0])[1] if candidates else math.nan


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    keys = sorted({key for row in rows for key in row})
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


def plot_grid(rows: list[dict[str, Any]]) -> None:
    FIGS.mkdir(exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.8), constrained_layout=True)
    for ax, backbone in zip(axes, ["hvpnet", "umt"]):
        subset = [
            row
            for row in rows
            if row["backbone"] == backbone
            and row["granularity"] == "entity"
            and row["domain"] == "all"
            and float(row["target"]) == 0.95
        ]
        betas = sorted({row["beta_label"] for row in subset}, key=lambda x: {"0": 0, "0.5": 1, "1": 2, "beta_hat": 3}[x])
        data = np.zeros((len(FAMILIES), len(betas)), dtype=np.float64)
        for i, family in enumerate(FAMILIES):
            for j, beta_label in enumerate(betas):
                match = [row for row in subset if row["family"] == family and row["beta_label"] == beta_label]
                data[i, j] = float(match[0]["size"]) if match else np.nan
        im = ax.imshow(data, aspect="auto", cmap="viridis")
        ax.set_xticks(range(len(betas)), betas)
        ax.set_yticks(range(len(FAMILIES)), FAMILIES)
        ax.set_title(backbone)
        for i in range(data.shape[0]):
            for j in range(data.shape[1]):
                ax.text(j, i, f"{data[i, j]:.2f}", ha="center", va="center", color="white", fontsize=8)
    fig.colorbar(im, ax=axes.ravel().tolist(), shrink=0.85, label="mean set size")
    fig.savefig(FIGS / "score_family_grid.pdf")
    plt.close(fig)


def main() -> None:
    beta_hats = read_beta_hats()
    known_sizes = read_known_sizes()
    real_sizes = read_real_beta_sizes()
    rows_out: list[dict[str, Any]] = []
    summary: list[str] = []
    g6_failures = []
    prepared: dict[tuple[str, str], tuple[list[Sample], list[Unit], dict[str, np.ndarray]]] = {}

    summary.append("G6 known-answer: LAC on P_cm(beta=0.5) vs real_beta_sweep_v2")
    for backbone, path in BACKBONES.items():
        samples = build_samples(load_jsonl(path))
        domains = domain_sample_indices(samples)
        for granularity in GRANULARITIES:
            betas_needed = sorted(set(BASE_BETAS + [0.5] + [beta_hats[(backbone, granularity, domain, target)] for domain in DOMAINS for target in TARGETS]))
            units = entity_units(samples, betas_needed) if granularity == "entity" else sequence_units(samples, betas_needed)
            prepared[(backbone, granularity)] = (samples, units, domains)
            for domain in DOMAINS:
                domain_set = set(int(idx) for idx in domains[domain])
                domain_units = [unit for unit in units if unit.sample_idx in domain_set]
                for target in TARGETS:
                    cov, size = oracle_lac_size(domain_units, 0.5, target, granularity)
                    known = known_sizes[(backbone, granularity, domain, target)]
                    diff = abs(size - known)
                    ok = diff <= KNOWN_TOL
                    summary.append(
                        f"{backbone}\t{granularity}\t{domain}\t{target:.2f}\t"
                        f"size={size:.12f}\tknown={known:.12f}\tdiff={diff:.3g}\tPASS={ok}"
                    )
                    if not ok:
                        g6_failures.append((backbone, granularity, domain, target, size, known))
    if g6_failures:
        summary.append("STOP: G6 failed; APS/RAPS not run.")
        (CACHE / "score_family_summary.out").write_text("\n".join(summary) + "\n", encoding="utf-8")
        write_csv(CACHE / "score_family.csv", rows_out)
        print("\n".join(summary))
        return

    summary.append("\nMain grid: score family x beta")
    for backbone in BACKBONES:
        for granularity in GRANULARITIES:
            samples, units, domains = prepared[(backbone, granularity)]
            for domain in DOMAINS:
                sample_domain = domains[domain]
                domain_set = set(int(idx) for idx in sample_domain)
                domain_units = [unit for unit in units if unit.sample_idx in domain_set]
                for target in TARGETS:
                    beta_hat = beta_hats[(backbone, granularity, domain, target)]
                    beta_items = [(0.0, "0"), (0.5, "0.5"), (1.0, "1"), (beta_hat, "beta_hat")]
                    if granularity == "sequence":
                        for family in FAMILIES:
                            for beta, beta_label in beta_items:
                                rows_out.append(
                                    {
                                        "backbone": backbone,
                                        "granularity": granularity,
                                        "domain": domain,
                                        "target": target,
                                        "family": family,
                                        "beta": beta,
                                        "beta_label": beta_label,
                                        "coverage": math.nan,
                                        "coverage_std": math.nan,
                                        "size": nearest_real_size(real_sizes, backbone, granularity, domain, target, beta) if family == "LAC" else math.nan,
                                        "size_std": math.nan,
                                        "status": "NO_RESOLUTION",
                                        "raps_params": "",
                                        "mean_unit_size_range": 0.0,
                                        "regret": "",
                                    }
                                )
                        continue
                    cell_rows = []
                    for family in FAMILIES:
                        for beta, beta_label in beta_items:
                            result = run_split_protocol(samples, domain_units, np.array(sorted(domain_set), dtype=np.int64), beta, family, granularity, target)
                            status = result["status"]
                            if granularity == "sequence" and (status == "DEGENERATE" or result["mean_unit_size_range"] < 1e-9):
                                status = "NO_RESOLUTION"
                            row = {
                                "backbone": backbone,
                                "granularity": granularity,
                                "domain": domain,
                                "target": target,
                                "family": family,
                                "beta": beta,
                                "beta_label": beta_label,
                                "coverage": result["coverage"],
                                "coverage_std": result.get("coverage_std", math.nan),
                                "size": result["size"],
                                "size_std": result["size_std"],
                                "status": status,
                                "raps_params": result["params"] if family == "RAPS" else "",
                                "mean_unit_size_range": result["mean_unit_size_range"],
                            }
                            cell_rows.append(row)
                    valid_sizes = [float(row["size"]) for row in cell_rows if row["status"] not in {"NO_RESOLUTION", "DEGENERATE"} and not math.isnan(float(row["size"]))]
                    best_size = min(valid_sizes) if valid_sizes else math.nan
                    for row in cell_rows:
                        row["regret"] = "" if math.isnan(best_size) or row["status"] in {"NO_RESOLUTION", "DEGENERATE"} else float(row["size"]) - best_size
                        rows_out.append(row)

    # Summaries for entity/sequence design-space span.
    for backbone in BACKBONES:
        for target in TARGETS:
            for granularity in GRANULARITIES:
                subset = [
                    row for row in rows_out
                    if row["backbone"] == backbone and row["granularity"] == granularity and row["domain"] == "all" and float(row["target"]) == target
                ]
                valid = [float(row["size"]) for row in subset if row["status"] not in {"NO_RESOLUTION", "DEGENERATE"}]
                span = max(valid) - min(valid) if valid else math.nan
                base = min(valid) if valid else math.nan
                pct = span / base if valid and base > 0 else math.nan
                summary.append(f"{backbone}\t{granularity}\tall\t{target:.2f}\tsize_span={span:.4f}\trel_span={pct:.2%}\tn_valid={len(valid)}")

    summary.append("\nP1/P2 preregistered checks")
    for backbone in BACKBONES:
        entity_subset = [
            row for row in rows_out
            if row["backbone"] == backbone and row["granularity"] == "entity" and row["domain"] == "all" and float(row["target"]) == 0.95
            and row["beta_label"] == "0.5" and row["status"] == "OK"
        ]
        sizes = [float(row["size"]) for row in entity_subset]
        family_span = max(sizes) - min(sizes) if sizes else math.nan
        family_rel = family_span / min(sizes) if sizes and min(sizes) > 0 else math.nan
        summary.append(f"P1 {backbone} entity@0.95 beta=0.5 family_span={family_span:.4f} rel={family_rel:.2%} {'PASS(<3%)' if family_rel < 0.03 else 'FAIL(>=3%)'}")
        seq_bad = [
            row for row in rows_out
            if row["backbone"] == backbone and row["granularity"] == "sequence" and row["domain"] == "all" and float(row["target"]) == 0.95
        ]
        nores = sum(1 for row in seq_bad if row["status"] == "NO_RESOLUTION")
        summary.append(f"P2 {backbone} sequence@0.95 NO_RESOLUTION cells={nores}/{len(seq_bad)}")

    write_csv(CACHE / "score_family.csv", rows_out)
    (CACHE / "score_family_summary.out").write_text("\n".join(summary) + "\n", encoding="utf-8")
    plot_grid(rows_out)
    print("\n".join(summary))


if __name__ == "__main__":
    main()
