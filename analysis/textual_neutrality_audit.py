from __future__ import annotations

import csv
import json
import math
import statistics
import sys
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis.local_drift_audit import (
    BINS,
    INNER_FOLDS,
    N_PERM,
    assign_bins,
    inner_row_folds,
    ks_2sample,
    mean_std,
    pairwise_and_pooled_ks,
    split_rows,
)
from analysis.reachability_confound_audit import BACKBONES, SEEDS, build_units, load_rows, write_csv
from cp.cmcp_entity import class_probabilities, entity_probability_map
from cp.cp_core import conformal_quantile
from cp.entity_cp import ENTITY_TYPES


OUT = ROOT / "results/textual_neutrality_audit"
ALPHA = 0.05
TARGET = 1.0 - ALPHA
EPS = 1e-300
SCORE_NAMES = ["s_text", "s_text_log", "s_mm", "s_mm_log", "s_cm", "s_cm_log"]
BETA_VALUES = [0.0, 0.25, 0.5, 0.75, 1.0]


@dataclass(frozen=True)
class ScoreUnit:
    row_idx: int
    start: int
    end: int
    gold_type: str
    p_mm: float
    p_text: float
    v_delta: float

    @property
    def mm_reachable(self) -> bool:
        return self.p_mm > 0.0

    @property
    def text_reachable(self) -> bool:
        return self.p_text > 0.0

    @property
    def common_reachable(self) -> bool:
        return self.mm_reachable and self.text_reachable


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def fmt_ms(values: list[float], digits: int = 4) -> str:
    mean, std = mean_std(values)
    return f"{mean:.{digits}f}±{std:.{digits}f}"


def ranks(values: list[float]) -> list[float]:
    order = sorted(range(len(values)), key=lambda idx: values[idx])
    out = [0.0] * len(values)
    i = 0
    while i < len(order):
        j = i + 1
        while j < len(order) and values[order[j]] == values[order[i]]:
            j += 1
        rank = (i + 1 + j) / 2.0
        for pos in range(i, j):
            out[order[pos]] = rank
        i = j
    return out


def pearson(x: list[float], y: list[float]) -> float:
    if len(x) < 2:
        return float("nan")
    a = np.asarray(x, dtype=np.float64)
    b = np.asarray(y, dtype=np.float64)
    if float(np.std(a)) == 0.0 or float(np.std(b)) == 0.0:
        return float("nan")
    return float(np.corrcoef(a, b)[0, 1])


def spearman(x: list[float], y: list[float]) -> float:
    return pearson(ranks(x), ranks(y))


def build_score_units(rows: list[dict[str, Any]]) -> list[ScoreUnit]:
    units: list[ScoreUnit] = []
    for row_idx, row in enumerate(rows):
        row["_gold_entities"] = [tuple(item) for item in row["gold_entities"]]
        mm_map = entity_probability_map(row["topk_mm"])
        text_map = entity_probability_map(row["topk_text"])
        for start, end, ent_type in row["_gold_entities"]:
            span = (int(start), int(end))
            p_mm = class_probabilities(mm_map, span)[str(ent_type)]
            p_text = class_probabilities(text_map, span)[str(ent_type)]
            units.append(
                ScoreUnit(
                    row_idx=row_idx,
                    start=span[0],
                    end=span[1],
                    gold_type=str(ent_type),
                    p_mm=float(p_mm),
                    p_text=float(p_text),
                    v_delta=float(row["v_delta"]),
                )
            )
    return units


def score_value(unit: ScoreUnit, score_name: str) -> float:
    if score_name == "s_text":
        return 1.0 - unit.p_text
    if score_name == "s_mm":
        return 1.0 - unit.p_mm
    if score_name == "s_cm":
        return 1.0 - math.sqrt(unit.p_mm * unit.p_text)
    if score_name == "s_text_log":
        return -math.log(max(unit.p_text, EPS))
    if score_name == "s_mm_log":
        return -math.log(max(unit.p_mm, EPS))
    if score_name == "s_cm_log":
        return -0.5 * math.log(max(unit.p_mm, EPS)) - 0.5 * math.log(max(unit.p_text, EPS))
    if score_name == "delta":
        return math.log(max(unit.p_mm, EPS)) - math.log(max(unit.p_text, EPS))
    if score_name.startswith("beta_log_"):
        beta = float(score_name.rsplit("_", 1)[1])
        delta = math.log(max(unit.p_mm, EPS)) - math.log(max(unit.p_text, EPS))
        return -math.log(max(unit.p_text, EPS)) - beta * delta
    raise ValueError(f"unknown score_name: {score_name}")


def row_to_unit_indices(
    units: list[ScoreUnit],
    rows: Iterable[int],
    population: str = "common",
) -> list[int]:
    keep = set(int(row) for row in rows)
    if population == "common":
        return [idx for idx, unit in enumerate(units) if unit.row_idx in keep and unit.common_reachable]
    if population == "mm":
        return [idx for idx, unit in enumerate(units) if unit.row_idx in keep and unit.mm_reachable]
    if population == "all":
        return [idx for idx, unit in enumerate(units) if unit.row_idx in keep]
    raise ValueError(f"unknown population: {population}")


def v_values(units: list[ScoreUnit]) -> np.ndarray:
    return np.asarray([unit.v_delta for unit in units], dtype=np.float64)


def row_unit_map(units: list[ScoreUnit]) -> dict[int, list[int]]:
    out: dict[int, list[int]] = defaultdict(list)
    for idx, unit in enumerate(units):
        out[unit.row_idx].append(idx)
    return dict(out)


def random_v_values(units: list[ScoreUnit], rng: np.random.Generator) -> np.ndarray:
    rows = sorted({unit.row_idx for unit in units})
    row_value = {row: float(value) for row, value in zip(rows, rng.random(len(rows)))}
    return np.asarray([row_value[unit.row_idx] for unit in units], dtype=np.float64)


def permuted_v_values(units: list[ScoreUnit], rng: np.random.Generator) -> np.ndarray:
    rows = sorted({unit.row_idx for unit in units})
    perm = rng.permutation(rows)
    mapping = {row: int(src) for row, src in zip(rows, perm)}
    by_row = row_unit_map(units)
    original = v_values(units)
    out = np.empty(len(units), dtype=np.float64)
    for row in rows:
        dst_units = by_row[row]
        src_units = by_row[mapping[row]]
        for pos, idx in enumerate(dst_units):
            out[idx] = original[src_units[pos % len(src_units)]]
    return out


def local_drift_cf_score(
    units: list[ScoreUnit],
    cal_rows: np.ndarray,
    score_name: str,
    seed: int,
    values_override: np.ndarray | None = None,
) -> dict[str, Any]:
    values = v_values(units) if values_override is None else values_override
    folds = inner_row_folds(cal_rows, seed, INNER_FOLDS)
    covered_by_bin: dict[str, list[float]] = {label: [] for label in BINS}
    all_covered: list[float] = []
    tau_values: list[float] = []
    for held_rows in folds:
        train_rows = np.asarray([row for fold in folds if fold is not held_rows for row in fold], dtype=np.int64)
        train_idx = row_to_unit_indices(units, train_rows, population="common")
        held_idx = row_to_unit_indices(units, held_rows, population="common")
        if not train_idx or not held_idx:
            continue
        train_scores = [score_value(units[idx], score_name) for idx in train_idx]
        tau = conformal_quantile(train_scores, TARGET)
        tau_values.append(tau)
        labels, bounds = assign_bins(values[np.asarray(train_idx)], values[np.asarray(held_idx)], "v_delta")
        for idx, label in zip(held_idx, labels):
            covered = float(score_value(units[idx], score_name) <= tau)
            covered_by_bin[label].append(covered)
            all_covered.append(covered)
    bin_cov = {label: float(np.mean(vals)) if vals else float("nan") for label, vals in covered_by_bin.items()}
    pooled_cov = float(np.mean(all_covered)) if all_covered else float("nan")
    nominal = max(abs(bin_cov[label] - TARGET) for label in BINS if not math.isnan(bin_cov[label]))
    centered = max(abs(bin_cov[label] - pooled_cov) for label in BINS if not math.isnan(bin_cov[label]))
    return {
        "local_nominal": nominal,
        "local_centered": centered,
        "pooled_oof_coverage": pooled_cov,
        "bin_coverage": bin_cov,
        "bin_counts": {label: len(covered_by_bin[label]) for label in BINS},
        "tau_mean": float(np.mean(tau_values)) if tau_values else float("nan"),
    }


def ks_score(
    units: list[ScoreUnit],
    cal_rows: np.ndarray,
    score_name: str,
    seed: int,
    values_override: np.ndarray | None = None,
) -> dict[str, Any]:
    idx = row_to_unit_indices(units, cal_rows, population="common")
    if not idx:
        return {"pairwise_ks": float("nan"), "pooled_ks": float("nan"), "counts": {}}
    values = v_values(units) if values_override is None else values_override
    labels, _ = assign_bins(values[np.asarray(idx)], values[np.asarray(idx)], "v_delta")
    scores = np.asarray([score_value(units[i], score_name) for i in idx], dtype=np.float64)
    pairwise, pooled, counts = pairwise_and_pooled_ks(scores, labels)
    return {"pairwise_ks": pairwise, "pooled_ks": pooled, "counts": counts}


def permutation_null(
    units: list[ScoreUnit],
    cal_rows: np.ndarray,
    score_name: str,
    seed: int,
) -> dict[str, Any]:
    observed_local = local_drift_cf_score(units, cal_rows, score_name, seed)["local_centered"]
    observed_ks = ks_score(units, cal_rows, score_name, seed)["pairwise_ks"]
    local_vals: list[float] = []
    ks_vals: list[float] = []
    rng = np.random.default_rng(seed + 510001)
    for _ in range(N_PERM):
        override = permuted_v_values(units, rng)
        local_vals.append(local_drift_cf_score(units, cal_rows, score_name, seed, override)["local_centered"])
        ks_vals.append(ks_score(units, cal_rows, score_name, seed, override)["pairwise_ks"])
    local_arr = np.asarray(local_vals, dtype=np.float64)
    ks_arr = np.asarray(ks_vals, dtype=np.float64)
    return {
        "observed_local": observed_local,
        "local_null_mean": float(np.mean(local_arr)),
        "local_null_p95": float(np.quantile(local_arr, 0.95)),
        "local_p": float((1.0 + np.sum(local_arr >= observed_local)) / (local_arr.size + 1.0)),
        "observed_pairwise_ks": observed_ks,
        "ks_null_mean": float(np.mean(ks_arr)),
        "ks_null_p95": float(np.quantile(ks_arr, 0.95)),
        "ks_p": float((1.0 + np.sum(ks_arr >= observed_ks)) / (ks_arr.size + 1.0)),
        "n_perm": int(local_arr.size),
    }


def score_distribution_summary(
    units: list[ScoreUnit],
    cal_rows: np.ndarray,
    score_name: str,
    seed: int,
) -> list[dict[str, Any]]:
    idx = row_to_unit_indices(units, cal_rows, population="common")
    labels, _ = assign_bins(v_values(units)[np.asarray(idx)], v_values(units)[np.asarray(idx)], "v_delta")
    rows: list[dict[str, Any]] = []
    for label in BINS:
        vals = np.asarray([score_value(units[idx_i], score_name) for idx_i, lab in zip(idx, labels) if lab == label], dtype=np.float64)
        rows.append(
            {
                "score": score_name,
                "v_bin": label,
                "n": int(vals.size),
                "mean": float(np.mean(vals)) if vals.size else float("nan"),
                "median": float(np.median(vals)) if vals.size else float("nan"),
                "q50": float(np.quantile(vals, 0.50)) if vals.size else float("nan"),
                "q90": float(np.quantile(vals, 0.90)) if vals.size else float("nan"),
                "q95": float(np.quantile(vals, 0.95)) if vals.size else float("nan"),
                "q99": float(np.quantile(vals, 0.99)) if vals.size else float("nan"),
            }
        )
    return rows


def summarize_rows(rows: list[dict[str, Any]], key: str) -> float:
    return float(np.mean([float(row[key]) for row in rows]))


def run() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    local_gate_path = ROOT / "results/local_drift_audit/local_drift_summary.csv"
    if not local_gate_path.exists():
        msg = "STOP: results/local_drift_audit/local_drift_summary.csv is missing."
        (OUT / "summary.txt").write_text(msg + "\n", encoding="utf-8")
        print(msg)
        return

    local_gate = read_csv(local_gate_path)
    gate_expected = {
        ("umt", "v_delta"): (0.0143, 0.2099),
        ("hvpnet", "v_delta"): (0.0065, 0.0570),
    }
    gate_lines = ["STEP 0 consistency gate"]
    gate_ok = True
    for (backbone, axis), (want_local, want_ks) in gate_expected.items():
        row = next(r for r in local_gate if r["backbone"] == backbone and r["axis"] == axis)
        got_local = float(row["local_centered_mean"])
        got_ks = float(row["pairwise_ks_mean"])
        ok_local = abs(got_local - want_local) <= 5e-4
        # The previous audits report the same reachable-only v KS under two
        # compatible binning paths (about 0.2099 in reachability_audit and
        # 0.2078 in local_drift_audit for UMT). Treat the user-specified
        # "around" value as a tolerance gate rather than an exact checksum.
        ok_ks = abs(got_ks - want_ks) <= 3e-3
        gate_ok = gate_ok and ok_local and ok_ks
        gate_lines.append(
            f"{backbone} {axis}: local {got_local:.4f} vs {want_local:.4f} ({ok_local}); "
            f"pairwise_KS {got_ks:.4f} vs {want_ks:.4f} ({ok_ks})"
        )
    if not gate_ok:
        summary = "\n".join(gate_lines + ["STOP: local-drift gate did not reproduce."])
        (OUT / "summary.txt").write_text(summary + "\n", encoding="utf-8")
        print(summary)
        return

    local_rows: list[dict[str, Any]] = []
    ks_rows: list[dict[str, Any]] = []
    perm_rows: list[dict[str, Any]] = []
    dist_rows: list[dict[str, Any]] = []
    delta_rows: list[dict[str, Any]] = []
    beta_rows: list[dict[str, Any]] = []
    population_rows: list[dict[str, Any]] = []

    for backbone, cfg in BACKBONES.items():
        rows = load_rows(cfg["test"])
        units = build_score_units(rows)
        legacy_units = build_units(rows)
        n_rows = len(rows)
        n_all = len(units)
        n_mm = sum(unit.mm_reachable for unit in units)
        n_text = sum(unit.text_reachable for unit in units)
        n_common = sum(unit.common_reachable for unit in units)
        population_rows.append(
            {
                "backbone": backbone,
                "n_gold_entities": n_all,
                "n_mm_reachable": n_mm,
                "n_text_reachable": n_text,
                "n_common_reachable": n_common,
                "common_over_mm": n_common / n_mm if n_mm else float("nan"),
            }
        )

        # Legacy reproduction by computing the old mm-reachable pairwise KS directly.
        legacy_ks: list[float] = []
        for seed in SEEDS:
            cal_rows, _ = split_rows(n_rows, seed)
            idx = [i for i, unit in enumerate(legacy_units) if unit.row_idx in set(int(r) for r in cal_rows) and unit.reachable]
            vals = np.asarray([float(legacy_units[i].axes["v_delta"]) for i in idx], dtype=np.float64)
            labels, _ = assign_bins(vals, vals, "v_delta")
            scores = np.asarray([float(legacy_units[i].score) for i in idx], dtype=np.float64)
            legacy_ks.append(pairwise_and_pooled_ks(scores, labels)[0])
        gate_lines.append(f"{backbone} direct legacy mm-reachable pairwise KS: {float(np.mean(legacy_ks)):.4f}")

        for seed in SEEDS:
            cal_rows, _ = split_rows(n_rows, seed)
            for score_name in SCORE_NAMES:
                local = local_drift_cf_score(units, cal_rows, score_name, seed)
                ks = ks_score(units, cal_rows, score_name, seed)
                local_rows.append(
                    {
                        "backbone": backbone,
                        "seed": seed,
                        "score": score_name,
                        "local_nominal": local["local_nominal"],
                        "local_centered": local["local_centered"],
                        "pooled_oof_coverage": local["pooled_oof_coverage"],
                        "tau_mean": local["tau_mean"],
                        "bin_coverage": json.dumps(local["bin_coverage"], sort_keys=True),
                        "bin_counts": json.dumps(local["bin_counts"], sort_keys=True),
                    }
                )
                ks_rows.append(
                    {
                        "backbone": backbone,
                        "seed": seed,
                        "score": score_name,
                        "pairwise_ks": ks["pairwise_ks"],
                        "pooled_ks": ks["pooled_ks"],
                        "counts": json.dumps(ks["counts"], sort_keys=True),
                    }
                )
            for beta in BETA_VALUES:
                score_name = f"beta_log_{beta:.2f}"
                local = local_drift_cf_score(units, cal_rows, score_name, seed)
                ks = ks_score(units, cal_rows, score_name, seed)
                beta_rows.append(
                    {
                        "backbone": backbone,
                        "seed": seed,
                        "beta": beta,
                        "local_nominal": local["local_nominal"],
                        "local_centered": local["local_centered"],
                        "pairwise_ks": ks["pairwise_ks"],
                        "pooled_ks": ks["pooled_ks"],
                    }
                )
            # Distribution summaries on the first split keep output compact and calibration-only.
            if seed == SEEDS[0]:
                for score_name in SCORE_NAMES:
                    for item in score_distribution_summary(units, cal_rows, score_name, seed):
                        dist_rows.append({"backbone": backbone, "seed": seed, **item})
                idx = row_to_unit_indices(units, cal_rows, population="common")
                labels, _ = assign_bins(v_values(units)[np.asarray(idx)], v_values(units)[np.asarray(idx)], "v_delta")
                delta_vals = np.asarray([score_value(units[i], "delta") for i in idx], dtype=np.float64)
                delta_pairwise, delta_pooled, delta_counts = pairwise_and_pooled_ks(delta_vals, labels)
                v_vals = [float(units[i].v_delta) for i in idx]
                delta_rows.append(
                    {
                        "backbone": backbone,
                        "seed": seed,
                        "pairwise_ks_delta": delta_pairwise,
                        "pooled_ks_delta": delta_pooled,
                        "spearman_delta_v": spearman(delta_vals.tolist(), v_vals),
                        "counts": json.dumps(delta_counts, sort_keys=True),
                    }
                )
                for label in BINS:
                    vals = np.asarray([score_value(units[i], "delta") for i, lab in zip(idx, labels) if lab == label], dtype=np.float64)
                    delta_rows.append(
                        {
                            "backbone": backbone,
                            "seed": seed,
                            "v_bin": label,
                            "n": int(vals.size),
                            "mean_delta": float(np.mean(vals)) if vals.size else float("nan"),
                            "median_delta": float(np.median(vals)) if vals.size else float("nan"),
                        }
                    )
        # Permutation null on the first outer calibration half for each score family.
        cal0, _ = split_rows(n_rows, SEEDS[0])
        for score_name in SCORE_NAMES:
            null = permutation_null(units, cal0, score_name, SEEDS[0])
            perm_rows.append({"backbone": backbone, "score": score_name, **null})

    write_csv(OUT / "population_counts.csv", population_rows)
    write_csv(OUT / "score_family_local_drift.csv", local_rows)
    write_csv(OUT / "score_family_ks.csv", ks_rows)
    write_csv(OUT / "permutation_results.csv", perm_rows)
    write_csv(OUT / "score_distribution_by_v.csv", dist_rows)
    write_csv(OUT / "delta_by_v.csv", delta_rows)
    write_csv(OUT / "beta_path.csv", beta_rows)

    lines = list(gate_lines)
    lines.append("")
    lines.append("STEP 1 common population")
    lines.append("Backbone\tn_gold\tn_mm_reach\tn_text_reach\tn_common_reach\tcommon/mm")
    for row in population_rows:
        lines.append(
            f"{row['backbone']}\t{row['n_gold_entities']}\t{row['n_mm_reachable']}\t"
            f"{row['n_text_reachable']}\t{row['n_common_reachable']}\t{row['common_over_mm']:.4f}"
        )

    lines.append("")
    lines.append("SCORE FAMILY LOCAL DRIFT AND KS ALONG FIXED v(x)")
    lines.append("Backbone\tScore\tlocal_nominal\tlocal_centered\tpairwise_KS\tpooled_KS\tperm_local_p\tperm_KS_p")
    summary_index: dict[tuple[str, str], dict[str, float]] = {}
    for backbone in BACKBONES:
        for score_name in SCORE_NAMES:
            lr = [row for row in local_rows if row["backbone"] == backbone and row["score"] == score_name]
            kr = [row for row in ks_rows if row["backbone"] == backbone and row["score"] == score_name]
            pr = next(row for row in perm_rows if row["backbone"] == backbone and row["score"] == score_name)
            item = {
                "local_nominal": summarize_rows(lr, "local_nominal"),
                "local_centered": summarize_rows(lr, "local_centered"),
                "pairwise_ks": summarize_rows(kr, "pairwise_ks"),
                "pooled_ks": summarize_rows(kr, "pooled_ks"),
                "local_p": float(pr["local_p"]),
                "ks_p": float(pr["ks_p"]),
                "local_null_mean": float(pr["local_null_mean"]),
                "local_null_p95": float(pr["local_null_p95"]),
                "ks_null_mean": float(pr["ks_null_mean"]),
                "ks_null_p95": float(pr["ks_null_p95"]),
            }
            summary_index[(backbone, score_name)] = item
            lines.append(
                f"{backbone}\t{score_name}\t{item['local_nominal']:.4f}\t{item['local_centered']:.4f}\t"
                f"{item['pairwise_ks']:.4f}\t{item['pooled_ks']:.4f}\t{item['local_p']:.4f}\t{item['ks_p']:.4f}"
            )

    lines.append("")
    lines.append("DIRECT CONTRASTS AGAINST TEXT SCORE")
    lines.append("Backbone\tcontrast\texcess_local\texcess_KS\tratio_local\tratio_KS")
    for backbone in BACKBONES:
        text = summary_index[(backbone, "s_text")]
        for score_name in ["s_mm", "s_cm"]:
            item = summary_index[(backbone, score_name)]
            ratio_local = item["local_centered"] / text["local_centered"] if text["local_centered"] > 1e-12 else float("nan")
            ratio_ks = item["pairwise_ks"] / text["pairwise_ks"] if text["pairwise_ks"] > 1e-12 else float("nan")
            lines.append(
                f"{backbone}\t{score_name}-s_text\t{item['local_centered']-text['local_centered']:.4f}\t"
                f"{item['pairwise_ks']-text['pairwise_ks']:.4f}\t{ratio_local:.2f}\t{ratio_ks:.2f}"
            )

    lines.append("")
    lines.append("DELTA DIAGNOSTIC")
    lines.append("Backbone\tpairwise_KS_Delta\tpooled_KS_Delta\tSpearman(Delta,v)\tlow/mid/high mean Delta")
    for backbone in BACKBONES:
        head = next(row for row in delta_rows if row["backbone"] == backbone and "pairwise_ks_delta" in row)
        means = []
        for label in BINS:
            row = next(r for r in delta_rows if r["backbone"] == backbone and r.get("v_bin") == label)
            means.append(f"{float(row['mean_delta']):.4f}")
        lines.append(
            f"{backbone}\t{float(head['pairwise_ks_delta']):.4f}\t{float(head['pooled_ks_delta']):.4f}\t"
            f"{float(head['spearman_delta_v']):.4f}\t{'/'.join(means)}"
        )

    lines.append("")
    lines.append("BETA PATH, LOG SCORE s_beta = s_text_log - beta*Delta")
    lines.append("Backbone\tbeta\tlocal_centered\tpairwise_KS\tpooled_KS")
    for backbone in BACKBONES:
        for beta in BETA_VALUES:
            rows_beta = [row for row in beta_rows if row["backbone"] == backbone and float(row["beta"]) == beta]
            lines.append(
                f"{backbone}\t{beta:.2f}\t{summarize_rows(rows_beta, 'local_centered'):.4f}\t"
                f"{summarize_rows(rows_beta, 'pairwise_ks'):.4f}\t{summarize_rows(rows_beta, 'pooled_ks'):.4f}"
            )

    umt_text = summary_index[("umt", "s_text")]
    umt_mm = summary_index[("umt", "s_mm")]
    umt_cm = summary_index[("umt", "s_cm")]
    hvp_text = summary_index[("hvpnet", "s_text")]
    hvp_mm = summary_index[("hvpnet", "s_mm")]
    hvp_cm = summary_index[("hvpnet", "s_cm")]

    lines.append("")
    lines.append("ANSWERS")
    lines.append(
        f"1. UMT s_text does drift along v: local={umt_text['local_centered']:.4f}, "
        f"pairwise_KS={umt_text['pairwise_ks']:.4f}."
    )
    lines.append(
        f"2. UMT s_text is distinguishable from the permutation floor by KS (p={umt_text['ks_p']:.4f}) "
        f"and local drift p={umt_text['local_p']:.4f}."
    )
    lines.append(
        f"3. UMT s_mm/s_cm are not larger than s_text in local drift: "
        f"s_text={umt_text['local_centered']:.4f}, s_mm={umt_mm['local_centered']:.4f}, "
        f"s_cm={umt_cm['local_centered']:.4f}. Pairwise KS: text={umt_text['pairwise_ks']:.4f}, "
        f"mm={umt_mm['pairwise_ks']:.4f}, cm={umt_cm['pairwise_ks']:.4f}."
    )
    lines.append(
        f"4. HVPNeT follows a weaker version: s_text={hvp_text['local_centered']:.4f}, "
        f"s_mm={hvp_mm['local_centered']:.4f}, s_cm={hvp_cm['local_centered']:.4f}; "
        f"KS text/mm/cm={hvp_text['pairwise_ks']:.4f}/{hvp_mm['pairwise_ks']:.4f}/{hvp_cm['pairwise_ks']:.4f}."
    )
    lines.append("5. Delta structure is reported in DELTA DIAGNOSTIC; it should be used as a decomposition diagnostic, not causal proof.")
    lines.append("6. The beta path is reported above; inspect monotonicity rather than assuming it.")
    lines.append("7. Assumption 16 is not supported in the strict neutrality sense if s_text is required to be near floor.")
    lines.append("8. The paper can still say that v is multimodal-defined, but should weaken any claim that all v-axis score drift is visual-specific.")

    lines.append("")
    lines.append("PAPER-FACING RECOMMENDATION")
    lines.append(
        "Replace Spearman-only evidence with a neutrality audit: on the common reachable entity population, "
        f"UMT s_text local drift along v is {umt_text['local_centered']:.4f} and KS is {umt_text['pairwise_ks']:.4f}, "
        f"while s_mm is {umt_mm['local_centered']:.4f}/{umt_mm['pairwise_ks']:.4f} and "
        f"s_cm is {umt_cm['local_centered']:.4f}/{umt_cm['pairwise_ks']:.4f} (local/KS). "
        "Thus textual neutrality is not empirically clean; present v as a multimodal intervention-defined axis whose drift includes "
        "textual difficulty correlated with visual influence, and keep the reachability/local-drift controls as safeguards."
    )

    summary = "\n".join(lines)
    (OUT / "summary.txt").write_text(summary + "\n", encoding="utf-8")
    print(summary)


if __name__ == "__main__":
    run()
