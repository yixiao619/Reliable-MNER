from __future__ import annotations

import csv
import json
import math
import os
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np

try:
    from cp.cp_core import conformal_quantile
    from cp.entities import extract_entities
except ModuleNotFoundError:
    from cp_core import conformal_quantile
    from entities import extract_entities


ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "cache"
FIGS = ROOT / "figs"
MPLCONFIG = ROOT / "data/.mplconfig"

BACKBONES = {
    "hvpnet": CACHE / "hvpnet_t15_test.jsonl",
    "umt": CACHE / "umt_t15_test.jsonl",
}
TARGETS = [0.90, 0.95]
DOMAINS = ["all", "high_v", "low_v"]
GRANULARITIES = ["entity", "sequence"]
RETENTION_POINTS = [1.0, 0.9, 0.8, 0.7, 0.5]
SELECTORS = [
    "S1_cp_size",
    "S1b_cp_slack",
    "S1_cp_size_msp_tie",
    "S2_msp",
    "S3_entropy",
    "S4_v_delta",
    "S5_random",
]
MAIN_SELECTORS = ["S1_cp_size", "S1b_cp_slack", "S2_msp", "S3_entropy", "S4_v_delta", "S5_random"]
ENTITY_TYPES = ["PER", "LOC", "ORG", "MISC"]
BOOTSTRAPS = 1000
BOOT_SEED = 20260716


@dataclass
class RowData:
    idx: int
    row_id: str
    v_delta: float
    gold_seq: tuple[str, ...]
    top1_seq: tuple[str, ...]
    gold_entities: set[tuple[int, int, str]]
    top1_entities: set[tuple[int, int, str]]
    topk_mm: list[dict[str, Any]]


@dataclass
class Unit:
    row_idx: int
    correct: bool
    pred_entity: tuple[int, int, str] | None
    cp_size: float
    cp_margin: float
    msp_score: float
    entropy_score: float
    v_score: float
    random_score: float
    seq_cp_size: float = 0.0


def load_rows(path: Path) -> list[RowData]:
    out: list[RowData] = []
    with path.open("r", encoding="utf-8") as handle:
        for idx, line in enumerate(handle):
            raw = json.loads(line)
            top1_seq = tuple(raw["topk_mm"][0]["seq"])
            gold_seq = tuple(raw["gold"])
            out.append(
                RowData(
                    idx=idx,
                    row_id=str(raw["id"]),
                    v_delta=float(raw["v_delta"]),
                    gold_seq=gold_seq,
                    top1_seq=top1_seq,
                    gold_entities=set(tuple(item) for item in raw["gold_entities"]),
                    top1_entities=set(extract_entities(list(top1_seq))),
                    topk_mm=raw["topk_mm"],
                )
            )
    return out


def domain_indices(rows: list[RowData]) -> dict[str, np.ndarray]:
    values = np.array([row.v_delta for row in rows], dtype=np.float64)
    lo = float(np.quantile(values, 1.0 / 3.0))
    hi = float(np.quantile(values, 2.0 / 3.0))
    return {
        "all": np.arange(len(rows), dtype=np.int64),
        "high_v": np.flatnonzero(values >= hi),
        "low_v": np.flatnonzero(values <= lo),
        "_bounds": np.array([lo, hi], dtype=np.float64),
    }


def entity_probability_map(topk: list[dict[str, Any]]) -> dict[tuple[int, int, str], float]:
    probs: dict[tuple[int, int, str], float] = defaultdict(float)
    for item in topk:
        p = float(item["p"])
        for ent in set(extract_entities(item["seq"])):
            probs[ent] += p
    return dict(probs)


def class_probs(ent_probs: dict[tuple[int, int, str], float], span: tuple[int, int]) -> dict[str, float]:
    return {label: float(ent_probs.get((span[0], span[1], label), 0.0)) for label in ENTITY_TYPES}


def entropy_from_probs(values: list[float]) -> float:
    arr = np.array(values, dtype=np.float64)
    total = float(arr.sum())
    if total <= 0.0:
        return math.log(len(values))
    p = arr / total
    p = p[p > 0.0]
    return float(-np.sum(p * np.log(p)))


def sequence_entropy(topk: list[dict[str, Any]]) -> float:
    probs = np.array([float(item["p"]) for item in topk], dtype=np.float64)
    probs = probs[probs > 0.0]
    return float(-np.sum(probs * np.log(probs)))


def entity_thresholds(rows: list[RowData], idxs: np.ndarray, target: float) -> dict[str, float]:
    scores: dict[str, list[float]] = {label: [] for label in ENTITY_TYPES}
    ent_prob_cache = {row.idx: entity_probability_map(row.topk_mm) for row in rows if row.idx in set(int(i) for i in idxs)}
    for idx in idxs:
        row = rows[int(idx)]
        ent_probs = ent_prob_cache[row.idx]
        for start, end, label in row.gold_entities:
            probs = class_probs(ent_probs, (start, end))
            scores[label].append(1.0 - probs[label])
    return {label: conformal_quantile(scores[label], target) if scores[label] else math.inf for label in ENTITY_TYPES}


def sequence_tau(rows: list[RowData], idxs: np.ndarray, target: float) -> float:
    scores = []
    for idx in idxs:
        row = rows[int(idx)]
        gold_rank = next((rank for rank, item in enumerate(row.topk_mm, start=1) if tuple(item["seq"]) == row.gold_seq), -1)
        scores.append(1.0 if gold_rank <= 0 else 1.0 - float(row.topk_mm[gold_rank - 1]["p"]))
    return conformal_quantile(scores, target)


def build_entity_units(rows: list[RowData], idxs: np.ndarray, target: float) -> tuple[list[Unit], dict[str, Any]]:
    thresholds = entity_thresholds(rows, idxs, target)
    rng = np.random.default_rng(BOOT_SEED)
    units: list[Unit] = []
    cp_sizes: list[int] = []
    for idx in idxs:
        row = rows[int(idx)]
        ent_probs = entity_probability_map(row.topk_mm)
        for pred in sorted(row.top1_entities):
            start, end, pred_type = pred
            probs = class_probs(ent_probs, (start, end))
            pred_prob = probs[pred_type]
            cp_set = {
                label
                for label in ENTITY_TYPES
                if probs[label] > 0.0 and 1.0 - probs[label] <= thresholds[label]
            }
            cp_size = len(cp_set)
            cp_sizes.append(cp_size)
            units.append(
                Unit(
                    row_idx=row.idx,
                    correct=pred in row.gold_entities,
                    pred_entity=pred,
                    cp_size=float(cp_size),
                    cp_margin=float(thresholds[pred_type] - (1.0 - pred_prob)),
                    msp_score=float(1.0 - pred_prob),
                    entropy_score=entropy_from_probs([probs[label] for label in ENTITY_TYPES]),
                    v_score=float(-row.v_delta),
                    random_score=float(rng.random()),
                )
            )
    meta = {"thresholds": thresholds, "cp_size_levels": sorted(set(cp_sizes)), "n_pred_units": len(units)}
    return units, meta


def build_sequence_units(rows: list[RowData], idxs: np.ndarray, target: float) -> tuple[list[Unit], dict[str, Any]]:
    tau = sequence_tau(rows, idxs, target)
    rng = np.random.default_rng(BOOT_SEED + 1)
    units: list[Unit] = []
    sizes = []
    for idx in idxs:
        row = rows[int(idx)]
        probs = [float(item["p"]) for item in row.topk_mm]
        cp_size = sum((1.0 - p) <= tau for p in probs)
        sizes.append(cp_size)
        top1_p = probs[0]
        units.append(
            Unit(
                row_idx=row.idx,
                correct=row.top1_seq == row.gold_seq,
                pred_entity=None,
                cp_size=float(cp_size),
                cp_margin=float(tau - (1.0 - top1_p)),
                msp_score=float(1.0 - top1_p),
                entropy_score=sequence_entropy(row.topk_mm),
                v_score=float(-row.v_delta),
                random_score=float(rng.random()),
                seq_cp_size=float(cp_size),
            )
        )
    return units, {"tau": tau, "cp_size_levels": sorted(set(sizes)), "n_pred_units": len(units)}


def baseline_f1(rows: list[RowData], idxs: np.ndarray) -> dict[str, float]:
    tp = fp = fn = 0
    for idx in idxs:
        row = rows[int(idx)]
        pred = row.top1_entities
        gold = row.gold_entities
        tp += len(pred & gold)
        fp += len(pred - gold)
        fn += len(gold - pred)
    return prf(tp, fp, fn)


def prf(tp: int, fp: int, fn: int) -> dict[str, float]:
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2.0 * p * r / (p + r) if p + r else 0.0
    return {"precision": p, "recall": r, "f1": f1, "tp": tp, "fp": fp, "fn": fn}


def selector_key(unit: Unit, selector: str) -> tuple[float, ...]:
    if selector == "S1_cp_size":
        return (unit.cp_size, -unit.cp_margin)
    if selector == "S1b_cp_slack":
        # Larger slack tau - s_top1 means the top prediction is deeper inside
        # the conformal acceptance region, hence less uncertain.
        return (-unit.cp_margin,)
    if selector == "S1_cp_size_msp_tie":
        return (unit.cp_size, unit.msp_score)
    if selector == "S2_msp":
        return (unit.msp_score,)
    if selector == "S3_entropy":
        return (unit.entropy_score,)
    if selector == "S4_v_delta":
        return (unit.v_score,)
    if selector == "S5_random":
        return (unit.random_score,)
    raise ValueError(f"unknown selector {selector}")


def is_degenerate(units: list[Unit], selector: str) -> bool:
    if not units:
        return True
    if selector.startswith("S1_cp_size"):
        vals = [unit.cp_size for unit in units]
    elif selector == "S1b_cp_slack":
        vals = [unit.cp_margin for unit in units]
    elif selector == "S2_msp":
        vals = [unit.msp_score for unit in units]
    elif selector == "S3_entropy":
        vals = [unit.entropy_score for unit in units]
    elif selector == "S4_v_delta":
        vals = [unit.v_score for unit in units]
    else:
        vals = [unit.random_score for unit in units]
    return (max(vals) - min(vals)) < 1e-9 or len(set(vals)) == 1


def retained_indices(units: list[Unit], selector: str, retention: float) -> list[int]:
    n_keep = int(math.ceil(len(units) * retention))
    order = sorted(range(len(units)), key=lambda idx: selector_key(units[idx], selector))
    return order[:n_keep]


def risk_r1(units: list[Unit], kept: list[int]) -> float:
    if not kept:
        return float("nan")
    return float(np.mean([0.0 if units[idx].correct else 1.0 for idx in kept]))


def deployment_f1(rows: list[RowData], idxs: np.ndarray, units: list[Unit], kept: list[int], granularity: str) -> dict[str, float]:
    domain_set = set(int(i) for i in idxs)
    if granularity == "entity":
        pred_by_row: dict[int, set[tuple[int, int, str]]] = defaultdict(set)
        for unit_idx in kept:
            unit = units[unit_idx]
            if unit.pred_entity is not None:
                pred_by_row[unit.row_idx].add(unit.pred_entity)
    else:
        kept_rows = {units[unit_idx].row_idx for unit_idx in kept}
        pred_by_row = {
            row.idx: set(row.top1_entities) if row.idx in kept_rows else set()
            for row in rows
            if row.idx in domain_set
        }

    tp = fp = fn = 0
    for idx in domain_set:
        row = rows[idx]
        pred = pred_by_row.get(idx, set())
        gold = row.gold_entities
        tp += len(pred & gold)
        fp += len(pred - gold)
        fn += len(gold - pred)
    return prf(tp, fp, fn)


def aurc_from_units(units: list[Unit], selector: str) -> float:
    if not units:
        return float("nan")
    order = sorted(range(len(units)), key=lambda idx: selector_key(units[idx], selector))
    errors = np.array([0.0 if units[idx].correct else 1.0 for idx in order], dtype=np.float64)
    cum_risk = np.cumsum(errors) / np.arange(1, len(errors) + 1)
    return float(np.mean(cum_risk))


def bootstrap_aurc_diff(units: list[Unit], selector_a: str, selector_b: str) -> tuple[float, float]:
    rng = np.random.default_rng(BOOT_SEED + 2)
    diffs = []
    n = len(units)
    for _ in range(BOOTSTRAPS):
        idxs = rng.integers(0, n, size=n)
        boot = [units[int(idx)] for idx in idxs]
        diffs.append(aurc_from_units(boot, selector_a) - aurc_from_units(boot, selector_b))
    return float(np.quantile(diffs, 0.025)), float(np.quantile(diffs, 0.975))


def curve_rows_for(
    backbone: str,
    granularity: str,
    domain: str,
    target: float,
    rows: list[RowData],
    idxs: np.ndarray,
    units: list[Unit],
    baseline: dict[str, float],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[str]]:
    risk_rows: list[dict[str, Any]] = []
    aurc_rows: list[dict[str, Any]] = []
    degenerates: list[str] = []
    for selector in SELECTORS:
        deg = is_degenerate(units, selector)
        if deg:
            degenerates.append(f"{backbone}/{granularity}/{domain}/target={target}/{selector}")
        aurc = float("nan") if deg else aurc_from_units(units, selector)
        ci_low = ci_high = float("nan")
        if selector in {"S1_cp_size", "S1b_cp_slack"} and not deg and not is_degenerate(units, "S2_msp"):
            ci_low, ci_high = bootstrap_aurc_diff(units, selector, "S2_msp")
        aurc_rows.append(
            {
                "backbone": backbone,
                "granularity": granularity,
                "domain": domain,
                "target": target,
                "selector": selector,
                "aurc": aurc,
                "degenerate": deg,
                "s1_minus_s2_ci_low": ci_low,
                "s1_minus_s2_ci_high": ci_high,
                "n_units": len(units),
            }
        )
        for retention in RETENTION_POINTS:
            kept = retained_indices(units, selector, retention)
            r1 = risk_r1(units, kept)
            f1 = deployment_f1(rows, idxs, units, kept, granularity)
            if abs(retention - 1.0) < 1e-12 and granularity == "entity":
                if abs(f1["f1"] - baseline["f1"]) > 1e-12:
                    raise RuntimeError(
                        f"F1 known-answer failed for {backbone}/{domain}: {f1['f1']} vs {baseline['f1']}"
                    )
            risk_rows.append(
                {
                    "backbone": backbone,
                    "granularity": granularity,
                    "domain": domain,
                    "target": target,
                    "selector": selector,
                    "retention": retention,
                    "r1_error": r1,
                    "precision": f1["precision"],
                    "recall": f1["recall"],
                    "f1": f1["f1"],
                    "degenerate": deg,
                    "n_units": len(units),
                }
            )
    return risk_rows, aurc_rows, degenerates


def singleton_error(units: list[Unit]) -> dict[str, float]:
    one = [unit for unit in units if int(unit.cp_size) == 1]
    if not one:
        return {"n": 0, "error": float("nan")}
    return {"n": len(one), "error": float(np.mean([0.0 if unit.correct else 1.0 for unit in one]))}


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    fieldnames = list(rows[0].keys()) if rows else []
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def plot_outputs(risk_rows: list[dict[str, Any]], aurc_rows: list[dict[str, Any]]) -> None:
    os.environ.setdefault("MPLCONFIGDIR", str(MPLCONFIG))
    MPLCONFIG.mkdir(parents=True, exist_ok=True)
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 2, figsize=(11, 8), sharex=True)
    for r, backbone in enumerate(BACKBONES):
        for c, granularity in enumerate(["entity", "sequence"]):
            ax = axes[r, c]
            for selector in MAIN_SELECTORS:
                rows = [
                    row
                    for row in risk_rows
                    if row["backbone"] == backbone
                    and row["granularity"] == granularity
                    and row["domain"] == "all"
                    and abs(float(row["target"]) - 0.95) < 1e-9
                    and row["selector"] == selector
                ]
                rows.sort(key=lambda row: float(row["retention"]), reverse=True)
                ax.plot([row["retention"] for row in rows], [row["r1_error"] for row in rows], marker="o", label=selector)
            ax.set_title(f"{backbone} {granularity} all target=0.95")
            ax.set_xlabel("retention")
            ax.set_ylabel("R1 selective error")
            ax.invert_xaxis()
            ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(FIGS / "risk_coverage.pdf")
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
    for ax, backbone in zip(axes, BACKBONES):
        vals = [
            row
            for row in aurc_rows
            if row["backbone"] == backbone
            and row["granularity"] == "entity"
            and row["domain"] == "all"
            and abs(float(row["target"]) - 0.95) < 1e-9
            and row["selector"] in MAIN_SELECTORS
        ]
        ax.bar([row["selector"] for row in vals], [row["aurc"] for row in vals])
        ax.set_title(f"{backbone} entity all target=0.95")
        ax.tick_params(axis="x", rotation=45)
        ax.set_ylabel("AURC")
    fig.tight_layout()
    fig.savefig(FIGS / "aurc_bar.pdf")
    plt.close(fig)


def summarize(
    baselines: dict[str, dict[str, dict[str, float]]],
    aurc_rows: list[dict[str, Any]],
    singleton_rows: list[dict[str, Any]],
    degenerates: list[str],
) -> str:
    lines = ["Risk-coverage summary", ""]
    lines.append("Baseline top-1 F1 known-answer")
    for backbone, domains in baselines.items():
        for domain, vals in domains.items():
            lines.append(
                f"  {backbone} {domain}: P={vals['precision']:.4f} R={vals['recall']:.4f} F1={vals['f1']:.4f}"
            )
    lines.append("")
    lines.append("AURC entity/all")
    for backbone in BACKBONES:
        for target in TARGETS:
            vals = [
                row
                for row in aurc_rows
                if row["backbone"] == backbone
                and row["granularity"] == "entity"
                and row["domain"] == "all"
                and abs(float(row["target"]) - target) < 1e-9
                and row["selector"] in MAIN_SELECTORS
            ]
            parts = [
                f"{row['selector']}={'DEG' if row['degenerate'] else format(float(row['aurc']), '.4f')}"
                for row in vals
            ]
            lines.append(f"  {backbone} target={target}: " + ", ".join(parts))
    lines.append("")
    h1_cases = []
    for row in aurc_rows:
        if row["selector"] != "S1_cp_size" or row["degenerate"]:
            continue
        peer = next(
            (
                other
                for other in aurc_rows
                if other["backbone"] == row["backbone"]
                and other["granularity"] == row["granularity"]
                and other["domain"] == row["domain"]
                and other["target"] == row["target"]
                and other["selector"] == "S2_msp"
            ),
            None,
        )
        if peer is not None and not peer["degenerate"]:
            h1_cases.append(float(row["aurc"]) < float(peer["aurc"]))
    lines.append(f"H1 AURC(S1)<AURC(S2): {sum(h1_cases)}/{len(h1_cases)} cases hit")

    slack_cases = []
    for row in aurc_rows:
        if row["selector"] != "S1b_cp_slack" or row["degenerate"]:
            continue
        peer = next(
            (
                other
                for other in aurc_rows
                if other["backbone"] == row["backbone"]
                and other["granularity"] == row["granularity"]
                and other["domain"] == row["domain"]
                and other["target"] == row["target"]
                and other["selector"] == "S2_msp"
            ),
            None,
        )
        if peer is not None and not peer["degenerate"]:
            slack_cases.append(float(row["aurc"]) <= float(peer["aurc"]))
    lines.append(f"H1b AURC(CP slack)<=AURC(MSP): {sum(slack_cases)}/{len(slack_cases)} cases hit")

    def s4_improvement(backbone: str) -> list[float]:
        out = []
        for row in aurc_rows:
            if row["backbone"] == backbone or row["selector"] != "S4_v_delta" or row["degenerate"]:
                if not (row["backbone"] == backbone and row["selector"] == "S4_v_delta" and not row["degenerate"]):
                    continue
            peer = next(
                (
                    other
                    for other in aurc_rows
                    if other["backbone"] == row["backbone"]
                    and other["granularity"] == row["granularity"]
                    and other["domain"] == row["domain"]
                    and other["target"] == row["target"]
                    and other["selector"] == "S5_random"
                ),
                None,
            )
            if peer is not None and not peer["degenerate"]:
                out.append(float(peer["aurc"]) - float(row["aurc"]))
        return out

    hvp_imp = s4_improvement("hvpnet")
    umt_imp = s4_improvement("umt")
    hvp_mean = float(np.mean(hvp_imp)) if hvp_imp else float("nan")
    umt_mean = float(np.mean(umt_imp)) if umt_imp else float("nan")
    lines.append(f"H2 S4 improvement over random: HVPNeT={hvp_mean:.4f}, UMT={umt_mean:.4f}, hit={umt_mean > hvp_mean}")
    lines.append("")
    lines.append("S1 tie-break sensitivity: AURC(S1 margin tie) - AURC(S1 MSP tie)")
    for backbone in BACKBONES:
        diffs = []
        for row in aurc_rows:
            if row["backbone"] != backbone or row["selector"] != "S1_cp_size" or row["degenerate"]:
                continue
            peer = next(
                (
                    other
                    for other in aurc_rows
                    if other["backbone"] == row["backbone"]
                    and other["granularity"] == row["granularity"]
                    and other["domain"] == row["domain"]
                    and other["target"] == row["target"]
                    and other["selector"] == "S1_cp_size_msp_tie"
                ),
                None,
            )
            if peer is not None and not peer["degenerate"]:
                diffs.append(float(row["aurc"]) - float(peer["aurc"]))
        lines.append(f"  {backbone}: mean={float(np.mean(diffs)) if diffs else float('nan'):.6f} max_abs={max([abs(x) for x in diffs], default=float('nan')):.6f}")
    lines.append("")
    lines.append("|C|=1 empirical error")
    for row in singleton_rows:
        lines.append(
            f"  {row['backbone']} {row['granularity']} {row['domain']} target={row['target']}: n={row['n']} error={row['error']}"
        )
    lines.append("")
    lines.append("DEGENERATE cells")
    lines.extend(f"  {item}" for item in degenerates)
    return "\n".join(lines) + "\n"


def run() -> None:
    all_risk_rows: list[dict[str, Any]] = []
    all_aurc_rows: list[dict[str, Any]] = []
    singleton_rows: list[dict[str, Any]] = []
    degenerates: list[str] = []
    baselines: dict[str, dict[str, dict[str, float]]] = {}

    for backbone, path in BACKBONES.items():
        print(f"loading {path}", flush=True)
        rows = load_rows(path)
        domains = domain_indices(rows)
        baselines[backbone] = {}
        for domain in DOMAINS:
            idxs = domains[domain]
            baselines[backbone][domain] = baseline_f1(rows, idxs)
        for granularity in GRANULARITIES:
            for domain in DOMAINS:
                idxs = domains[domain]
                for target in TARGETS:
                    print(f"build {backbone} {granularity} {domain} target={target}", flush=True)
                    if granularity == "entity":
                        units, meta = build_entity_units(rows, idxs, target)
                    else:
                        units, meta = build_sequence_units(rows, idxs, target)
                    if granularity == "entity":
                        se = singleton_error(units)
                        singleton_rows.append(
                            {
                                "backbone": backbone,
                                "granularity": granularity,
                                "domain": domain,
                                "target": target,
                                "n": se["n"],
                                "error": se["error"],
                            }
                        )
                    risk_rows, aurc_rows, deg = curve_rows_for(
                        backbone,
                        granularity,
                        domain,
                        target,
                        rows,
                        idxs,
                        units,
                        baselines[backbone][domain],
                    )
                    all_risk_rows.extend(risk_rows)
                    all_aurc_rows.extend(aurc_rows)
                    degenerates.extend(deg)
                    print(f"  units={len(units)} cp_size_levels={meta['cp_size_levels']}", flush=True)

    write_csv(CACHE / "risk_coverage.csv", all_risk_rows)
    write_csv(CACHE / "risk_coverage_aurc.csv", all_aurc_rows)
    plot_outputs(all_risk_rows, all_aurc_rows)
    summary = summarize(baselines, all_aurc_rows, singleton_rows, degenerates)
    (CACHE / "risk_coverage_summary.out").write_text(summary, encoding="utf-8")
    print(summary)


if __name__ == "__main__":
    run()
