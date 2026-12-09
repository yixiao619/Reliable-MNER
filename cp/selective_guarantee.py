from __future__ import annotations

import csv
import json
import math
import os
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np

try:
    from cp.cp_core import conformal_quantile
    from cp.entities import extract_entities
except ModuleNotFoundError:
    from cp_core import conformal_quantile
    from entities import extract_entities


ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "cache"
BACKBONES = {
    "hvpnet": CACHE / "hvpnet_t15_test.jsonl",
    "umt": CACHE / "umt_t15_test.jsonl",
}
TARGETS = [0.90, 0.95]
DOMAINS = ["all", "high_v", "low_v"]
GRANULARITIES = ["entity", "sequence"]
ENTITY_TYPES = ["PER", "LOC", "ORG", "MISC"]
SEEDS = [20260701 + idx for idx in range(20)]
BOOTSTRAPS = 1000
FIGS = ROOT / "figs"
MPLCONFIG = ROOT / "data/.mplconfig"


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle]


def prepare_rows(rows: list[dict[str, Any]]) -> None:
    for row in rows:
        row["_ent_probs"] = entity_probability_map(row["topk_mm"])
        row["_gold_set"] = set(tuple(item) for item in row["gold_entities"])
        row["_top1_set"] = set(extract_entities(row["topk_mm"][0]["seq"]))


def domain_indices(rows: list[dict[str, Any]]) -> dict[str, np.ndarray]:
    values = np.array([float(row["v_delta"]) for row in rows], dtype=np.float64)
    lo = float(np.quantile(values, 1.0 / 3.0))
    hi = float(np.quantile(values, 2.0 / 3.0))
    return {
        "all": np.arange(len(rows), dtype=np.int64),
        "high_v": np.flatnonzero(values >= hi),
        "low_v": np.flatnonzero(values <= lo),
    }


def entity_probability_map(topk: list[dict[str, Any]]) -> dict[tuple[int, int, str], float]:
    probs: dict[tuple[int, int, str], float] = defaultdict(float)
    for item in topk:
        p = float(item["p"])
        for entity in set(extract_entities(item["seq"])):
            probs[entity] += p
    return dict(probs)


def class_probs(ent_probs: dict[tuple[int, int, str], float], start: int, end: int) -> dict[str, float]:
    return {label: float(ent_probs.get((start, end, label), 0.0)) for label in ENTITY_TYPES}


def thresholds_for(rows: list[dict[str, Any]], idxs: np.ndarray, target: float) -> dict[str, float]:
    scores = {label: [] for label in ENTITY_TYPES}
    for idx in idxs:
        row = rows[int(idx)]
        ent_probs = row["_ent_probs"]
        for start, end, label in [tuple(item) for item in row["gold_entities"]]:
            probs = class_probs(ent_probs, start, end)
            scores[label].append(1.0 - probs[label])
    return {
        label: conformal_quantile(scores[label], target) if scores[label] else math.inf
        for label in ENTITY_TYPES
    }


def thresholds_for_subset(rows: list[dict[str, Any]], units: list[dict[str, Any]], target: float) -> dict[str, float]:
    scores = {label: [] for label in ENTITY_TYPES}
    for unit in units:
        if unit["unit"] != "gold_entity":
            continue
        probs = unit["probs"]
        label = unit["label"]
        scores[label].append(1.0 - probs[label])
    return {label: conformal_quantile(scores[label], target) if scores[label] else math.inf for label in ENTITY_TYPES}


def cp_size_for_span(ent_probs: dict[tuple[int, int, str], float], start: int, end: int, tau: dict[str, float]) -> int:
    probs = class_probs(ent_probs, start, end)
    return sum(1 for label in ENTITY_TYPES if probs[label] > 0.0 and 1.0 - probs[label] <= tau[label])


def pred_set(probs: dict[str, float], tau: dict[str, float]) -> set[str]:
    return {label for label in ENTITY_TYPES if probs[label] > 0.0 and 1.0 - probs[label] <= tau[label]}


def make_units(rows: list[dict[str, Any]], idxs: np.ndarray, unit_kind: str) -> list[dict[str, Any]]:
    out = []
    for idx in idxs:
        row = rows[int(idx)]
        ent_probs = row["_ent_probs"]
        gold_set = row["_gold_set"]
        top1_set = row["_top1_set"]
        if unit_kind == "gold_entity":
            source = gold_set
        elif unit_kind == "top1_pred_entity":
            source = top1_set
        else:
            raise ValueError(unit_kind)
        for start, end, label in source:
            probs = class_probs(ent_probs, start, end)
            out.append(
                {
                    "row_idx": int(idx),
                    "unit": unit_kind,
                    "start": start,
                    "end": end,
                    "label": label,
                    "probs": probs,
                    "v_delta": float(row["v_delta"]),
                    "msp_axis": 1.0 - max(probs.values()) if probs else 1.0,
                    "top1_correct": (start, end, label) in gold_set,
                }
            )
    return out


def bin_edges(values: list[float], n_bins: int = 5) -> list[float]:
    if not values:
        return []
    return [float(np.quantile(values, q / n_bins)) for q in range(1, n_bins)]


def assign_bin(value: float, edges: list[float]) -> int:
    return int(np.searchsorted(np.array(edges, dtype=np.float64), value, side="right"))


def merge_small_bins(cal_units: list[dict[str, Any]], axis: str, edges: list[float], min_n: int = 50) -> tuple[dict[int, int], list[str]]:
    raw_counts = Counter(assign_bin(unit[axis], edges) for unit in cal_units)
    mapping = {idx: idx for idx in range(len(edges) + 1)}
    notes = []
    # Deterministic adjacent merge for thin bins.
    for idx in range(len(edges) + 1):
        if raw_counts[idx] >= min_n:
            continue
        target = idx - 1 if idx > 0 else idx + 1
        mapping[idx] = mapping.get(target, target)
        notes.append(f"bin {idx} n={raw_counts[idx]} merged_into {mapping[idx]}")
    return mapping, notes


def evaluate_accept(units: list[dict[str, Any]], tau: dict[str, float]) -> dict[str, Any]:
    accepted = []
    for unit in units:
        cset = pred_set(unit["probs"], tau)
        if len(cset) == 1:
            accepted.append((unit, cset))
    if not units:
        return {"accept_rate": 0.0, "err_A": math.nan, "cover_A": math.nan, "n": 0, "n_accept": 0}
    if not accepted:
        return {"accept_rate": 0.0, "err_A": math.nan, "cover_A": math.nan, "n": len(units), "n_accept": 0}
    if units[0]["unit"] == "gold_entity":
        cover = [unit["label"] in cset for unit, cset in accepted]
        err = [not ok for ok in cover]
    else:
        err = [not unit["top1_correct"] for unit, _ in accepted]
        cover = [unit["label"] in cset for unit, cset in accepted]
    return {
        "accept_rate": len(accepted) / len(units),
        "err_A": float(np.mean(err)),
        "cover_A": float(np.mean(cover)),
        "n": len(units),
        "n_accept": len(accepted),
    }


def bootstrap_ci(values: list[bool]) -> tuple[float, float]:
    if len(values) < 1:
        return math.nan, math.nan
    rng = np.random.default_rng(20260716)
    arr = np.array(values, dtype=np.float64)
    stats = [float(np.mean(arr[rng.integers(0, len(arr), size=len(arr))])) for _ in range(BOOTSTRAPS)]
    return float(np.quantile(stats, 0.025)), float(np.quantile(stats, 0.975))


def evaluate_accept_with_ci(units: list[dict[str, Any]], tau: dict[str, float]) -> dict[str, Any]:
    accepted = []
    for unit in units:
        cset = pred_set(unit["probs"], tau)
        if len(cset) == 1:
            accepted.append((unit, cset))
    result = evaluate_accept(units, tau)
    if result["accept_rate"] < 0.05 or not accepted:
        result.update({"ci_low": math.nan, "ci_high": math.nan, "status": "UNDERPOWERED" if result["accept_rate"] < 0.05 else "EMPTY"})
        return result
    cover = [unit["label"] in cset for unit, cset in accepted]
    lo, hi = bootstrap_ci(cover)
    result.update({"ci_low": lo, "ci_high": hi, "status": "OK"})
    return result


def split_eval(rows: list[dict[str, Any]], idxs: np.ndarray, target: float, unit_kind: str, method: str, axis: str | None = None) -> tuple[list[dict[str, Any]], list[str]]:
    out = []
    merge_notes = []
    for seed in SEEDS:
        rng = np.random.default_rng(seed)
        perm = rng.permutation(idxs)
        cal_idx = perm[: len(perm) // 2]
        eval_idx = perm[len(perm) // 2 :]
        cal_units = make_units(rows, cal_idx, unit_kind)
        eval_units = make_units(rows, eval_idx, unit_kind)
        if method == "marginal":
            tau = thresholds_for_subset(rows, cal_units, target)
            result = evaluate_accept_with_ci(eval_units, tau)
        elif method == "mondrian":
            assert axis is not None
            edges = bin_edges([unit[axis] for unit in cal_units], 5)
            mapping, notes = merge_small_bins(cal_units, axis, edges)
            merge_notes.extend(notes)
            tau_by_bin = {}
            for raw_bin in range(len(edges) + 1):
                merged = mapping[raw_bin]
                if merged in tau_by_bin:
                    continue
                members = [unit for unit in cal_units if mapping[assign_bin(unit[axis], edges)] == merged]
                tau_by_bin[merged] = thresholds_for_subset(rows, members, target)
            accepted = []
            for unit in eval_units:
                merged = mapping.get(assign_bin(unit[axis], edges), assign_bin(unit[axis], edges))
                cset = pred_set(unit["probs"], tau_by_bin[merged])
                if len(cset) == 1:
                    accepted.append((unit, cset))
            if not eval_units:
                result = {"accept_rate": 0.0, "err_A": math.nan, "cover_A": math.nan, "n": 0, "n_accept": 0, "ci_low": math.nan, "ci_high": math.nan, "status": "EMPTY"}
            elif len(accepted) / len(eval_units) < 0.05:
                base = evaluate_accept(eval_units, {label: -math.inf for label in ENTITY_TYPES})
                result = {"accept_rate": len(accepted) / len(eval_units), "err_A": math.nan, "cover_A": math.nan, "n": len(eval_units), "n_accept": len(accepted), "ci_low": math.nan, "ci_high": math.nan, "status": "UNDERPOWERED"}
            else:
                if unit_kind == "gold_entity":
                    cover = [unit["label"] in cset for unit, cset in accepted]
                    err = [not ok for ok in cover]
                else:
                    err = [not unit["top1_correct"] for unit, _ in accepted]
                    cover = [unit["label"] in cset for unit, cset in accepted]
                lo, hi = bootstrap_ci(cover)
                result = {"accept_rate": len(accepted) / len(eval_units), "err_A": float(np.mean(err)), "cover_A": float(np.mean(cover)), "n": len(eval_units), "n_accept": len(accepted), "ci_low": lo, "ci_high": hi, "status": "OK"}
        else:
            raise ValueError(method)
        result.update({"seed": seed, "method": method, "axis": axis or "none", "unit": unit_kind})
        out.append(result)
    return out, merge_notes


def hist(values: list[int]) -> dict[str, Any]:
    counts = Counter(values)
    total = len(values)
    entropy = 0.0
    for count in counts.values():
        p = count / total if total else 0.0
        if p > 0:
            entropy -= p * math.log(p)
    return {
        "n": total,
        "hist": {str(key): counts.get(key, 0) for key in range(0, 5)},
        "entropy": entropy,
        "levels": len(counts),
    }


def f0_h2_recompute() -> list[dict[str, Any]]:
    rows = read_csv(CACHE / "risk_coverage_aurc.csv")
    out = []
    key_fields = ["backbone", "granularity", "domain", "target"]
    grouped: dict[tuple[str, str, str, str], dict[str, dict[str, str]]] = defaultdict(dict)
    for row in rows:
        grouped[tuple(row[field] for field in key_fields)][row["selector"]] = row
    for key, selectors in sorted(grouped.items()):
        if "S4_v_delta" not in selectors or "S5_random" not in selectors:
            continue
        s4 = selectors["S4_v_delta"]
        rnd = selectors["S5_random"]
        if s4["degenerate"] == "True" or rnd["degenerate"] == "True":
            diff = norm = float("nan")
        else:
            diff = float(rnd["aurc"]) - float(s4["aurc"])
            norm = diff / float(rnd["aurc"]) if float(rnd["aurc"]) != 0.0 else float("nan")
        out.append(
            {
                "task": "F0",
                "backbone": key[0],
                "granularity": key[1],
                "domain": key[2],
                "target": key[3],
                "unit": "",
                "n": "",
                "hist": "",
                "entropy": "",
                "levels": "",
                "aurc_random_minus_vdelta": diff,
                "aurc_random_minus_vdelta_norm": norm,
            }
        )
    return out


def f1_entity_histograms() -> list[dict[str, Any]]:
    out = []
    for backbone, path in BACKBONES.items():
        rows = load_jsonl(path)
        prepare_rows(rows)
        domains = domain_indices(rows)
        for domain in DOMAINS:
            idxs = domains[domain]
            for target in TARGETS:
                tau = thresholds_for(rows, idxs, target)
                gold_sizes: list[int] = []
                top1_sizes: list[int] = []
                for idx in idxs:
                    row = rows[int(idx)]
                    ent_probs = row["_ent_probs"]
                    for start, end, _label in [tuple(item) for item in row["gold_entities"]]:
                        gold_sizes.append(cp_size_for_span(ent_probs, start, end, tau))
                    for start, end, _label in row["_top1_set"]:
                        top1_sizes.append(cp_size_for_span(ent_probs, start, end, tau))
                for unit, values in [("gold_entity", gold_sizes), ("top1_pred_entity", top1_sizes)]:
                    h = hist(values)
                    out.append(
                        {
                            "task": "F1",
                            "backbone": backbone,
                            "granularity": "entity",
                            "domain": domain,
                            "target": target,
                            "unit": unit,
                            "n": h["n"],
                            "hist": json.dumps(h["hist"], sort_keys=True),
                            "entropy": h["entropy"],
                            "levels": h["levels"],
                            "aurc_random_minus_vdelta": "",
                            "aurc_random_minus_vdelta_norm": "",
                        }
                    )
    return out


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    fieldnames = [
        "task",
        "backbone",
        "granularity",
        "domain",
        "target",
        "unit",
        "n",
        "method",
        "axis",
        "accept_rate",
        "err_A",
        "cover_A",
        "ci_low",
        "ci_high",
        "status",
        "hist",
        "entropy",
        "levels",
        "aurc_random_minus_vdelta",
        "aurc_random_minus_vdelta_norm",
    ]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def summarize(rows: list[dict[str, Any]]) -> str:
    lines = ["Selective guarantee precheck summary", ""]
    lines.append("F0 H2 recompute: AURC_random - AURC_v_delta")
    for row in rows:
        if row["task"] != "F0":
            continue
        lines.append(
            f"  {row['backbone']} {row['granularity']} {row['domain']} target={row['target']}: "
            f"diff={float(row['aurc_random_minus_vdelta']):.6f} "
            f"norm={float(row['aurc_random_minus_vdelta_norm']):.6f}"
        )
    lines.append("")
    lines.append("F1 entity-unit |C| histograms")
    lines.append("  body口径建议: top1_pred_entity 用于选择性部署曲线; gold_entity 用于和 T1d/T3 的 gold-span 分析对齐。")
    for row in rows:
        if row["task"] != "F1":
            continue
        lines.append(
            f"  {row['backbone']} {row['domain']} target={row['target']} {row['unit']}: "
            f"n={row['n']} hist={row['hist']} H={float(row['entropy']):.4f} levels={row['levels']}"
        )
    lines.append("")
    lines.append("A/B automatic accept region: mean over 20 cal/test splits")
    ab_rows = [row for row in rows if row["task"] in {"A", "B"}]
    grouped: dict[tuple[str, str, str, str, str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in ab_rows:
        grouped[(row["backbone"], row["domain"], row["target"], row["unit"], row["method"], row["axis"])].append(row)
    for key, vals in sorted(grouped.items()):
        ok = [v for v in vals if v["status"] == "OK"]
        if not ok:
            lines.append(f"  {key}: UNDERPOWERED/EMPTY all splits")
            continue
        cover = np.array([float(v["cover_A"]) for v in ok])
        acc = np.array([float(v["accept_rate"]) for v in ok])
        err = np.array([float(v["err_A"]) for v in ok])
        target = float(key[2])
        nominal = target
        lo = np.array([float(v["ci_low"]) for v in ok])
        hi = np.array([float(v["ci_high"]) for v in ok])
        if np.mean(hi < nominal) > 0.5:
            verdict = "B1_FAILS_CONDITIONAL_COVERAGE"
        elif np.mean(lo > nominal) > 0.5:
            verdict = "B2_CONSERVATIVE"
        else:
            verdict = "B3_INCONCLUSIVE"
        lines.append(
            f"  {key}: accept={acc.mean():.4f} err_A={err.mean():.4f} cover_A={cover.mean():.4f} "
            f"ci_mean=[{lo.mean():.4f},{hi.mean():.4f}] verdict={verdict}"
        )
    lines.append("")
    lines.append("C coarse |C| entropy")
    for row in rows:
        if row["task"] == "F1" and row["unit"] == "top1_pred_entity":
            lines.append(
                f"  {row['backbone']} {row['domain']} target={row['target']}: H={float(row['entropy']):.4f} hist={row['hist']}"
            )
    return "\n".join(lines) + "\n"


def plot_accept(rows: list[dict[str, Any]]) -> None:
    os.environ.setdefault("MPLCONFIGDIR", str(MPLCONFIG))
    MPLCONFIG.mkdir(parents=True, exist_ok=True)
    FIGS.mkdir(exist_ok=True)
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
    for ax, backbone in zip(axes, BACKBONES):
        vals = [
            row for row in rows
            if row["task"] in {"A", "B"} and row["backbone"] == backbone
            and row["unit"] == "gold_entity" and row["domain"] == "all"
        ]
        for method, marker in [("marginal", "o"), ("mondrian", "s")]:
            xs=[]; ys=[]; labels=[]
            for row in vals:
                if row["method"] != method or row["status"] != "OK":
                    continue
                xs.append(float(row["accept_rate"]))
                ys.append(float(row["cover_A"]))
                labels.append(row["axis"])
            ax.scatter(xs, ys, marker=marker, label=method, alpha=0.7)
        ax.axhline(0.9, color="gray", linestyle="--", linewidth=0.8)
        ax.axhline(0.95, color="gray", linestyle=":", linewidth=0.8)
        ax.set_title(backbone)
        ax.set_xlabel("accept rate")
        ax.set_ylabel("cover_A")
        ax.legend()
    fig.tight_layout()
    fig.savefig(FIGS / "accept_rate_vs_guarantee.pdf")
    plt.close(fig)

    hist_rows = [row for row in rows if row["task"] == "F1" and row["unit"] == "top1_pred_entity"]
    fig, axes = plt.subplots(2, 2, figsize=(10, 7), sharey=True)
    for ax, bb, target in zip(axes.ravel(), ["hvpnet", "hvpnet", "umt", "umt"], ["0.9", "0.95", "0.9", "0.95"]):
        row = next(r for r in hist_rows if r["backbone"] == bb and r["domain"] == "all" and str(r["target"]) == target)
        h = json.loads(row["hist"])
        ax.bar(list(h.keys()), list(h.values()))
        ax.set_title(f"{bb} all target={target}")
        ax.set_xlabel("|C|")
    fig.tight_layout()
    fig.savefig(FIGS / "c_size_hist.pdf")
    plt.close(fig)


def run() -> None:
    rows = f0_h2_recompute() + f1_entity_histograms()
    # A/B: automatic accept region with split calibration. Coverage conclusions
    # use gold_entity; deployment risk conclusions use top1_pred_entity.
    for backbone, path in BACKBONES.items():
        print(f"loading {path}", flush=True)
        data = load_jsonl(path)
        prepare_rows(data)
        domains = domain_indices(data)
        for domain in DOMAINS:
            idxs = domains[domain]
            for target in TARGETS:
                for unit in ["gold_entity", "top1_pred_entity"]:
                    print(f"A/B {backbone} {domain} target={target} unit={unit}", flush=True)
                    for method, axis in [("marginal", None), ("mondrian", "v_delta"), ("mondrian", "msp_axis")]:
                        evals, notes = split_eval(data, idxs, target, unit, method, axis)
                        for ev in evals:
                            rows.append(
                                {
                                    "task": "A" if method == "marginal" else "B",
                                    "backbone": backbone,
                                    "granularity": "entity",
                                    "domain": domain,
                                    "target": target,
                                    "unit": unit,
                                    "n": ev["n"],
                                    "method": ev["method"],
                                    "axis": ev["axis"],
                                    "accept_rate": ev["accept_rate"],
                                    "err_A": ev["err_A"],
                                    "cover_A": ev["cover_A"],
                                    "ci_low": ev["ci_low"],
                                    "ci_high": ev["ci_high"],
                                    "status": ev["status"],
                                    "hist": "",
                                    "entropy": "",
                                    "levels": "",
                                    "aurc_random_minus_vdelta": "",
                                    "aurc_random_minus_vdelta_norm": "",
                                }
                            )
    write_csv(CACHE / "selective_guarantee.csv", rows)
    summary = summarize(rows)
    (CACHE / "selective_guarantee_summary.out").write_text(summary, encoding="utf-8")
    plot_accept(rows)
    print(summary)


if __name__ == "__main__":
    run()
