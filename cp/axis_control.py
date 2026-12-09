from __future__ import annotations

import csv
import json
import math
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterable

import matplotlib.pyplot as plt
import numpy as np

try:
    from cp.cp_core import conformal_quantile
    from cp.diagnose_vdelta_specificity import BINS3, model_report
    from cp.entity_cp import ENTITY_TYPES, class_probabilities, entity_nc, entity_prediction_set
except ModuleNotFoundError:
    from cp_core import conformal_quantile
    from diagnose_vdelta_specificity import BINS3, model_report
    from entity_cp import ENTITY_TYPES, class_probabilities, entity_nc, entity_prediction_set


SEEDS = [20260701 + idx for idx in range(20)]
TARGETS = [0.90, 0.95]
BACKBONES = {
    "hvpnet": "cache/hvpnet_t15_test.jsonl",
    "umt": "cache/umt_t15_test.jsonl",
}
GRANULARITIES = ["entity", "sequence"]
BOOTSTRAPS = 1000
RANDOM_FLOOR_STOP = 0.015
MIN_CAL_BIN = 50


@dataclass(frozen=True)
class Unit:
    row_idx: int
    score: float
    axes: dict[str, float]
    gold_type: str | None = None
    probs: dict[str, float] | None = None
    topk: list[dict[str, Any]] | None = None


@dataclass(frozen=True)
class FoldResult:
    seed: int
    max_dev: float
    coverage_by_bin: dict[str, float]
    n_by_bin: dict[str, int]
    notes: list[str]


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def read_rows(root: Path) -> dict[str, list[dict[str, Any]]]:
    out = {}
    for backbone, rel_path in BACKBONES.items():
        rows = load_jsonl(root / rel_path)
        for row in rows:
            row["_gold_entities_tuple"] = [tuple(item) for item in row["gold_entities"]]
        out[backbone] = rows
    return out


def entity_units(rows: list[dict[str, Any]]) -> list[Unit]:
    units: list[Unit] = []
    for row_idx, row in enumerate(rows):
        for start, end, ent_type in row["_gold_entities_tuple"]:
            span = (int(start), int(end))
            probs = class_probabilities(row["_mm_ent_probs"], span)
            units.append(
                Unit(
                    row_idx=row_idx,
                    score=entity_nc(probs, str(ent_type), "nc1"),
                    gold_type=str(ent_type),
                    probs=probs,
                    axes={
                        "v_delta": float(row["v_delta"]),
                        "sent_len": float(row["sent_len"]),
                        "msp": 1.0 - max(probs.values()) if probs else 1.0,
                    },
                )
            )
    return units


def sequence_units(rows: list[dict[str, Any]]) -> list[Unit]:
    units: list[Unit] = []
    for row_idx, row in enumerate(rows):
        gold_rank = int(row["gold_rank_mm"])
        topk = row["topk_mm"]
        score = 1.0 if gold_rank <= 0 or gold_rank > len(topk) else 1.0 - float(topk[gold_rank - 1]["p"])
        units.append(
            Unit(
                row_idx=row_idx,
                score=score,
                topk=topk,
                axes={
                    "v_delta": float(row["v_delta"]),
                    "sent_len": float(row["sent_len"]),
                    "msp": 1.0 - float(topk[0]["p"]),
                },
            )
        )
    return units


def covered(unit: Unit, tau: float, granularity: str) -> bool:
    if granularity == "entity":
        assert unit.probs is not None and unit.gold_type is not None
        pred = entity_prediction_set(unit.probs, "nc1", {label: tau for label in ENTITY_TYPES})
        return unit.gold_type in pred
    if math.isinf(tau):
        return unit.score < math.inf
    return unit.score <= tau


def bin_sent_len(value: float) -> str:
    if value <= 10:
        return "1-10"
    if value <= 20:
        return "11-20"
    return "21+"


def quantile_bounds(values: Iterable[float], n_bins: int) -> list[float]:
    arr = np.array(list(values), dtype=np.float64)
    if arr.size == 0:
        return []
    return [float(np.quantile(arr, q / n_bins)) for q in range(1, n_bins)]


def assign_quantile(value: float, bounds: list[float]) -> int:
    for idx, bound in enumerate(bounds):
        if value <= bound:
            return idx
    return len(bounds)


def fixed_axis_labels(units: list[Unit], axis: str, n_bins: int = 3) -> tuple[list[str], list[float]]:
    if axis == "sent_len":
        return [bin_sent_len(unit.axes["sent_len"]) for unit in units], []
    bounds = quantile_bounds((unit.axes[axis] for unit in units), n_bins)
    labels = [f"q{assign_quantile(unit.axes[axis], bounds) + 1}" for unit in units]
    return labels, bounds


def random_labels_like(reference_labels: list[str], seed: int) -> list[str]:
    counts = {label: reference_labels.count(label) for label in sorted(set(reference_labels))}
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(reference_labels))
    labels = [""] * len(reference_labels)
    cursor = 0
    for label, count in counts.items():
        for idx in order[cursor : cursor + count]:
            labels[int(idx)] = label
        cursor += count
    return labels


def calibration_groups(labels: list[str], cal_indices: np.ndarray) -> dict[str, list[int]]:
    groups: dict[str, list[int]] = defaultdict(list)
    for idx in cal_indices:
        groups[labels[int(idx)]].append(int(idx))
    return dict(groups)


def merge_small_calibration_bins(
    labels: list[str],
    cal_indices: np.ndarray,
    ordered_labels: list[str],
) -> tuple[list[str], list[str]]:
    remap = {label: label for label in ordered_labels}
    notes: list[str] = []
    changed = True
    while changed:
        changed = False
        current_groups = calibration_groups([remap.get(label, label) for label in labels], cal_indices)
        current_labels = [label for label in ordered_labels if label in set(remap.values())]
        for label in list(current_labels):
            n_cal = len(current_groups.get(label, []))
            if 0 < n_cal < MIN_CAL_BIN and len(current_labels) > 1:
                pos = current_labels.index(label)
                target = current_labels[pos - 1] if pos > 0 else current_labels[pos + 1]
                for key, value in list(remap.items()):
                    if value == label:
                        remap[key] = target
                notes.append(f"merged {label} into {target} (cal_n={n_cal})")
                changed = True
                break
    return [remap.get(label, label) for label in labels], notes


def thresholds_by_label(units: list[Unit], cal_indices: np.ndarray, labels: list[str], target: float) -> dict[str, float]:
    scores: dict[str, list[float]] = defaultdict(list)
    for idx in cal_indices:
        scores[labels[int(idx)]].append(units[int(idx)].score)
    return {label: conformal_quantile(vals, target) for label, vals in scores.items() if vals}


def evaluate_fold(
    units: list[Unit],
    granularity: str,
    cal_indices: np.ndarray,
    eval_indices: np.ndarray,
    target: float,
    eval_labels: list[str],
    cal_labels: list[str] | None = None,
    ordered_cal_labels: list[str] | None = None,
) -> FoldResult:
    notes: list[str] = []
    if cal_labels is None:
        tau_global = conformal_quantile([units[int(idx)].score for idx in cal_indices], target)
        tau_for_eval = {idx: tau_global for idx in eval_indices}
    else:
        if ordered_cal_labels is None:
            ordered_cal_labels = sorted(set(cal_labels))
        merged_labels, merge_notes = merge_small_calibration_bins(cal_labels, cal_indices, ordered_cal_labels)
        notes.extend(merge_notes)
        tau_by_label = thresholds_by_label(units, cal_indices, merged_labels, target)
        tau_for_eval = {idx: tau_by_label[merged_labels[int(idx)]] for idx in eval_indices}

    values: dict[str, list[float]] = defaultdict(list)
    for idx in eval_indices:
        key = eval_labels[int(idx)]
        values[key].append(float(covered(units[int(idx)], tau_for_eval[int(idx)], granularity)))

    coverage_by_bin = {key: float(np.mean(vals)) for key, vals in values.items() if vals}
    n_by_bin = {key: len(vals) for key, vals in values.items() if vals}
    max_dev = max((abs(cov - target) for cov in coverage_by_bin.values()), default=float("nan"))
    return FoldResult(seed=-1, max_dev=max_dev, coverage_by_bin=coverage_by_bin, n_by_bin=n_by_bin, notes=notes)


def run_protocol(
    units: list[Unit],
    granularity: str,
    target: float,
    eval_labels: list[str],
    cal_labels: list[str] | None,
    ordered_cal_labels: list[str] | None,
    random_eval: bool = False,
    reference_labels_for_random: list[str] | None = None,
) -> list[FoldResult]:
    n = len(units)
    indices = np.arange(n, dtype=np.int64)
    folds: list[FoldResult] = []
    for seed in SEEDS:
        rng = np.random.default_rng(seed)
        perm = rng.permutation(indices)
        cal_indices = perm[: n // 2]
        eval_indices = perm[n // 2 :]
        use_eval_labels = eval_labels
        if random_eval:
            if reference_labels_for_random is None:
                raise ValueError("reference labels required for random evaluation")
            use_eval_labels = random_labels_like(reference_labels_for_random, seed)
        result = evaluate_fold(
            units=units,
            granularity=granularity,
            cal_indices=cal_indices,
            eval_indices=eval_indices,
            target=target,
            eval_labels=use_eval_labels,
            cal_labels=cal_labels,
            ordered_cal_labels=ordered_cal_labels,
        )
        folds.append(
            FoldResult(
                seed=seed,
                max_dev=result.max_dev,
                coverage_by_bin=result.coverage_by_bin,
                n_by_bin=result.n_by_bin,
                notes=result.notes,
            )
        )
    return folds


def aggregate_folds(folds: list[FoldResult], target: float) -> dict[str, Any]:
    labels = sorted({label for fold in folds for label in fold.coverage_by_bin})
    cov_by_bin = {
        label: float(np.mean([fold.coverage_by_bin[label] for fold in folds if label in fold.coverage_by_bin]))
        for label in labels
    }
    n_by_bin = {
        label: float(np.mean([fold.n_by_bin[label] for fold in folds if label in fold.n_by_bin]))
        for label in labels
    }
    max_dev_from_mean_bins = max((abs(cov - target) for cov in cov_by_bin.values()), default=float("nan"))
    return {
        "max_dev": max_dev_from_mean_bins,
        "mean_fold_max_dev": float(np.mean([fold.max_dev for fold in folds])),
        "coverage_by_bin": cov_by_bin,
        "n_by_bin": n_by_bin,
        "notes": sorted({note for fold in folds for note in fold.notes}),
    }


def bootstrap_ci(values: list[float], seed: int = 20260716) -> tuple[float, float]:
    arr = np.array(values, dtype=np.float64)
    if arr.size == 0:
        return float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    draws = [float(np.mean(arr[rng.integers(0, arr.size, size=arr.size)])) for _ in range(BOOTSTRAPS)]
    return float(np.quantile(draws, 0.025)), float(np.quantile(draws, 0.975))


def add_record(
    records: list[dict[str, Any]],
    task: str,
    backbone: str,
    granularity: str,
    target: float,
    axis: str,
    result: dict[str, Any],
    ci: tuple[float, float] | None = None,
    extra: dict[str, Any] | None = None,
) -> None:
    row = {
        "task": task,
        "backbone": backbone,
        "granularity": granularity,
        "target": target,
        "axis": axis,
        "max_dev": result["max_dev"],
        "mean_fold_max_dev": result["mean_fold_max_dev"],
        "ci_low": "" if ci is None else ci[0],
        "ci_high": "" if ci is None else ci[1],
        "coverage_by_bin": json.dumps(result["coverage_by_bin"], ensure_ascii=False, sort_keys=True),
        "n_by_bin": json.dumps(result["n_by_bin"], ensure_ascii=False, sort_keys=True),
        "notes": "; ".join(result["notes"]),
        "slice": "all",
    }
    if extra:
        row.update(extra)
    records.append(row)


def g0_report(root: Path) -> dict[str, dict[str, float]]:
    payload = {
        "umt": model_report("umt", load_jsonl(root / "cache/umt_t15_test.jsonl")),
        "hvpnet": model_report("hvpnet", load_jsonl(root / "cache/hvpnet_t15_test.jsonl")),
    }
    return {
        model: {
            "v_before": payload[model]["mondrian"]["v_delta"]["max_dev_before"],
            "v_after": payload[model]["mondrian"]["v_delta"]["max_dev_after"],
            "sent_before": payload[model]["mondrian"]["sent_len"]["max_dev_before"],
            "sent_after": payload[model]["mondrian"]["sent_len"]["max_dev_after"],
        }
        for model in payload
    }


def axis_global_deviation(
    units: list[Unit],
    granularity: str,
    target: float,
    axis: str,
    n_bins: int = 3,
) -> tuple[dict[str, Any], list[float]]:
    labels, bounds = fixed_axis_labels(units, axis, n_bins)
    folds = run_protocol(
        units,
        granularity,
        target,
        eval_labels=labels,
        cal_labels=None,
        ordered_cal_labels=None,
    )
    return aggregate_folds(folds, target), bounds


def rel_clip_entity_units(rows: list[dict[str, Any]]) -> list[Unit]:
    units = entity_units(rows)
    for unit in units:
        unit.axes["rel_clip"] = float(rows[unit.row_idx].get("rel_clip") or 0.0)  # type: ignore[index]
    return units


def subset_units(units: list[Unit], labels: list[str], keep_label: str) -> list[Unit]:
    return [unit for unit, label in zip(units, labels) if label == keep_label]


def sequence_reachability(rows: list[dict[str, Any]]) -> float:
    return float(np.mean([int(row["gold_rank_mm"]) > 0 for row in rows]))


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fieldnames = sorted({key for row in rows for key in row})
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def make_bar_plot(records: list[dict[str, Any]], out_path: Path) -> None:
    subset = [
        row
        for row in records
        if row["granularity"] == "entity" and float(row["target"]) == 0.95 and row["task"] in {"A0", "A", "B1"}
    ]
    if not subset:
        return
    labels = [f"{row['backbone']}\n{row['task']}:{row['axis']}" for row in subset]
    values = [float(row["max_dev"]) for row in subset]
    plt.figure(figsize=(max(8, len(labels) * 0.55), 4.5))
    plt.bar(range(len(values)), values, color="#4C78A8")
    plt.axhline(RANDOM_FLOOR_STOP, color="#E45756", linestyle="--", linewidth=1)
    plt.xticks(range(len(labels)), labels, rotation=45, ha="right")
    plt.ylabel("max bin deviation")
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path)
    plt.close()


def make_holdout_plot(records: list[dict[str, Any]], out_path: Path) -> None:
    subset = [
        row
        for row in records
        if row["granularity"] == "entity"
        and float(row["target"]) == 0.95
        and row["task"] in {"B1", "B2", "B3", "C"}
    ]
    if not subset:
        return
    plt.figure(figsize=(7, 4.5))
    for backbone in sorted({row["backbone"] for row in subset}):
        b1 = sorted(
            [row for row in subset if row["backbone"] == backbone and row["task"] == "B1"],
            key=lambda row: int(row["axis"].split("K=")[1].split("->")[0]),
        )
        if b1:
            xs = [int(row["axis"].split("K=")[1].split("->")[0]) for row in b1]
            ys = [float(row["max_dev"]) for row in b1]
            plt.plot(xs, ys, marker="o", label=f"{backbone} MSP->v")
    plt.xlabel("MSP Mondrian K")
    plt.ylabel("holdout max bin deviation")
    plt.legend()
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path)
    plt.close()


def protocol_suite(root: Path) -> tuple[list[dict[str, Any]], list[str], bool]:
    rows_by_model = read_rows(root)
    records: list[dict[str, Any]] = []
    summary: list[str] = []
    stop = False

    g0 = g0_report(root)
    summary.append("G0 reproduction / G3 granularity calibration")
    for model in ["umt", "hvpnet"]:
        vals = g0[model]
        ok_v = abs(vals["v_before"] - 0.0261) <= 0.003 and abs(vals["v_after"] - 0.0053) <= 0.003
        ok_len = abs(vals["sent_before"] - 0.0062) <= 0.003 and abs(vals["sent_after"] - 0.0020) <= 0.003
        status = f"PASS={ok_v and ok_len}" if model == "umt" else "reference-only"
        summary.append(
            f"{model}: v_delta {vals['v_before']:.4f}->{vals['v_after']:.4f}; "
            f"sent_len {vals['sent_before']:.4f}->{vals['sent_after']:.4f}; "
            f"{status}; quad=({model}, entity, all, 0.95)"
        )
        records.append(
            {
                "task": "G0",
                "backbone": model,
                "granularity": "entity",
                "target": 0.95,
                "axis": "v_delta",
                "max_dev": vals["v_before"],
                "mean_fold_max_dev": "",
                "ci_low": "",
                "ci_high": "",
                "coverage_by_bin": "",
                "n_by_bin": "",
                "notes": f"after={vals['v_after']:.6f}",
            }
        )
        records.append(
            {
                "task": "G0",
                "backbone": model,
                "granularity": "entity",
                "target": 0.95,
                "axis": "sent_len",
                "max_dev": vals["sent_before"],
                "mean_fold_max_dev": "",
                "ci_low": "",
                "ci_high": "",
                "coverage_by_bin": "",
                "n_by_bin": "",
                "notes": f"after={vals['sent_after']:.6f}",
            }
        )

    for backbone, rows in rows_by_model.items():
        for row in rows:
            if "_mm_ent_probs" not in row:
                try:
                    from cp.entity_cp import entity_probability_map
                except ModuleNotFoundError:
                    from entity_cp import entity_probability_map

                row["_mm_ent_probs"] = entity_probability_map(row["topk_mm"])

    # G3 rel_clip axis and random-floor multiples at the same entity/all/0.95 granularity.
    summary.append("\nG3 axis scope and random-floor multiples")
    for backbone, rows in rows_by_model.items():
        units = rel_clip_entity_units(rows)
        random_labels, _ = fixed_axis_labels(units, "v_delta", 3)
        random_folds = run_protocol(
            units,
            "entity",
            0.95,
            eval_labels=random_labels,
            cal_labels=None,
            ordered_cal_labels=None,
            random_eval=True,
            reference_labels_for_random=random_labels,
        )
        random_floor = aggregate_folds(random_folds, 0.95)["max_dev"]
        rel_result, rel_bounds = axis_global_deviation(units, "entity", 0.95, "rel_clip", 3)
        v_mult = g0[backbone]["v_before"] / random_floor if random_floor else math.inf
        len_mult = g0[backbone]["sent_before"] / random_floor if random_floor else math.inf
        rel_mult = rel_result["max_dev"] / random_floor if random_floor else math.inf
        summary.append(
            f"{backbone}: rel_clip {rel_result['max_dev']:.4f}; quad=({backbone}, entity, all, 0.95); "
            f"rel_clip_bounds={','.join(f'{b:.6g}' for b in rel_bounds)}; "
            f"random_floor={random_floor:.4f}; multiples v/sent_len/rel_clip={v_mult:.2f}/{len_mult:.2f}/{rel_mult:.2f}"
        )
        add_record(records, "G3", backbone, "entity", 0.95, "rel_clip", rel_result, extra={"slice": "all"})

    # A0' and G4: random floors across granularities; sequence is diagnostic only.
    sequence_floor_by_model_target: dict[tuple[str, float], float] = {}
    summary.append("\nA0' random floor and G4 sequence ceiling check")
    for backbone, rows in rows_by_model.items():
        for granularity in GRANULARITIES:
            units = entity_units(rows) if granularity == "entity" else sequence_units(rows)
            if not units:
                summary.append(f"{backbone}/{granularity}: no units; skipped")
                continue
            v_labels, v_bounds = fixed_axis_labels(units, "v_delta", 3)
            msp_labels_3, msp_bounds_3 = fixed_axis_labels(units, "msp", 3)
            sent_labels, _ = fixed_axis_labels(units, "sent_len", 3)
            summary.append(
                f"{backbone}/{granularity}: v_delta_bounds={','.join(f'{b:.6g}' for b in v_bounds)}; "
                f"msp_bounds={','.join(f'{b:.6g}' for b in msp_bounds_3)}; n_units={len(units)}"
            )
            for target in TARGETS:
                # A0: random floor under a single global tau.
                folds = run_protocol(
                    units,
                    granularity,
                    target,
                    eval_labels=v_labels,
                    cal_labels=None,
                    ordered_cal_labels=None,
                    random_eval=True,
                    reference_labels_for_random=v_labels,
                )
                result = aggregate_folds(folds, target)
                ci = bootstrap_ci([fold.max_dev for fold in folds])
                notes = "NO_RESOLUTION" if granularity == "sequence" else ""
                add_record(records, "A0", backbone, granularity, target, "random_floor", result, ci, extra={"slice": "all", "status": notes})
                if granularity == "sequence":
                    sequence_floor_by_model_target[(backbone, target)] = result["max_dev"]
                    reach = sequence_reachability(rows)
                    diff = abs(target - reach)
                    hit = abs(result["max_dev"] - diff) <= 0.015
                    summary.append(
                        f"G4 {backbone}/sequence target={target:.2f}: floor={result['max_dev']:.4f}, "
                        f"seq_reach={reach:.4f}, |target-reach|={diff:.4f}, arithmetic_hit={hit}, NO_RESOLUTION"
                    )
                elif result["max_dev"] >= RANDOM_FLOOR_STOP:
                    stop = True
                    summary.append(
                        f"STOP: entity random floor >= {RANDOM_FLOOR_STOP:.3f} for "
                        f"{backbone}/{granularity}/target={target:.2f}: {result['max_dev']:.4f}"
                    )
    if stop:
        return records, summary, True

    # A/B/C/D: entity only, three domains. Domains are formed by the locked v_delta tertiles.
    for backbone, rows in rows_by_model.items():
        base_units = entity_units(rows)
        base_v_labels, base_v_bounds = fixed_axis_labels(base_units, "v_delta", 3)
        domains = {
            "all": base_units,
            "low_v": subset_units(base_units, base_v_labels, "q1"),
            "high_v": subset_units(base_units, base_v_labels, "q3"),
        }
        summary.append(
            f"\n{backbone} entity locked M3 v_delta_bounds={','.join(f'{b:.6g}' for b in base_v_bounds)} "
            f"(used for all-domain comparability); domain sizes="
            + ",".join(f"{key}:{len(val)}" for key, val in domains.items())
        )
        for domain, units in domains.items():
            if not units:
                summary.append(f"{backbone}/{domain}: no entity units; skipped")
                continue
            v_labels, _ = fixed_axis_labels(units, "v_delta", 3)
            msp_labels_3, _ = fixed_axis_labels(units, "msp", 3)
            sent_labels, _ = fixed_axis_labels(units, "sent_len", 3)
            for target in TARGETS:
                # A: MSP hole under a single global tau.
                folds = run_protocol(
                    units,
                    granularity,
                    target,
                    eval_labels=msp_labels_3,
                    cal_labels=None,
                    ordered_cal_labels=None,
                )
                result = aggregate_folds(folds, target)
                ci = bootstrap_ci([fold.max_dev for fold in folds])
                add_record(records, "A", backbone, "entity", target, "msp", result, ci, extra={"slice": domain})

                # B: calibrate on MSP, evaluate on held-out axes.
                for k in [3, 5, 10]:
                    msp_labels_k, _ = fixed_axis_labels(units, "msp", k)
                    ordered = [f"q{idx + 1}" for idx in range(k)]
                    folds_b1 = run_protocol(
                        units,
                        "entity",
                        target,
                        eval_labels=v_labels,
                        cal_labels=msp_labels_k,
                        ordered_cal_labels=ordered,
                    )
                    result_b1 = aggregate_folds(folds_b1, target)
                    ci_b1 = bootstrap_ci([fold.max_dev for fold in folds_b1]) if k == 3 else None
                    add_record(records, "B1", backbone, "entity", target, f"MSP_K={k}->v_delta", result_b1, ci_b1, extra={"slice": domain})

                    folds_b2 = run_protocol(
                        units,
                        "entity",
                        target,
                        eval_labels=v_labels,
                        cal_labels=msp_labels_k,
                        ordered_cal_labels=ordered,
                        random_eval=True,
                        reference_labels_for_random=v_labels,
                    )
                    result_b2 = aggregate_folds(folds_b2, target)
                    ci_b2 = bootstrap_ci([fold.max_dev for fold in folds_b2]) if k == 3 else None
                    add_record(records, "B2", backbone, "entity", target, f"MSP_K={k}->random", result_b2, ci_b2, extra={"slice": domain})

                    folds_b3 = run_protocol(
                        units,
                        "entity",
                        target,
                        eval_labels=sent_labels,
                        cal_labels=msp_labels_k,
                        ordered_cal_labels=ordered,
                    )
                    result_b3 = aggregate_folds(folds_b3, target)
                    add_record(records, "B3", backbone, "entity", target, f"MSP_K={k}->sent_len", result_b3, extra={"slice": domain})

                # C: reverse complementarity, calibrate on v_delta and evaluate on MSP.
                folds_c = run_protocol(
                    units,
                    "entity",
                    target,
                    eval_labels=msp_labels_3,
                    cal_labels=v_labels,
                    ordered_cal_labels=["q1", "q2", "q3"],
                )
                result_c = aggregate_folds(folds_c, target)
                ci_c = bootstrap_ci([fold.max_dev for fold in folds_c])
                add_record(records, "C", backbone, "entity", target, "v_delta->MSP", result_c, ci_c, extra={"slice": domain})

    summarize_decisions(records, summary)
    return records, summary, False


def row_lookup(records: list[dict[str, Any]], task: str, backbone: str, granularity: str, target: float, axis_prefix: str) -> dict[str, Any] | None:
    for row in records:
        if (
            row.get("task") == task
            and row.get("backbone") == backbone
            and row.get("granularity") == granularity
            and abs(float(row.get("target", -1)) - target) < 1e-9
            and str(row.get("axis", "")).startswith(axis_prefix)
        ):
            return row
    return None


def summarize_decisions(records: list[dict[str, Any]], summary: list[str]) -> None:
    summary.append("\nA0/A/B/C/D key table (entity, target=0.95)")
    summary.append("backbone\trandom_floor\tMSP_hole\tMSP3_to_v\tMSP3_to_random\tv_to_MSP")
    for backbone in ["hvpnet", "umt"]:
        a0 = row_lookup(records, "A0", backbone, "entity", 0.95, "random")
        a = row_lookup(records, "A", backbone, "entity", 0.95, "msp")
        b1 = row_lookup(records, "B1", backbone, "entity", 0.95, "MSP_K=3")
        b2 = row_lookup(records, "B2", backbone, "entity", 0.95, "MSP_K=3")
        c = row_lookup(records, "C", backbone, "entity", 0.95, "v_delta")
        summary.append(
            f"{backbone}\t{float(a0['max_dev']):.4f}\t{float(a['max_dev']):.4f}\t"
            f"{float(b1['max_dev']):.4f}\t{float(b2['max_dev']):.4f}\t{float(c['max_dev']):.4f}"
        )
        floor = float(a0["max_dev"])
        b1_dev = float(b1["max_dev"])
        b1_low = float(b1["ci_low"]) if b1["ci_low"] != "" else float("nan")
        b2_high = float(b2["ci_high"]) if b2["ci_high"] != "" else float("nan")
        if b1_dev >= 0.015 and b1_low > b2_high:
            verdict = "V1: MSP calibration leaves v_delta residual; v_delta has orthogonal information."
        elif b1_dev <= floor + 0.005 and not (b1_low > b2_high):
            verdict = "V2: MSP calibration removes v_delta residual to floor; v_delta behaves like an MSP proxy."
        else:
            base = g0_base_for(backbone)
            decay = 1.0 - (b1_dev / base) if base > 0 else float("nan")
            verdict = f"MIDDLE: partial orthogonality; residual decays by {decay:.1%} from M3 v_delta hole."
        summary.append(f"{backbone} entity@0.95 verdict: {verdict}")

    summary.append("\nD gradient check")
    for granularity in GRANULARITIES:
        for target in TARGETS:
            hvp_b1 = row_lookup(records, "B1", "hvpnet", granularity, target, "MSP_K=3")
            umt_b1 = row_lookup(records, "B1", "umt", granularity, target, "MSP_K=3")
            hvp_a = row_lookup(records, "A", "hvpnet", granularity, target, "msp")
            umt_a = row_lookup(records, "A", "umt", granularity, target, "msp")
            if hvp_b1 and umt_b1 and hvp_a and umt_a:
                summary.append(
                    f"{granularity}@{target:.2f}: MSP_hole hvpnet/umt="
                    f"{float(hvp_a['max_dev']):.4f}/{float(umt_a['max_dev']):.4f}; "
                    f"MSP->v residual hvpnet/umt={float(hvp_b1['max_dev']):.4f}/{float(umt_b1['max_dev']):.4f}"
                )


def g0_base_for(backbone: str) -> float:
    # M3 existing v_delta hole at entity target=0.95 from the locked G0 path.
    return 0.02606587576836128


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    records, summary, stopped = protocol_suite(root)
    write_csv(root / "cache/axis_control.csv", records)
    (root / "cache/axis_control_summary.out").write_text("\n".join(summary) + "\n", encoding="utf-8")
    if not stopped:
        make_bar_plot(records, root / "figs/axis_deviation_bars.pdf")
        make_holdout_plot(records, root / "figs/holdout_residual.pdf")
    else:
        for stale in [root / "figs/axis_deviation_bars.pdf", root / "figs/holdout_residual.pdf"]:
            if stale.exists():
                stale.unlink()
    print("\n".join(summary))


if __name__ == "__main__":
    main()
