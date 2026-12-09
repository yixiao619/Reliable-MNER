from __future__ import annotations

import json
import math
import statistics
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

try:
    from cp.cmcp_entity import ENTITY_TYPES, class_probabilities, entity_probability_map
    from cp.cp_core import conformal_quantile
except ModuleNotFoundError:
    from cmcp_entity import ENTITY_TYPES, class_probabilities, entity_probability_map
    from cp_core import conformal_quantile


SEEDS = [20260701 + idx for idx in range(20)]
TARGETS = [0.80, 0.90, 0.95, 0.975]
BINS = ["low", "mid", "high"]


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def mean_std(values: list[float]) -> dict[str, float]:
    return {
        "mean": statistics.mean(values) if values else 0.0,
        "std": statistics.pstdev(values) if len(values) > 1 else 0.0,
    }


def fmt(stat: dict[str, float], digits: int = 4) -> str:
    return f"{stat['mean']:.{digits}f}±{stat['std']:.{digits}f}"


def precompute(rows: list[dict[str, Any]]) -> None:
    for row in rows:
        row["_gold_entities"] = [tuple(item) for item in row["gold_entities"]]
        row["_mm_ent_probs"] = entity_probability_map(row["topk_mm"])
        row["_text_ent_probs"] = entity_probability_map(row["topk_text"])


def bin_name(value: float, q33: float, q67: float) -> str:
    if value <= q33:
        return "low"
    if value <= q67:
        return "mid"
    return "high"


def add_bins(rows: list[dict[str, Any]], rel_bounds: tuple[float, float], v_bounds: tuple[float, float]) -> None:
    for row in rows:
        row["_rel_clip_bin"] = bin_name(float(row["rel_clip"]), *rel_bounds)
        row["_v_delta_bin"] = bin_name(float(row["v_delta"]), *v_bounds)


def score_prob(row: dict[str, Any], span: tuple[int, int], ent_type: str, score_name: str) -> float:
    probs_mm = class_probabilities(row["_mm_ent_probs"], span)
    if score_name == "nc1":
        return probs_mm[ent_type]
    if score_name == "nc_cm":
        probs_text = class_probabilities(row["_text_ent_probs"], span)
        return math.sqrt(max(0.0, probs_mm[ent_type]) * max(0.0, probs_text[ent_type]))
    raise ValueError(f"unknown score_name: {score_name}")


def gold_scores(
    rows: list[dict[str, Any]],
    indices: np.ndarray,
    score_name: str,
    axis: str | None,
    class_conditioned: bool = False,
) -> dict[Any, list[float]]:
    scores: dict[Any, list[float]] = defaultdict(list)
    for idx in indices:
        row = rows[int(idx)]
        bin_key = "all" if axis is None else row[f"_{axis}_bin"]
        for start, end, ent_type in row["_gold_entities"]:
            key = (bin_key, ent_type) if class_conditioned else bin_key
            scores[key].append(1.0 - score_prob(row, (start, end), ent_type, score_name))
    return scores


def thresholds(scores: dict[Any, list[float]], target: float, keys: list[Any]) -> dict[Any, float]:
    return {
        key: conformal_quantile(scores[key], target) if scores.get(key) else math.inf
        for key in keys
    }


def eval_entities(
    rows: list[dict[str, Any]],
    indices: np.ndarray,
    score_name: str,
    axis: str,
    tau: dict[Any, float],
    class_conditioned: bool = False,
) -> dict[str, dict[str, float]]:
    values = {bin_key: {"coverage": [], "size": [], "n": []} for bin_key in BINS}
    values["ALL"] = {"coverage": [], "size": [], "n": []}
    class_values = {
        (bin_key, ent_type): {"coverage": [], "size": [], "n": []}
        for bin_key in BINS
        for ent_type in ENTITY_TYPES
    }
    for idx in indices:
        row = rows[int(idx)]
        bin_key = row[f"_{axis}_bin"]
        for start, end, ent_type in row["_gold_entities"]:
            span = (start, end)
            pred = set()
            for label in ENTITY_TYPES:
                tau_key = (bin_key, label) if class_conditioned else bin_key
                prob = score_prob(row, span, label, score_name)
                if prob > 0.0 and 1.0 - prob <= tau[tau_key]:
                    pred.add(label)
            covered = float(ent_type in pred)
            size = float(len(pred))
            for key in [bin_key, "ALL"]:
                values[key]["coverage"].append(covered)
                values[key]["size"].append(size)
                values[key]["n"].append(1.0)
            class_key = (bin_key, ent_type)
            class_values[class_key]["coverage"].append(covered)
            class_values[class_key]["size"].append(size)
            class_values[class_key]["n"].append(1.0)
    out = {
        key: {
            "coverage": float(np.mean(item["coverage"])) if item["coverage"] else 0.0,
            "size": float(np.mean(item["size"])) if item["size"] else 0.0,
            "n_entities": int(sum(item["n"])),
        }
        for key, item in values.items()
    }
    out["by_class"] = {
        f"{bin_key}:{ent_type}": {
            "coverage": float(np.mean(item["coverage"])) if item["coverage"] else 0.0,
            "size": float(np.mean(item["size"])) if item["size"] else 0.0,
            "n_entities": int(sum(item["n"])),
        }
        for (bin_key, ent_type), item in class_values.items()
    }
    return out


def aggregate_fold_stats(fold_results: list[dict[str, dict[str, float]]]) -> dict[str, dict[str, Any]]:
    keys = ["ALL", *BINS]
    out = {}
    for key in keys:
        out[key] = {
            "coverage": mean_std([fold[key]["coverage"] for fold in fold_results]),
            "size": mean_std([fold[key]["size"] for fold in fold_results]),
            "n_entities": mean_std([float(fold[key]["n_entities"]) for fold in fold_results]),
        }
    return out


def run_table(rows: list[dict[str, Any]], axis: str, score_name: str, stratified: bool) -> dict[str, Any]:
    n = len(rows)
    all_indices = np.arange(n, dtype=np.int64)
    out: dict[str, Any] = {}
    for target in TARGETS:
        fold_results = []
        for seed in SEEDS:
            rng = np.random.default_rng(seed)
            perm = rng.permutation(all_indices)
            cal_idx = perm[: n // 2]
            eval_idx = perm[n // 2 :]
            if stratified:
                keys: list[Any] = BINS
                score_map = gold_scores(rows, cal_idx, score_name, axis)
                tau = thresholds(score_map, target, keys)
            else:
                score_map = gold_scores(rows, cal_idx, score_name, None)
                global_tau = thresholds(score_map, target, ["all"])["all"]
                tau = {key: global_tau for key in BINS}
            fold_results.append(eval_entities(rows, eval_idx, score_name, axis, tau))
        out[str(target)] = aggregate_fold_stats(fold_results)
    return out


def class_cross_table(rows: list[dict[str, Any]], axis: str, score_name: str = "nc1") -> dict[str, Any]:
    n = len(rows)
    all_indices = np.arange(n, dtype=np.int64)
    target = 0.95
    per_cell = {
        f"{bin_key}:{ent_type}": {"coverage": [], "size": [], "n_entities": [], "cal_n": []}
        for bin_key in BINS
        for ent_type in ENTITY_TYPES
    }
    for seed in SEEDS:
        rng = np.random.default_rng(seed)
        perm = rng.permutation(all_indices)
        cal_idx = perm[: n // 2]
        eval_idx = perm[n // 2 :]
        keys = [(bin_key, ent_type) for bin_key in BINS for ent_type in ENTITY_TYPES]
        score_map = gold_scores(rows, cal_idx, score_name, axis, class_conditioned=True)
        tau = thresholds(score_map, target, keys)
        result = eval_entities(rows, eval_idx, score_name, axis, tau, class_conditioned=True)["by_class"]
        for bin_key, ent_type in keys:
            cell = f"{bin_key}:{ent_type}"
            per_cell[cell]["coverage"].append(result[cell]["coverage"])
            per_cell[cell]["size"].append(result[cell]["size"])
            per_cell[cell]["n_entities"].append(float(result[cell]["n_entities"]))
            per_cell[cell]["cal_n"].append(float(len(score_map.get((bin_key, ent_type), []))))
    return {
        cell: {
            "coverage": mean_std(vals["coverage"]),
            "size": mean_std(vals["size"]),
            "n_entities": mean_std(vals["n_entities"]),
            "cal_n": mean_std(vals["cal_n"]),
        }
        for cell, vals in per_cell.items()
    }


def deviation_summary(table_unstrat: dict[str, Any], table_strat: dict[str, Any], target: str) -> dict[str, Any]:
    desired = float(target)
    before = {key: abs(table_unstrat[target][key]["coverage"]["mean"] - desired) for key in BINS}
    after = {key: abs(table_strat[target][key]["coverage"]["mean"] - desired) for key in BINS}
    return {
        "before": before,
        "after": after,
        "max_before": max(before.values()),
        "max_after": max(after.values()),
    }


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    rows = load_jsonl(root / "cache/umt_t15_test.jsonl")
    dev_rows = load_jsonl(root / "cache/umt_t15_dev.jsonl")
    precompute(rows)
    rel_bins = json.loads((root / "cache/rel_bins_t15_dev.json").read_text(encoding="utf-8"))["rel_clip"]["three_bins"]
    rel_bounds = (float(rel_bins["q33"]), float(rel_bins["q67"]))
    v_values = np.array([float(row["v_delta"]) for row in dev_rows], dtype=np.float64)
    v_bounds = (float(np.quantile(v_values, 1.0 / 3.0)), float(np.quantile(v_values, 2.0 / 3.0)))
    add_bins(rows, rel_bounds, v_bounds)

    payload = {
        "bounds": {
            "rel_clip": {"q33": rel_bounds[0], "q67": rel_bounds[1]},
            "v_delta": {"q33": v_bounds[0], "q67": v_bounds[1]},
        },
        "rel_clip": {
            "nc1_unstratified": run_table(rows, "rel_clip", "nc1", stratified=False),
            "nc1_mondrian": run_table(rows, "rel_clip", "nc1", stratified=True),
            "nc_cm_unstratified": run_table(rows, "rel_clip", "nc_cm", stratified=False),
            "nc_cm_mondrian": run_table(rows, "rel_clip", "nc_cm", stratified=True),
        },
        "v_delta": {
            "nc1_unstratified": run_table(rows, "v_delta", "nc1", stratified=False),
            "nc1_mondrian": run_table(rows, "v_delta", "nc1", stratified=True),
            "nc_cm_unstratified": run_table(rows, "v_delta", "nc_cm", stratified=False),
            "nc_cm_mondrian": run_table(rows, "v_delta", "nc_cm", stratified=True),
        },
        "rel_clip_class_cross_nc1": class_cross_table(rows, "rel_clip", "nc1"),
    }
    payload["rel_clip"]["nc1_deviation_095"] = deviation_summary(
        payload["rel_clip"]["nc1_unstratified"],
        payload["rel_clip"]["nc1_mondrian"],
        "0.95",
    )
    payload["rel_clip"]["nc_cm_deviation_095"] = deviation_summary(
        payload["rel_clip"]["nc_cm_unstratified"],
        payload["rel_clip"]["nc_cm_mondrian"],
        "0.95",
    )
    print(json.dumps(payload, ensure_ascii=False))

    print("\nMiscoverage structure at target=0.95")
    print("axis\tscore\tmode\tbin\tcoverage\tsize\tn")
    for axis in ["rel_clip", "v_delta"]:
        for score_key in ["nc1", "nc_cm"]:
            for mode in ["unstratified", "mondrian"]:
                table = payload[axis][f"{score_key}_{mode}"]["0.95"]
                for bin_key in BINS:
                    item = table[bin_key]
                    print(f"{axis}\t{score_key}\t{mode}\t{bin_key}\t{fmt(item['coverage'])}\t{fmt(item['size'], 2)}\t{fmt(item['n_entities'], 1)}")

    print("\nRel_clip nc1 Fig data")
    print("target\tmode\tbin\tcoverage\tsize")
    for target in [str(t) for t in TARGETS]:
        for mode in ["unstratified", "mondrian"]:
            table = payload["rel_clip"][f"nc1_{mode}"][target]
            for bin_key in BINS:
                item = table[bin_key]
                print(f"{target}\t{mode}\t{bin_key}\t{fmt(item['coverage'])}\t{fmt(item['size'], 2)}")

    print("\nRel_clip nc_cm Fig data")
    print("target\tmode\tbin\tcoverage\tsize")
    for target in [str(t) for t in TARGETS]:
        for mode in ["unstratified", "mondrian"]:
            table = payload["rel_clip"][f"nc_cm_{mode}"][target]
            for bin_key in BINS:
                item = table[bin_key]
                print(f"{target}\t{mode}\t{bin_key}\t{fmt(item['coverage'])}\t{fmt(item['size'], 2)}")

    print("\nDeviation at target=0.95")
    print(json.dumps({
        "rel_clip_nc1": payload["rel_clip"]["nc1_deviation_095"],
        "rel_clip_nc_cm": payload["rel_clip"]["nc_cm_deviation_095"],
    }, ensure_ascii=False, indent=2))

    print("\nRel_clip x class nc1 target=0.95")
    print("cell\tcoverage\tsize\tn_eval\tcal_n")
    for cell, item in payload["rel_clip_class_cross_nc1"].items():
        print(f"{cell}\t{fmt(item['coverage'])}\t{fmt(item['size'], 2)}\t{fmt(item['n_entities'], 1)}\t{fmt(item['cal_n'], 1)}")


if __name__ == "__main__":
    main()
