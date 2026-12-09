from __future__ import annotations

import json
import math
import statistics
from collections import defaultdict
from pathlib import Path
from typing import Any, Callable

import numpy as np

try:
    from cp.cmcp_entity import ENTITY_TYPES, class_probabilities, entity_probability_map
    from cp.cp_core import conformal_quantile
    from cp.entity_cp import entity_nc, entity_prediction_set
except ModuleNotFoundError:
    from cmcp_entity import ENTITY_TYPES, class_probabilities, entity_probability_map
    from cp_core import conformal_quantile
    from entity_cp import entity_nc, entity_prediction_set


SEEDS = [20260701 + idx for idx in range(20)]
BINS3 = ["low", "mid", "high"]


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


def rankdata(values: list[float]) -> list[float]:
    order = sorted(range(len(values)), key=lambda idx: values[idx])
    ranks = [0.0] * len(values)
    i = 0
    while i < len(order):
        j = i + 1
        while j < len(order) and values[order[j]] == values[order[i]]:
            j += 1
        rank = (i + 1 + j) / 2.0
        for pos in range(i, j):
            ranks[order[pos]] = rank
        i = j
    return ranks


def spearman(x: list[float], y: list[float]) -> float:
    if len(x) < 2:
        return 0.0
    rx = np.array(rankdata(x), dtype=np.float64)
    ry = np.array(rankdata(y), dtype=np.float64)
    if float(np.std(rx)) == 0.0 or float(np.std(ry)) == 0.0:
        return 0.0
    return float(np.corrcoef(rx, ry)[0, 1])


def precompute(rows: list[dict[str, Any]]) -> None:
    for row in rows:
        row["_gold_entities"] = [tuple(item) for item in row["gold_entities"]]
        row["_mm_ent_probs"] = entity_probability_map(row["topk_mm"])


def bin_by_quantiles(values: list[float]) -> tuple[float, float]:
    arr = np.array(values, dtype=np.float64)
    return float(np.quantile(arr, 1.0 / 3.0)), float(np.quantile(arr, 2.0 / 3.0))


def assign_3bin(value: float, q33: float, q67: float) -> str:
    if value <= q33:
        return "low"
    if value <= q67:
        return "mid"
    return "high"


def len_bin(row: dict[str, Any]) -> str:
    sent_len = int(row["sent_len"])
    if sent_len <= 10:
        return "1-10"
    if sent_len <= 20:
        return "11-20"
    return "21+"


def rank_bin(row: dict[str, Any]) -> str:
    rank = int(row["gold_rank_mm"])
    if rank == 1:
        return "1"
    if 2 <= rank <= 8:
        return "2-8"
    return "9+"


def gold_scores(rows: list[dict[str, Any]], indices: np.ndarray, bin_fn: Callable[[dict[str, Any]], str] | None) -> dict[str, list[float]]:
    scores: dict[str, list[float]] = defaultdict(list)
    for idx in indices:
        row = rows[int(idx)]
        key = "all" if bin_fn is None else bin_fn(row)
        for start, end, ent_type in row["_gold_entities"]:
            probs = class_probabilities(row["_mm_ent_probs"], (start, end))
            scores[key].append(entity_nc(probs, ent_type, "nc1"))
    return scores


def thresholds(scores: dict[str, list[float]], target: float, keys: list[str]) -> dict[str, float]:
    return {key: conformal_quantile(scores[key], target) if scores.get(key) else math.inf for key in keys}


def evaluate(
    rows: list[dict[str, Any]],
    indices: np.ndarray,
    bin_fn: Callable[[dict[str, Any]], str],
    tau: dict[str, float],
) -> dict[str, dict[str, float]]:
    values: dict[str, dict[str, list[float]]] = defaultdict(lambda: {"coverage": [], "size": []})
    for idx in indices:
        row = rows[int(idx)]
        key = bin_fn(row)
        for start, end, ent_type in row["_gold_entities"]:
            span = (start, end)
            probs = class_probabilities(row["_mm_ent_probs"], span)
            pred = entity_prediction_set(probs, "nc1", {label: tau[key] for label in ENTITY_TYPES})
            values[key]["coverage"].append(float(ent_type in pred))
            values[key]["size"].append(float(len(pred)))
    return {
        key: {
            "coverage": float(np.mean(item["coverage"])) if item["coverage"] else 0.0,
            "size": float(np.mean(item["size"])) if item["size"] else 0.0,
            "n_entities": len(item["coverage"]),
        }
        for key, item in values.items()
    }


def mondrian_improvement(rows: list[dict[str, Any]], bin_fn: Callable[[dict[str, Any]], str], keys: list[str]) -> dict[str, Any]:
    n = len(rows)
    target = 0.95
    indices = np.arange(n, dtype=np.int64)
    before_folds = []
    after_folds = []
    for seed in SEEDS:
        rng = np.random.default_rng(seed)
        perm = rng.permutation(indices)
        cal_idx = perm[: n // 2]
        eval_idx = perm[n // 2 :]
        global_tau = thresholds(gold_scores(rows, cal_idx, None), target, ["all"])["all"]
        before = evaluate(rows, eval_idx, bin_fn, {key: global_tau for key in keys})
        strat_tau = thresholds(gold_scores(rows, cal_idx, bin_fn), target, keys)
        after = evaluate(rows, eval_idx, bin_fn, strat_tau)
        before_folds.append(before)
        after_folds.append(after)

    def aggregate(folds: list[dict[str, dict[str, float]]]) -> dict[str, Any]:
        out = {}
        for key in keys:
            out[key] = {
                "coverage": mean_std([fold.get(key, {}).get("coverage", 0.0) for fold in folds]),
                "size": mean_std([fold.get(key, {}).get("size", 0.0) for fold in folds]),
                "n_entities": mean_std([float(fold.get(key, {}).get("n_entities", 0)) for fold in folds]),
            }
        return out

    before = aggregate(before_folds)
    after = aggregate(after_folds)
    before_dev = {key: abs(before[key]["coverage"]["mean"] - target) for key in keys}
    after_dev = {key: abs(after[key]["coverage"]["mean"] - target) for key in keys}
    return {
        "before": before,
        "after": after,
        "max_dev_before": max(before_dev.values()),
        "max_dev_after": max(after_dev.values()),
        "deviation_by_bin_before": before_dev,
        "deviation_by_bin_after": after_dev,
    }


def controlled_vdelta_splits(rows: list[dict[str, Any]]) -> dict[str, Any]:
    len_counts = {key: sum(1 for row in rows if len_bin(row) == key) for key in ["1-10", "11-20", "21+"]}
    selected_len = max(len_counts, key=len_counts.get)
    rank_counts = {key: sum(1 for row in rows if rank_bin(row) == key) for key in ["1", "2-8", "9+"]}

    def eval_subset(subset_indices: list[int], label: str) -> dict[str, Any]:
        vals = [float(rows[idx]["v_delta"]) for idx in subset_indices]
        median = float(np.median(vals))
        keys = ["low", "high"]

        def two_bin(row: dict[str, Any]) -> str:
            return "low" if float(row["v_delta"]) <= median else "high"

        # Keep calibration global, evaluate only within the controlled subset.
        n = len(rows)
        all_indices = np.arange(n, dtype=np.int64)
        subset_set = set(subset_indices)
        target = 0.95
        fold_values = {key: {"coverage": [], "size": [], "n_entities": []} for key in keys}
        for seed in SEEDS:
            rng = np.random.default_rng(seed)
            perm = rng.permutation(all_indices)
            cal_idx = perm[: n // 2]
            eval_idx = np.array([idx for idx in perm[n // 2 :] if int(idx) in subset_set], dtype=np.int64)
            global_tau = thresholds(gold_scores(rows, cal_idx, None), target, ["all"])["all"]
            result = evaluate(rows, eval_idx, two_bin, {key: global_tau for key in keys})
            for key in keys:
                fold_values[key]["coverage"].append(result.get(key, {}).get("coverage", 0.0))
                fold_values[key]["size"].append(result.get(key, {}).get("size", 0.0))
                fold_values[key]["n_entities"].append(float(result.get(key, {}).get("n_entities", 0)))
        return {
            "label": label,
            "n_samples": len(subset_indices),
            "v_delta_median": median,
            "bins": {
                key: {
                    "coverage": mean_std(vals["coverage"]),
                    "size": mean_std(vals["size"]),
                    "n_entities": mean_std(vals["n_entities"]),
                }
                for key, vals in fold_values.items()
            },
        }

    len_subset = [idx for idx, row in enumerate(rows) if len_bin(row) == selected_len]
    rank1_subset = [idx for idx, row in enumerate(rows) if rank_bin(row) == "1"]
    return {
        "sent_len_counts": len_counts,
        "selected_sent_len_bin": selected_len,
        "sent_len_control": eval_subset(len_subset, f"sent_len={selected_len}"),
        "gold_rank_counts": rank_counts,
        "gold_rank1_control": eval_subset(rank1_subset, "gold_rank=1"),
    }


def model_report(name: str, rows: list[dict[str, Any]]) -> dict[str, Any]:
    precompute(rows)
    vq = bin_by_quantiles([float(row["v_delta"]) for row in rows])
    for row in rows:
        row["_v_delta_bin"] = assign_3bin(float(row["v_delta"]), *vq)
    report = {
        "spearman": {
            "v_delta_sent_len": spearman([float(row["v_delta"]) for row in rows], [float(row["sent_len"]) for row in rows]),
            "v_delta_gold_rank": spearman(
                [float(row["v_delta"]) for row in rows],
                [float(row["gold_rank_mm"] if int(row["gold_rank_mm"]) > 0 else 501) for row in rows],
            ),
            "v_delta_top1_p": spearman([float(row["v_delta"]) for row in rows], [float(row["topk_mm"][0]["p"]) for row in rows]),
        },
        "controlled": controlled_vdelta_splits(rows),
        "mondrian": {
            "v_delta": mondrian_improvement(rows, lambda row: row["_v_delta_bin"], BINS3),
            "sent_len": mondrian_improvement(rows, len_bin, ["1-10", "11-20", "21+"]),
            "gold_rank": mondrian_improvement(rows, rank_bin, ["1", "2-8", "9+"]),
        },
    }
    report["name"] = name
    report["v_delta_bounds"] = {"q33": vq[0], "q67": vq[1]}
    return report


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    payload = {
        "umt": model_report("umt", load_jsonl(root / "cache/umt_t15_test.jsonl")),
        "hvpnet": model_report("hvpnet", load_jsonl(root / "cache/hvpnet_t15_test.jsonl")),
    }
    print(json.dumps(payload, ensure_ascii=False))

    print("\nSpearman")
    print("model\tv_delta~sent_len\tv_delta~gold_rank\tv_delta~top1_p")
    for model in ["umt", "hvpnet"]:
        sp = payload[model]["spearman"]
        print(f"{model}\t{sp['v_delta_sent_len']:.4f}\t{sp['v_delta_gold_rank']:.4f}\t{sp['v_delta_top1_p']:.4f}")

    print("\nControlled v_delta splits at target=0.95")
    print("model\tcontrol\tvbin\tcoverage\tsize\tn_entities")
    for model in ["umt", "hvpnet"]:
        for key in ["sent_len_control", "gold_rank1_control"]:
            item = payload[model]["controlled"][key]
            for vbin in ["low", "high"]:
                vals = item["bins"][vbin]
                print(f"{model}\t{item['label']}\t{vbin}\t{fmt(vals['coverage'])}\t{fmt(vals['size'], 2)}\t{fmt(vals['n_entities'], 1)}")

    print("\nMondrian max deviation improvement")
    print("model\taxis\tbefore\tafter")
    for model in ["umt", "hvpnet"]:
        for axis in ["v_delta", "sent_len", "gold_rank"]:
            vals = payload[model]["mondrian"][axis]
            print(f"{model}\t{axis}\t{vals['max_dev_before']:.4f}\t{vals['max_dev_after']:.4f}")

    print("\nDetailed UMT Mondrian")
    print(json.dumps(payload["umt"]["mondrian"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
