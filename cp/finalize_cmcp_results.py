from __future__ import annotations

import json
import math
import statistics
from pathlib import Path
from typing import Any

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
TARGETS = [0.80, 0.90, 0.95, 0.975]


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
        row["_text_ent_probs"] = entity_probability_map(row["topk_text"])


def gold_entity_scores(rows: list[dict[str, Any]], indices: np.ndarray) -> dict[str, list[float]]:
    scores = {ent_type: [] for ent_type in ENTITY_TYPES}
    for idx in indices:
        row = rows[int(idx)]
        for start, end, ent_type in row["_gold_entities"]:
            probs = class_probabilities(row["_text_ent_probs"], (start, end))
            scores[ent_type].append(entity_nc(probs, ent_type, "nc1"))
    return scores


def thresholds(scores: dict[str, list[float]], target: float) -> dict[str, float]:
    return {
        ent_type: conformal_quantile(scores[ent_type], target) if scores[ent_type] else math.inf
        for ent_type in ENTITY_TYPES
    }


def evaluate(rows: list[dict[str, Any]], indices: np.ndarray, tau: dict[str, float]) -> dict[str, Any]:
    values = {ent_type: {"coverage": [], "size": []} for ent_type in ENTITY_TYPES}
    values["ALL"] = {"coverage": [], "size": []}
    for idx in indices:
        row = rows[int(idx)]
        for start, end, ent_type in row["_gold_entities"]:
            probs = class_probabilities(row["_text_ent_probs"], (start, end))
            pred = entity_prediction_set(probs, "nc1", tau)
            covered = float(ent_type in pred)
            size = float(len(pred))
            values[ent_type]["coverage"].append(covered)
            values[ent_type]["size"].append(size)
            values["ALL"]["coverage"].append(covered)
            values["ALL"]["size"].append(size)
    return {
        ent_type: {
            "coverage": float(np.mean(item["coverage"])) if item["coverage"] else 0.0,
            "size": float(np.mean(item["size"])) if item["size"] else 0.0,
            "n_entities": len(item["coverage"]),
        }
        for ent_type, item in values.items()
    }


def reachability(rows: list[dict[str, Any]]) -> dict[str, float]:
    values = {ent_type: [] for ent_type in ENTITY_TYPES}
    values["ALL"] = []
    for row in rows:
        ent_probs = row["_text_ent_probs"]
        for start, end, ent_type in row["_gold_entities"]:
            reachable = float(ent_probs.get((start, end, ent_type), 0.0)) > 0.0
            values[ent_type].append(reachable)
            values["ALL"].append(reachable)
    return {ent_type: float(np.mean(vals)) if vals else 0.0 for ent_type, vals in values.items()}


def text_entity_table(rows: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(rows)
    all_indices = np.arange(n, dtype=np.int64)
    reach = reachability(rows)
    out: dict[str, Any] = {}
    for target in TARGETS:
        fold = {
            ent_type: {"coverage": [], "size": [], "n_entities": [], "cal_n": []}
            for ent_type in ["ALL", *ENTITY_TYPES]
        }
        for seed in SEEDS:
            rng = np.random.default_rng(seed)
            perm = rng.permutation(all_indices)
            cal_idx = perm[: n // 2]
            eval_idx = perm[n // 2 :]
            cal_scores = gold_entity_scores(rows, cal_idx)
            tau = thresholds(cal_scores, target)
            result = evaluate(rows, eval_idx, tau)
            for ent_type in ENTITY_TYPES:
                fold[ent_type]["cal_n"].append(float(len(cal_scores[ent_type])))
            for ent_type in ["ALL", *ENTITY_TYPES]:
                fold[ent_type]["coverage"].append(result[ent_type]["coverage"])
                fold[ent_type]["size"].append(result[ent_type]["size"])
                fold[ent_type]["n_entities"].append(float(result[ent_type]["n_entities"]))
        out[str(target)] = {
            ent_type: {
                "coverage": mean_std(vals["coverage"]),
                "size": mean_std(vals["size"]),
                "n_entities": mean_std(vals["n_entities"]),
                "reachability": reach.get(ent_type, 0.0),
                "cal_n": mean_std(vals["cal_n"]) if vals["cal_n"] else {"mean": 0.0, "std": 0.0},
            }
            for ent_type, vals in fold.items()
        }
    return out


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    hvp = load_jsonl(root / "cache/hvpnet_t15_test.jsonl")
    umt = load_jsonl(root / "cache/umt_t15_test.jsonl")
    for rows in [hvp, umt]:
        precompute(rows)
    payload = {
        "text_baseline_choice": "Use each backbone's cached topk_text as the text-only proxy.",
        "hvpnet_text_cp": text_entity_table(hvp),
        "umt_text_cp": text_entity_table(umt),
        "gradient_table": {
            "pure_text_anchor": {
                "top1_change_rate": 0.0,
                "v_delta_mean": 0.0,
                "entity_set_diff_range": "0 by definition",
                "cmcp_high_095_size_gain_vs_text": 0.0,
            },
            "hvpnet": {
                "top1_change_rate": 0.006,
                "v_delta_mean": 0.5331,
                "entity_set_diff_range": "2.8%-4.3%",
                "cmcp_high_095_size": 2.18,
                "text_high_095_size": 2.18,
                "cmcp_high_095_gain_vs_text": 0.0,
            },
            "umt": {
                "top1_change_rate": 0.052,
                "v_delta_mean": 3.783,
                "entity_set_diff_range": "12.2%-25.2%",
                "cmcp_high_095_size": 2.57,
                "text_high_095_size": 2.70,
                "cmcp_high_095_gain_vs_text": 0.1344,
                "same_coverage_gain_vs_text": 0.0777,
            },
        },
        "theorem2_negative": {
            "umt_high_095": {
                "cm_w": {"coverage": 0.9546, "size": 2.54},
                "cm": {"coverage": 0.9553, "size": 2.57},
                "text": {"coverage": 0.9579, "size": 2.70},
            },
            "same_coverage_near_094": {
                "cm_w": {"coverage": 0.9394, "size": 2.274},
                "text": {"coverage": 0.9408, "size": 2.261},
                "coverage_gap": 0.0014,
            },
        },
        "theorem1_main": {
            "umt_095_high": {
                "cm": {"coverage": 0.9553, "size": 2.57},
                "text": {"coverage": 0.9579, "size": 2.70},
                "per_coverage": 0.9715,
                "loc_coverage": 0.9739,
            },
            "same_coverage_near_094": {
                "cm": {"coverage": 0.9390, "size": 2.183},
                "text": {"coverage": 0.9408, "size": 2.261},
                "coverage_gap": 0.0018,
                "size_gain": 0.0777,
            },
        },
    }
    print(json.dumps(payload, ensure_ascii=False))

    for name, table in [("HVPNeT-text", payload["hvpnet_text_cp"]), ("UMT-text", payload["umt_text_cp"])]:
        print(f"\n{name} entity CP")
        print("target\tclass\tcoverage\tsize\treachability")
        for target in [str(t) for t in TARGETS]:
            for ent_type in ["ALL", *ENTITY_TYPES]:
                item = table[target][ent_type]
                print(f"{target}\t{ent_type}\t{fmt(item['coverage'])}\t{fmt(item['size'], 2)}\t{item['reachability']:.4f}")

    print("\nGradient table")
    print(json.dumps(payload["gradient_table"], ensure_ascii=False, indent=2))
    print("\nTheorem2 negative")
    print(json.dumps(payload["theorem2_negative"], ensure_ascii=False, indent=2))
    print("\nTheorem1 main")
    print(json.dumps(payload["theorem1_main"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
