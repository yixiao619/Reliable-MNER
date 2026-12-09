from __future__ import annotations

import json
import math
import statistics
from pathlib import Path
from typing import Any

import numpy as np

try:
    from cp.cmcp_entity import (
        CMCPScoreName,
        ENTITY_TYPES,
        class_probabilities,
        cmcp_nc,
        entity_probability_map,
        prediction_set,
    )
    from cp.cp_core import conformal_quantile
except ModuleNotFoundError:
    from cmcp_entity import (
        CMCPScoreName,
        ENTITY_TYPES,
        class_probabilities,
        cmcp_nc,
        entity_probability_map,
        prediction_set,
    )
    from cp_core import conformal_quantile


SEEDS = [20260701 + idx for idx in range(20)]
TARGETS = [0.90, 0.95]
SCORES: list[CMCPScoreName] = ["cm", "text", "mm"]
DOMAINS = ["all", "high_v_delta", "low_v_delta"]


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def mean_std(values: list[float]) -> dict[str, float]:
    return {
        "mean": statistics.mean(values) if values else 0.0,
        "std": statistics.pstdev(values) if len(values) > 1 else 0.0,
    }


def precompute(rows: list[dict[str, Any]]) -> None:
    for row in rows:
        row["_gold_entities"] = [tuple(item) for item in row["gold_entities"]]
        row["_mm_ent_probs"] = entity_probability_map(row["topk_mm"])
        row["_text_ent_probs"] = entity_probability_map(row["topk_text"])


def domain_indices(rows: list[dict[str, Any]]) -> dict[str, np.ndarray]:
    values = np.array([float(row["v_delta"]) for row in rows], dtype=np.float64)
    lo = float(np.quantile(values, 1.0 / 3.0))
    hi = float(np.quantile(values, 2.0 / 3.0))
    return {
        "all": np.arange(len(rows)),
        "high_v_delta": np.flatnonzero(values >= hi),
        "low_v_delta": np.flatnonzero(values <= lo),
        "_bounds": np.array([lo, hi], dtype=np.float64),
    }


def gold_scores(rows: list[dict[str, Any]], indices: np.ndarray, score_name: CMCPScoreName) -> dict[str, list[float]]:
    scores: dict[str, list[float]] = {ent_type: [] for ent_type in ENTITY_TYPES}
    for idx in indices:
        row = rows[int(idx)]
        for start, end, ent_type in row["_gold_entities"]:
            probs_mm = class_probabilities(row["_mm_ent_probs"], (start, end))
            probs_text = class_probabilities(row["_text_ent_probs"], (start, end))
            scores[ent_type].append(cmcp_nc(probs_mm[ent_type], probs_text[ent_type], score_name))
    return scores


def calibrate(scores: dict[str, list[float]], target: float) -> dict[str, float]:
    return {
        ent_type: conformal_quantile(scores[ent_type], target) if scores[ent_type] else math.inf
        for ent_type in ENTITY_TYPES
    }


def evaluate(
    rows: list[dict[str, Any]],
    indices: np.ndarray,
    score_name: CMCPScoreName,
    thresholds: dict[str, float],
) -> dict[str, dict[str, float]]:
    values = {ent_type: {"coverage": [], "size": []} for ent_type in ENTITY_TYPES}
    values["ALL"] = {"coverage": [], "size": []}
    for idx in indices:
        row = rows[int(idx)]
        for start, end, ent_type in row["_gold_entities"]:
            probs_mm = class_probabilities(row["_mm_ent_probs"], (start, end))
            probs_text = class_probabilities(row["_text_ent_probs"], (start, end))
            pred = prediction_set(probs_mm, probs_text, score_name, thresholds)
            covered = ent_type in pred
            size = len(pred)
            values[ent_type]["coverage"].append(float(covered))
            values[ent_type]["size"].append(float(size))
            values["ALL"]["coverage"].append(float(covered))
            values["ALL"]["size"].append(float(size))
    return {
        ent_type: {
            "coverage": float(np.mean(item["coverage"])) if item["coverage"] else 0.0,
            "size": float(np.mean(item["size"])) if item["size"] else 0.0,
            "n_entities": len(item["coverage"]),
        }
        for ent_type, item in values.items()
    }


def table(rows: list[dict[str, Any]]) -> dict[str, Any]:
    domains = domain_indices(rows)
    all_indices = domains["all"]
    output: dict[str, Any] = {}
    for target in TARGETS:
        output[str(target)] = {}
        for domain in DOMAINS:
            domain_set = set(int(i) for i in domains[domain])
            output[str(target)][domain] = {}
            for score_name in SCORES:
                fold_values = {
                    ent_type: {"coverage": [], "size": [], "n_entities": []}
                    for ent_type in ["ALL", *ENTITY_TYPES]
                }
                for seed in SEEDS:
                    rng = np.random.default_rng(seed)
                    perm = rng.permutation(all_indices)
                    cal_idx = perm[: len(rows) // 2]
                    eval_idx = np.array([idx for idx in perm[len(rows) // 2 :] if int(idx) in domain_set], dtype=np.int64)
                    thresholds = calibrate(gold_scores(rows, cal_idx, score_name), target)
                    result = evaluate(rows, eval_idx, score_name, thresholds)
                    for ent_type in ["ALL", *ENTITY_TYPES]:
                        if result[ent_type]["n_entities"] > 0:
                            fold_values[ent_type]["coverage"].append(result[ent_type]["coverage"])
                            fold_values[ent_type]["size"].append(result[ent_type]["size"])
                            fold_values[ent_type]["n_entities"].append(float(result[ent_type]["n_entities"]))
                output[str(target)][domain][score_name] = {
                    ent_type: {
                        "coverage": mean_std(vals["coverage"]),
                        "size": mean_std(vals["size"]),
                        "n_entities": mean_std(vals["n_entities"]),
                    }
                    for ent_type, vals in fold_values.items()
                }
    values = [float(row["v_delta"]) for row in rows]
    lo, hi = [float(x) for x in domains["_bounds"]]
    output["domains"] = {
        "all": {"n_samples": len(rows), "v_delta_min": min(values), "v_delta_max": max(values)},
        "high_v_delta": {
            "n_samples": len(domains["high_v_delta"]),
            "v_delta_min": min(float(rows[int(i)]["v_delta"]) for i in domains["high_v_delta"]),
            "v_delta_max": max(float(rows[int(i)]["v_delta"]) for i in domains["high_v_delta"]),
            "threshold": hi,
        },
        "low_v_delta": {
            "n_samples": len(domains["low_v_delta"]),
            "v_delta_min": min(float(rows[int(i)]["v_delta"]) for i in domains["low_v_delta"]),
            "v_delta_max": max(float(rows[int(i)]["v_delta"]) for i in domains["low_v_delta"]),
            "threshold": lo,
        },
    }
    return output


def high_v_delta_samples(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    idxs = sorted(range(len(rows)), key=lambda idx: float(rows[idx]["v_delta"]), reverse=True)
    cal_idx = np.arange(len(rows) // 2)
    thresholds = {
        score_name: calibrate(gold_scores(rows, cal_idx, score_name), 0.95)
        for score_name in SCORES
    }
    out = []
    for idx in idxs:
        row = rows[idx]
        if not row["_gold_entities"]:
            continue
        start, end, ent_type = row["_gold_entities"][0]
        probs_mm = class_probabilities(row["_mm_ent_probs"], (start, end))
        probs_text = class_probabilities(row["_text_ent_probs"], (start, end))
        out.append(
            {
                "id": row["id"],
                "v_delta": float(row["v_delta"]),
                "span": [start, end],
                "span_tokens": row["tokens"][start : end + 1],
                "true_type": ent_type,
                "p_mm": probs_mm,
                "p_text": probs_text,
                "scores": {
                    score_name: {
                        label: cmcp_nc(probs_mm[label], probs_text[label], score_name)
                        for label in ENTITY_TYPES
                    }
                    for score_name in SCORES
                },
                "sets": {
                    score_name: sorted(prediction_set(probs_mm, probs_text, score_name, thresholds[score_name]))
                    for score_name in SCORES
                },
            }
        )
        if len(out) == 3:
            return out
    return out


def fmt(stat: dict[str, float], digits: int = 4) -> str:
    return f"{stat['mean']:.{digits}f}±{stat['std']:.{digits}f}"


def print_table(name: str, data: dict[str, Any]) -> None:
    print(f"\n{name} domain bounds")
    print(json.dumps(data["domains"], ensure_ascii=False))
    print(f"\n{name} CMCP table")
    print("target\tdomain\tscore\tclass\tcoverage\tsize\tn_entities")
    for target in [str(t) for t in TARGETS]:
        for domain in DOMAINS:
            for score_name in SCORES:
                for ent_type in ["ALL", *ENTITY_TYPES]:
                    item = data[target][domain][score_name][ent_type]
                    print(
                        f"{target}\t{domain}\t{score_name}\t{ent_type}\t"
                        f"{fmt(item['coverage'])}\t{fmt(item['size'], 2)}\t{fmt(item['n_entities'], 1)}"
                    )


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    umt = load_jsonl(root / "cache/umt_t15_test.jsonl")
    hvp = load_jsonl(root / "cache/hvpnet_t15_test.jsonl")
    precompute(umt)
    precompute(hvp)
    payload = {
        "umt": table(umt),
        "hvpnet": table(hvp),
        "umt_high_v_delta_samples": high_v_delta_samples(umt),
    }
    print(json.dumps(payload, ensure_ascii=False))
    print_table("UMT", payload["umt"])
    print_table("HVPNeT", payload["hvpnet"])
    print("\nUMT high-v_delta sample checks")
    print(json.dumps(payload["umt_high_v_delta_samples"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
