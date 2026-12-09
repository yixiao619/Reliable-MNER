from __future__ import annotations

import json
import math
import statistics
from pathlib import Path
from typing import Any, Callable

import numpy as np

try:
    from cp.cmcp_entity import (
        CMCPScoreName,
        ENTITY_TYPES,
        class_probabilities,
        cmcp_nc,
        entity_probability_map,
        prediction_set,
        weighted_cmcp_nc,
        weighted_prediction_set,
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
        weighted_cmcp_nc,
        weighted_prediction_set,
    )
    from cp_core import conformal_quantile


SEEDS = [20260701 + idx for idx in range(20)]
TARGETS = [0.90, 0.95]
SCORES = ["cm_w", "cm", "text"]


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


def beta_bounds(rows: list[dict[str, Any]], q_low: float = 0.0, q_high: float = 1.0) -> tuple[float, float]:
    values = np.array([float(row["v_delta"]) for row in rows], dtype=np.float64)
    lo = float(np.quantile(values, q_low))
    hi = float(np.quantile(values, q_high))
    if hi <= lo:
        hi = lo + 1e-12
    return lo, hi


def make_beta_fn(bounds: tuple[float, float], mapping: str) -> Callable[[float], float]:
    lo, hi = bounds

    def norm(value: float) -> float:
        return min(1.0, max(0.0, (value - lo) / (hi - lo)))

    def beta(value: float) -> float:
        u = norm(value)
        if mapping == "linear":
            g = u
        elif mapping == "sqrt":
            g = math.sqrt(u)
        elif mapping == "square":
            g = u * u
        elif mapping == "step_top33":
            g = 1.0 if u >= 2.0 / 3.0 else 0.0
        else:
            raise ValueError(f"unknown beta mapping: {mapping}")
        return 0.5 + 0.5 * g

    return beta


def domains(rows: list[dict[str, Any]]) -> dict[str, np.ndarray]:
    values = np.array([float(row["v_delta"]) for row in rows], dtype=np.float64)
    lo = float(np.quantile(values, 1.0 / 3.0))
    hi = float(np.quantile(values, 2.0 / 3.0))
    return {
        "all": np.arange(len(rows), dtype=np.int64),
        "high": np.flatnonzero(values >= hi).astype(np.int64),
        "low": np.flatnonzero(values <= lo).astype(np.int64),
        "_bounds": np.array([lo, hi], dtype=np.float64),
    }


def score_for(
    probs_mm: dict[str, float],
    probs_text: dict[str, float],
    ent_type: str,
    score_name: str,
    beta: float,
) -> float:
    if score_name == "cm_w":
        return weighted_cmcp_nc(probs_mm[ent_type], probs_text[ent_type], beta)
    return cmcp_nc(probs_mm[ent_type], probs_text[ent_type], score_name)  # type: ignore[arg-type]


def pred_for(
    probs_mm: dict[str, float],
    probs_text: dict[str, float],
    score_name: str,
    beta: float,
    tau: dict[str, float],
) -> set[str]:
    if score_name == "cm_w":
        return weighted_prediction_set(probs_mm, probs_text, beta, tau)
    return prediction_set(probs_mm, probs_text, score_name, tau)  # type: ignore[arg-type]


def gold_scores(
    rows: list[dict[str, Any]],
    indices: np.ndarray,
    score_name: str,
    beta_fn: Callable[[float], float],
) -> dict[str, list[float]]:
    scores = {ent_type: [] for ent_type in ENTITY_TYPES}
    for idx in indices:
        row = rows[int(idx)]
        beta = beta_fn(float(row["v_delta"]))
        for start, end, ent_type in row["_gold_entities"]:
            probs_mm = class_probabilities(row["_mm_ent_probs"], (start, end))
            probs_text = class_probabilities(row["_text_ent_probs"], (start, end))
            scores[ent_type].append(score_for(probs_mm, probs_text, ent_type, score_name, beta))
    return scores


def thresholds(scores: dict[str, list[float]], target: float) -> dict[str, float]:
    return {
        ent_type: conformal_quantile(scores[ent_type], target) if scores[ent_type] else math.inf
        for ent_type in ENTITY_TYPES
    }


def evaluate(
    rows: list[dict[str, Any]],
    indices: np.ndarray,
    score_name: str,
    tau: dict[str, float],
    beta_fn: Callable[[float], float],
) -> dict[str, dict[str, float]]:
    values = {ent_type: {"coverage": [], "size": []} for ent_type in ENTITY_TYPES}
    values["ALL"] = {"coverage": [], "size": []}
    for idx in indices:
        row = rows[int(idx)]
        beta = beta_fn(float(row["v_delta"]))
        for start, end, ent_type in row["_gold_entities"]:
            probs_mm = class_probabilities(row["_mm_ent_probs"], (start, end))
            probs_text = class_probabilities(row["_text_ent_probs"], (start, end))
            pred = pred_for(probs_mm, probs_text, score_name, beta, tau)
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


def table(
    rows: list[dict[str, Any]],
    beta_fn: Callable[[float], float],
    scores: list[str],
    targets: list[float] = TARGETS,
) -> dict[str, Any]:
    n = len(rows)
    all_indices = np.arange(n, dtype=np.int64)
    domain_idx = domains(rows)
    output: dict[str, Any] = {
        "domains": {
            "all": {"n_samples": len(rows)},
            "high": {
                "n_samples": len(domain_idx["high"]),
                "v_delta_min": min(float(rows[int(i)]["v_delta"]) for i in domain_idx["high"]),
                "v_delta_max": max(float(rows[int(i)]["v_delta"]) for i in domain_idx["high"]),
                "threshold": float(domain_idx["_bounds"][1]),
            },
            "low": {
                "n_samples": len(domain_idx["low"]),
                "v_delta_min": min(float(rows[int(i)]["v_delta"]) for i in domain_idx["low"]),
                "v_delta_max": max(float(rows[int(i)]["v_delta"]) for i in domain_idx["low"]),
                "threshold": float(domain_idx["_bounds"][0]),
            },
        }
    }
    for target in targets:
        output[str(target)] = {}
        for domain in ["all", "high", "low"]:
            domain_set = set(int(i) for i in domain_idx[domain])
            output[str(target)][domain] = {}
            for score_name in scores:
                fold = {ent_type: {"coverage": [], "size": [], "n_entities": []} for ent_type in ["ALL", *ENTITY_TYPES]}
                for seed in SEEDS:
                    rng = np.random.default_rng(seed)
                    perm = rng.permutation(all_indices)
                    cal_idx = perm[: n // 2]
                    eval_idx = np.array([idx for idx in perm[n // 2 :] if int(idx) in domain_set], dtype=np.int64)
                    tau = thresholds(gold_scores(rows, cal_idx, score_name, beta_fn), target)
                    result = evaluate(rows, eval_idx, score_name, tau, beta_fn)
                    for ent_type in ["ALL", *ENTITY_TYPES]:
                        fold[ent_type]["coverage"].append(result[ent_type]["coverage"])
                        fold[ent_type]["size"].append(result[ent_type]["size"])
                        fold[ent_type]["n_entities"].append(float(result[ent_type]["n_entities"]))
                output[str(target)][domain][score_name] = {
                    ent_type: {
                        "coverage": mean_std(vals["coverage"]),
                        "size": mean_std(vals["size"]),
                        "n_entities": mean_std(vals["n_entities"]),
                    }
                    for ent_type, vals in fold.items()
                }
    return output


def calibrate_mapping_on_dev(rows: list[dict[str, Any]], bounds: tuple[float, float]) -> dict[str, Any]:
    candidates = ["linear", "sqrt", "square", "step_top33"]
    results = {}
    for mapping in candidates:
        beta_fn = make_beta_fn(bounds, mapping)
        result = table(rows, beta_fn, ["cm_w"], targets=[0.95])
        high = result["0.95"]["high"]["cm_w"]
        per = high["PER"]["coverage"]["mean"]
        loc = high["LOC"]["coverage"]["mean"]
        all_size = high["ALL"]["size"]["mean"]
        all_cov = high["ALL"]["coverage"]["mean"]
        beta_values = [beta_fn(float(row["v_delta"])) for row in rows]
        results[mapping] = {
            "high_all_coverage": all_cov,
            "high_all_size": all_size,
            "high_per_coverage": per,
            "high_loc_coverage": loc,
            "beta_min": min(beta_values),
            "beta_mean": statistics.mean(beta_values),
            "beta_max": max(beta_values),
        }
    eligible = {
        name: item
        for name, item in results.items()
        if item["high_per_coverage"] >= 0.95 and item["high_loc_coverage"] >= 0.95
    }
    if eligible:
        selected = min(eligible, key=lambda name: eligible[name]["high_all_size"])
        reason = "smallest high-v_delta dev set size among mappings with PER/LOC coverage >= 0.95"
    else:
        selected = max(results, key=lambda name: min(results[name]["high_per_coverage"], results[name]["high_loc_coverage"]))
        reason = "no candidate met PER/LOC >= 0.95 on dev high-v_delta; selected best minimum PER/LOC coverage"
    return {"candidates": results, "selected": selected, "reason": reason}


def same_coverage_efficiency(
    rows: list[dict[str, Any]],
    beta_fn: Callable[[float], float],
) -> dict[str, Any]:
    n = len(rows)
    all_indices = np.arange(n, dtype=np.int64)
    high_set = set(int(i) for i in domains(rows)["high"])
    candidate_targets = [0.900 + 0.005 * idx for idx in range(20)]
    records = []
    for score_name in ["cm_w", "text"]:
        for nominal in candidate_targets:
            covs = []
            sizes = []
            for seed in SEEDS:
                rng = np.random.default_rng(seed)
                perm = rng.permutation(all_indices)
                cal_idx = perm[: n // 2]
                eval_idx = np.array([idx for idx in perm[n // 2 :] if int(idx) in high_set], dtype=np.int64)
                tau = thresholds(gold_scores(rows, cal_idx, score_name, beta_fn), nominal)
                result = evaluate(rows, eval_idx, score_name, tau, beta_fn)
                covs.append(result["ALL"]["coverage"])
                sizes.append(result["ALL"]["size"])
            records.append({"score": score_name, "nominal": nominal, "coverage": statistics.mean(covs), "size": statistics.mean(sizes)})
    best_near_094 = None
    best_gap = None
    for cm_rec in [r for r in records if r["score"] == "cm_w"]:
        for text_rec in [r for r in records if r["score"] == "text"]:
            gap = abs(cm_rec["coverage"] - text_rec["coverage"])
            if gap <= 0.005:
                near_key = (abs(((cm_rec["coverage"] + text_rec["coverage"]) / 2.0) - 0.94), gap)
                if best_near_094 is None or near_key < best_near_094["key"]:
                    best_near_094 = {
                        "key": near_key,
                        "cm_w": cm_rec,
                        "text": text_rec,
                        "coverage_gap": gap,
                        "size_delta_cm_w_minus_text": cm_rec["size"] - text_rec["size"],
                    }
                if best_gap is None or gap < best_gap["coverage_gap"]:
                    best_gap = {
                        "cm_w": cm_rec,
                        "text": text_rec,
                        "coverage_gap": gap,
                        "size_delta_cm_w_minus_text": cm_rec["size"] - text_rec["size"],
                    }
    return {"records": records, "best_near_094": best_near_094, "best_gap": best_gap}


def beta_summary(rows: list[dict[str, Any]], beta_fn: Callable[[float], float]) -> dict[str, float]:
    values = [beta_fn(float(row["v_delta"])) for row in rows]
    return {
        "min": min(values),
        "mean": statistics.mean(values),
        "p50": statistics.median(values),
        "max": max(values),
    }


def print_main_table(name: str, result: dict[str, Any]) -> None:
    print(f"\n{name} weighted CMCP table")
    print("target\tdomain\tscore\tclass\tcoverage\tsize")
    for target in [str(t) for t in TARGETS]:
        for domain in ["all", "high", "low"]:
            for score_name in SCORES:
                for ent_type in ["ALL", *ENTITY_TYPES]:
                    item = result[target][domain][score_name][ent_type]
                    print(f"{target}\t{domain}\t{score_name}\t{ent_type}\t{fmt(item['coverage'])}\t{fmt(item['size'], 2)}")


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    umt_dev = load_jsonl(root / "cache/umt_t15_dev.jsonl")
    umt_test = load_jsonl(root / "cache/umt_t15_test.jsonl")
    hvp_dev = load_jsonl(root / "cache/hvpnet_t15_dev.jsonl")
    hvp_test = load_jsonl(root / "cache/hvpnet_t15_test.jsonl")
    for rows in [umt_dev, umt_test, hvp_dev, hvp_test]:
        precompute(rows)

    umt_bounds = beta_bounds(umt_dev)
    hvp_bounds = beta_bounds(hvp_dev)
    umt_calibration = calibrate_mapping_on_dev(umt_dev, umt_bounds)
    hvp_calibration = calibrate_mapping_on_dev(hvp_dev, hvp_bounds)
    umt_beta = make_beta_fn(umt_bounds, umt_calibration["selected"])
    hvp_beta = make_beta_fn(hvp_bounds, hvp_calibration["selected"])

    umt_result = table(umt_test, umt_beta, SCORES)
    hvp_result = table(hvp_test, hvp_beta, SCORES)
    payload = {
        "umt_beta": {
            "dev_bounds": {"min": umt_bounds[0], "max": umt_bounds[1]},
            **umt_calibration,
            "test_beta_summary": beta_summary(umt_test, umt_beta),
        },
        "hvpnet_beta": {
            "dev_bounds": {"min": hvp_bounds[0], "max": hvp_bounds[1]},
            **hvp_calibration,
            "test_beta_summary": beta_summary(hvp_test, hvp_beta),
        },
        "umt_test": umt_result,
        "hvpnet_test": hvp_result,
        "umt_same_coverage_high": same_coverage_efficiency(umt_test, umt_beta),
        "note": "beta mappings selected only on dev; test beta uses fixed dev min/max and selected monotone mapping.",
    }
    print(json.dumps(payload, ensure_ascii=False))

    print("\nUMT beta calibration")
    print(json.dumps(payload["umt_beta"], ensure_ascii=False))
    print("\nHVPNeT beta calibration")
    print(json.dumps(payload["hvpnet_beta"], ensure_ascii=False))
    print_main_table("UMT", umt_result)
    print_main_table("HVPNeT", hvp_result)
    print("\nUMT same-coverage high-v_delta")
    print(json.dumps(payload["umt_same_coverage_high"]["best_near_094"], ensure_ascii=False))


if __name__ == "__main__":
    main()
