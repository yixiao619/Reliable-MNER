from __future__ import annotations

import argparse
import json
import math
import statistics
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np

try:
    from cp.entity_cp import (
        ENTITY_TYPES,
        EntityScoreName,
        calibrate_class_thresholds,
        class_probabilities,
        entity_nc,
        entity_prediction_set,
        entity_probability_map,
    )
except ModuleNotFoundError:
    from entity_cp import (
        ENTITY_TYPES,
        EntityScoreName,
        calibrate_class_thresholds,
        class_probabilities,
        entity_nc,
        entity_prediction_set,
        entity_probability_map,
    )


TARGETS = [0.80, 0.90, 0.95, 0.975]
SCORES: list[EntityScoreName] = ["nc1", "nc2", "nc3"]
SEEDS = [20260701 + idx for idx in range(20)]


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def _summary(values: list[float]) -> dict[str, float]:
    values = sorted(values)
    n = len(values)

    def q(prob: float) -> float:
        if n == 1:
            return values[0]
        pos = (n - 1) * prob
        lo = math.floor(pos)
        hi = math.ceil(pos)
        return values[lo] if lo == hi else values[lo] * (hi - pos) + values[hi] * (pos - lo)

    mean = statistics.mean(values)
    return {
        "mean": mean,
        "std": statistics.pstdev(values) if n > 1 else 0.0,
        "min": values[0],
        "p05": q(0.05),
        "p25": q(0.25),
        "p50": q(0.50),
        "p75": q(0.75),
        "p95": q(0.95),
        "max": values[-1],
    }


def _mean_std(values: list[float]) -> dict[str, float]:
    return {
        "mean": statistics.mean(values),
        "std": statistics.pstdev(values) if len(values) > 1 else 0.0,
    }


def _fmt(stat: dict[str, float], digits: int = 4) -> str:
    return f"{stat['mean']:.{digits}f}±{stat['std']:.{digits}f}"


def _precompute(rows: list[dict[str, Any]]) -> None:
    for row in rows:
        row["_gold_entities"] = [tuple(item) for item in row["gold_entities"]]
        row["_gold_set"] = set(row["_gold_entities"])
        row["_mm_ent_probs"] = entity_probability_map(row["topk_mm"])
        row["_text_ent_probs"] = entity_probability_map(row["topk_text"])


def _gold_entity_scores(
    rows: list[dict[str, Any]],
    indices: np.ndarray,
    score_name: EntityScoreName,
    distribution: str,
) -> dict[str, list[float]]:
    scores: dict[str, list[float]] = {ent_type: [] for ent_type in ENTITY_TYPES}
    map_key = "_mm_ent_probs" if distribution == "mm" else "_text_ent_probs"
    for idx in indices:
        row = rows[int(idx)]
        ent_probs = row[map_key]
        for start, end, ent_type in row["_gold_entities"]:
            probs = class_probabilities(ent_probs, (start, end))
            scores[ent_type].append(entity_nc(probs, ent_type, score_name))
    return scores


def _evaluate_gold_entities(
    rows: list[dict[str, Any]],
    indices: np.ndarray,
    score_name: EntityScoreName,
    thresholds: dict[str, float],
    distribution: str,
) -> dict[str, Any]:
    map_key = "_mm_ent_probs" if distribution == "mm" else "_text_ent_probs"
    coverage = {ent_type: [] for ent_type in ENTITY_TYPES}
    sizes = {ent_type: [] for ent_type in ENTITY_TYPES}
    reachable = {ent_type: [] for ent_type in ENTITY_TYPES}
    for idx in indices:
        row = rows[int(idx)]
        ent_probs = row[map_key]
        for start, end, ent_type in row["_gold_entities"]:
            probs = class_probabilities(ent_probs, (start, end))
            pred = entity_prediction_set(probs, score_name, thresholds)
            coverage[ent_type].append(ent_type in pred)
            sizes[ent_type].append(len(pred))
            reachable[ent_type].append(probs[ent_type] > 0.0)
    return {"coverage": coverage, "sizes": sizes, "reachable": reachable}


def _class_table(rows: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(rows)
    indices = np.arange(n)
    output: dict[str, Any] = {}
    for score_name in SCORES:
        output[score_name] = {}
        for target in TARGETS:
            fold_cov = {ent_type: [] for ent_type in ENTITY_TYPES}
            fold_size = {ent_type: [] for ent_type in ENTITY_TYPES}
            fold_reach = {ent_type: [] for ent_type in ENTITY_TYPES}
            fold_cal_n = {ent_type: [] for ent_type in ENTITY_TYPES}
            for seed in SEEDS:
                rng = np.random.default_rng(seed)
                perm = rng.permutation(indices)
                cal_idx = perm[: n // 2]
                eval_idx = perm[n // 2 :]
                cal_scores = _gold_entity_scores(rows, cal_idx, score_name, "mm")
                thresholds = calibrate_class_thresholds(cal_scores, target)
                eval_result = _evaluate_gold_entities(rows, eval_idx, score_name, thresholds, "mm")
                for ent_type in ENTITY_TYPES:
                    fold_cal_n[ent_type].append(len(cal_scores[ent_type]))
                    if eval_result["coverage"][ent_type]:
                        fold_cov[ent_type].append(float(np.mean(eval_result["coverage"][ent_type])))
                        fold_size[ent_type].append(float(np.mean(eval_result["sizes"][ent_type])))
                        fold_reach[ent_type].append(float(np.mean(eval_result["reachable"][ent_type])))
            output[score_name][str(target)] = {
                ent_type: {
                    "coverage": _mean_std(fold_cov[ent_type]),
                    "size": _mean_std(fold_size[ent_type]),
                    "reachability": _mean_std(fold_reach[ent_type]),
                    "cal_n": _mean_std([float(v) for v in fold_cal_n[ent_type]]),
                }
                for ent_type in ENTITY_TYPES
            }
    return output


def _mm_text_at_095(rows: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(rows)
    indices = np.arange(n)
    score_name: EntityScoreName = "nc1"
    target = 0.95
    output = {
        ent_type: {
            "mm_coverage": [],
            "text_coverage": [],
            "mm_size": [],
            "text_size": [],
            "different": [],
        }
        for ent_type in ENTITY_TYPES
    }
    for seed in SEEDS:
        rng = np.random.default_rng(seed)
        perm = rng.permutation(indices)
        cal_idx = perm[: n // 2]
        eval_idx = perm[n // 2 :]
        tau_mm = calibrate_class_thresholds(_gold_entity_scores(rows, cal_idx, score_name, "mm"), target)
        tau_text = calibrate_class_thresholds(_gold_entity_scores(rows, cal_idx, score_name, "text"), target)
        for idx in eval_idx:
            row = rows[int(idx)]
            for start, end, ent_type in row["_gold_entities"]:
                probs_mm = class_probabilities(row["_mm_ent_probs"], (start, end))
                probs_text = class_probabilities(row["_text_ent_probs"], (start, end))
                pred_mm = entity_prediction_set(probs_mm, score_name, tau_mm)
                pred_text = entity_prediction_set(probs_text, score_name, tau_text)
                output[ent_type]["mm_coverage"].append(ent_type in pred_mm)
                output[ent_type]["text_coverage"].append(ent_type in pred_text)
                output[ent_type]["mm_size"].append(len(pred_mm))
                output[ent_type]["text_size"].append(len(pred_text))
                output[ent_type]["different"].append(pred_mm != pred_text)
    return {
        ent_type: {
            "mm_coverage": float(np.mean(values["mm_coverage"])),
            "text_coverage": float(np.mean(values["text_coverage"])),
            "mm_size": float(np.mean(values["mm_size"])),
            "text_size": float(np.mean(values["text_size"])),
            "different_ratio": float(np.mean(values["different"])),
        }
        for ent_type, values in output.items()
    }


def _false_positive_stats(rows: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(rows)
    indices = np.arange(n)
    score_name: EntityScoreName = "nc1"
    target = 0.95
    all_sizes: list[float] = []
    all_o_sizes: list[float] = []
    fp_counts: list[int] = []
    all_o_fp_counts: list[int] = []
    all_o_sentence_count = sum(1 for row in rows if not row["_gold_entities"])
    for seed in SEEDS:
        rng = np.random.default_rng(seed)
        perm = rng.permutation(indices)
        cal_idx = perm[: n // 2]
        eval_idx = perm[n // 2 :]
        thresholds = calibrate_class_thresholds(_gold_entity_scores(rows, cal_idx, score_name, "mm"), target)
        for idx in eval_idx:
            row = rows[int(idx)]
            top1_entities = set(extract_top1_entities(row))
            false_entities = [entity for entity in top1_entities if entity not in row["_gold_set"]]
            fp_counts.append(len(false_entities))
            if not row["_gold_entities"]:
                all_o_fp_counts.append(len(false_entities))
            for start, end, _pred_type in false_entities:
                probs = class_probabilities(row["_mm_ent_probs"], (start, end))
                size = len(entity_prediction_set(probs, score_name, thresholds))
                all_sizes.append(size)
                if not row["_gold_entities"]:
                    all_o_sizes.append(size)
    return {
        "false_positive_span_count": len(all_sizes),
        "avg_size": statistics.mean(all_sizes) if all_sizes else 0.0,
        "median_size": statistics.median(all_sizes) if all_sizes else 0.0,
        "avg_fp_spans_per_eval_sentence": statistics.mean(fp_counts) if fp_counts else 0.0,
        "all_o_sentence_count_full_test": all_o_sentence_count,
        "all_o_false_positive_span_count": len(all_o_sizes),
        "all_o_avg_size": statistics.mean(all_o_sizes) if all_o_sizes else 0.0,
        "all_o_median_size": statistics.median(all_o_sizes) if all_o_sizes else 0.0,
        "all_o_avg_fp_spans_per_eval_sentence": statistics.mean(all_o_fp_counts) if all_o_fp_counts else 0.0,
    }


def extract_top1_entities(row: dict[str, Any]) -> list[tuple[int, int, str]]:
    try:
        from cp.entities import extract_entities
    except ModuleNotFoundError:
        from entities import extract_entities
    return extract_entities(row["topk_mm"][0]["seq"])


def _confidence_check(rows: list[dict[str, Any]]) -> dict[str, Any]:
    top1 = [float(row["topk_mm"][0]["p"]) for row in rows]
    gold = [float(row["topk_mm"][row["gold_rank_mm"] - 1]["p"]) if row["gold_rank_mm"] > 0 else 0.0 for row in rows]
    ranks = [float(row["gold_rank_mm"]) if row["gold_rank_mm"] > 0 else 501.0 for row in rows]
    return {"top1_p": _summary(top1), "gold_p": _summary(gold), "gold_rank": _summary(ranks)}


def _sample_checks(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    thresholds = calibrate_class_thresholds(
        _gold_entity_scores(rows, np.arange(len(rows)), "nc1", "mm"),
        0.95,
    )
    checks = []
    for row in rows:
        for start, end, ent_type in row["_gold_entities"]:
            probs = class_probabilities(row["_mm_ent_probs"], (start, end))
            pred = entity_prediction_set(probs, "nc1", thresholds)
            checks.append(
                {
                    "id": row["id"],
                    "tokens": row["tokens"],
                    "span": [start, end],
                    "span_tokens": row["tokens"][start : end + 1],
                    "true_type": ent_type,
                    "p_ent": probs,
                    "tau_w": thresholds,
                    "pred_set": sorted(pred),
                }
            )
            if len(checks) >= 3:
                return checks
    return checks


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo-root", default="/home/jyx/yixiao/UQ")
    parser.add_argument("--test-cache", default="cache/hvpnet_t15_test.jsonl")
    args = parser.parse_args()
    rows = _load_jsonl(Path(args.repo_root) / args.test_cache)
    _precompute(rows)
    payload = {
        "records": len(rows),
        "confidence": _confidence_check(rows),
        "class_table": _class_table(rows),
        "mm_text_095": _mm_text_at_095(rows),
        "false_positive": _false_positive_stats(rows),
        "sample_checks": _sample_checks(rows),
    }
    print(json.dumps(payload, ensure_ascii=False))
    print("\nEntity CP class table")
    print("score\ttarget\tclass\tcoverage\tsize\treach\tcal_n")
    for score_name in SCORES:
        for target in TARGETS:
            for ent_type in ENTITY_TYPES:
                item = payload["class_table"][score_name][str(target)][ent_type]
                print(
                    f"{score_name}\t{target:.3f}\t{ent_type}\t"
                    f"{_fmt(item['coverage'])}\t{_fmt(item['size'], 2)}\t"
                    f"{_fmt(item['reachability'])}\t{_fmt(item['cal_n'], 1)}"
                )
    print("\nmm_text_095=" + json.dumps(payload["mm_text_095"], ensure_ascii=False))
    print("false_positive=" + json.dumps(payload["false_positive"], ensure_ascii=False))
    print("sample_checks=" + json.dumps(payload["sample_checks"], ensure_ascii=False))


if __name__ == "__main__":
    main()
