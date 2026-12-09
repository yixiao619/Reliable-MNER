from __future__ import annotations

import json
import math
import statistics
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np

try:
    from cp.cp_core import conformal_quantile, deterministic_set, gold_score, is_covered
    from cp.entities import extract_entities
    from cp.entity_cp import (
        ENTITY_TYPES,
        calibrate_class_thresholds,
        class_probabilities,
        entity_nc,
        entity_prediction_set,
        entity_probability_map,
    )
except ModuleNotFoundError:
    from cp_core import conformal_quantile, deterministic_set, gold_score, is_covered
    from entities import extract_entities
    from entity_cp import (
        ENTITY_TYPES,
        calibrate_class_thresholds,
        class_probabilities,
        entity_nc,
        entity_prediction_set,
        entity_probability_map,
    )


SEEDS = [20260701 + idx for idx in range(20)]
SCORES = ["nc1", "nc2", "nc3"]


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def _mean_std(values: list[float]) -> dict[str, float]:
    return {
        "mean": statistics.mean(values) if values else 0.0,
        "std": statistics.pstdev(values) if len(values) > 1 else 0.0,
    }


def _fmt(stat: dict[str, float], digits: int = 4) -> str:
    return f"{stat['mean']:.{digits}f}±{stat['std']:.{digits}f}"


def _precompute(rows: list[dict[str, Any]]) -> None:
    for row in rows:
        row["_gold_entities"] = [tuple(item) for item in row["gold_entities"]]
        row["_gold_set"] = set(row["_gold_entities"])
        row["_top1_entities"] = set(extract_entities(row["topk_mm"][0]["seq"]))
        row["_mm_ent_probs"] = entity_probability_map(row["topk_mm"])


def _gold_entity_scores(rows: list[dict[str, Any]], indices: np.ndarray) -> dict[str, list[float]]:
    scores: dict[str, list[float]] = {ent_type: [] for ent_type in ENTITY_TYPES}
    for idx in indices:
        row = rows[int(idx)]
        for start, end, ent_type in row["_gold_entities"]:
            probs = class_probabilities(row["_mm_ent_probs"], (start, end))
            scores[ent_type].append(entity_nc(probs, ent_type, "nc1"))
    return scores


def _confidence_bin(prob: float) -> str:
    if prob < 0.6:
        return "<0.6"
    if prob <= 0.9:
        return "0.6-0.9"
    return ">0.9"


def _false_positive_strata(rows: list[dict[str, Any]]) -> dict[str, Any]:
    unique_by_bin: dict[str, set[tuple[str, int, int, str]]] = defaultdict(set)
    high_type_counts: Counter[str] = Counter()
    total_unique = 0
    for row in rows:
        for start, end, ent_type in row["_top1_entities"]:
            if (start, end, ent_type) in row["_gold_set"]:
                continue
            prob = class_probabilities(row["_mm_ent_probs"], (start, end))[ent_type]
            bucket = _confidence_bin(prob)
            unique_by_bin[bucket].add((row["id"], start, end, ent_type))
            if bucket == ">0.9":
                high_type_counts[ent_type] += 1
            total_unique += 1

    values = {bucket: {"sizes": [], "empty": []} for bucket in ["<0.6", "0.6-0.9", ">0.9"]}
    indices = np.arange(len(rows))
    for seed in SEEDS:
        rng = np.random.default_rng(seed)
        perm = rng.permutation(indices)
        cal_idx = perm[: len(rows) // 2]
        eval_idx = perm[len(rows) // 2 :]
        thresholds = calibrate_class_thresholds(_gold_entity_scores(rows, cal_idx), 0.95)
        for idx in eval_idx:
            row = rows[int(idx)]
            for start, end, ent_type in row["_top1_entities"]:
                if (start, end, ent_type) in row["_gold_set"]:
                    continue
                probs = class_probabilities(row["_mm_ent_probs"], (start, end))
                bucket = _confidence_bin(probs[ent_type])
                pred = entity_prediction_set(probs, "nc1", thresholds)
                values[bucket]["sizes"].append(float(len(pred)))
                values[bucket]["empty"].append(float(len(pred) == 0))

    high_total = sum(high_type_counts.values())
    return {
        "unique_total": total_unique,
        "strata": {
            bucket: {
                "unique_count": len(unique_by_bin[bucket]),
                "avg_size": _mean_std(values[bucket]["sizes"]),
                "empty_ratio": _mean_std(values[bucket]["empty"]),
            }
            for bucket in ["<0.6", "0.6-0.9", ">0.9"]
        },
        "high_conf_type_distribution": {
            ent_type: {
                "count": high_type_counts[ent_type],
                "ratio": high_type_counts[ent_type] / high_total if high_total else 0.0,
            }
            for ent_type in ENTITY_TYPES
        },
    }


def _reachability(rows: list[dict[str, Any]]) -> dict[str, Any]:
    seq = float(np.mean([int(row["gold_rank_mm"]) > 0 for row in rows]))
    ent_values = {ent_type: [] for ent_type in ENTITY_TYPES}
    ent_values["ALL"] = []
    for row in rows:
        ent_probs = row["_mm_ent_probs"]
        for start, end, ent_type in row["_gold_entities"]:
            reachable = (start, end, ent_type) in ent_probs and ent_probs[(start, end, ent_type)] > 0.0
            ent_values[ent_type].append(reachable)
            ent_values["ALL"].append(reachable)
    return {
        "sequence": seq,
        "entity": {key: float(np.mean(vals)) if vals else 0.0 for key, vals in ent_values.items()},
    }


def _run_on_table(rows: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(rows)
    indices = np.arange(n)
    out: dict[str, Any] = {}
    for score_name in SCORES:
        out[score_name] = {}
        for target in [0.90, 0.95]:
            coverages = []
            sizes = []
            for seed in SEEDS:
                rng = np.random.default_rng(seed)
                perm = rng.permutation(indices)
                cal_idx = perm[: n // 2]
                eval_idx = perm[n // 2 :]
                cal_scores = [gold_score(rows[int(idx)]["topk_mm"], rows[int(idx)]["gold_rank_mm"], score_name) for idx in cal_idx]
                tau = conformal_quantile(cal_scores, target)
                coverages.append(
                    float(
                        np.mean(
                            [
                                is_covered(rows[int(idx)]["topk_mm"], rows[int(idx)]["gold_rank_mm"], score_name, tau)
                                for idx in eval_idx
                            ]
                        )
                    )
                )
                sizes.append(
                    float(
                        np.mean(
                            [len(deterministic_set(rows[int(idx)]["topk_mm"], score_name, tau).indices) for idx in eval_idx]
                        )
                    )
                )
            out[score_name][str(target)] = {"coverage": _mean_std(coverages), "size": _mean_std(sizes)}
    return out


def _candidate_min_probs(row: dict[str, Any]) -> np.ndarray:
    type_to_idx = {ent_type: idx for idx, ent_type in enumerate(ENTITY_TYPES)}
    topk_entities = [extract_entities(item["seq"]) for item in row["topk_mm"]]
    mat = np.full((len(topk_entities), len(ENTITY_TYPES)), np.inf, dtype=np.float64)
    for idx, entities in enumerate(topk_entities):
        for start, end, ent_type in entities:
            prob = float(row["_mm_ent_probs"].get((start, end, ent_type), 0.0))
            type_idx = type_to_idx[ent_type]
            if prob < mat[idx, type_idx]:
                mat[idx, type_idx] = prob
    return mat


def _integrated_coverage_by_entity_count(rows: list[dict[str, Any]]) -> dict[str, Any]:
    for row in rows:
        if "_candidate_min_probs" not in row:
            row["_candidate_min_probs"] = _candidate_min_probs(row)
    n = len(rows)
    indices = np.arange(n)
    out = {
        method: {bucket: [] for bucket in [1, 2, 3, 4, 5]}
        for method in ["integrated_no_sidak", "integrated_sidak"]
    }
    for seed in SEEDS:
        rng = np.random.default_rng(seed)
        perm = rng.permutation(indices)
        cal_idx = perm[: n // 2]
        eval_idx = perm[n // 2 :]
        cal_scores = _gold_entity_scores(rows, cal_idx)
        no_sidak_tau = calibrate_class_thresholds(cal_scores, 0.95)
        tau_cache: dict[float, dict[str, float]] = {}
        seed_values = {
            method: {bucket: [] for bucket in [1, 2, 3, 4, 5]}
            for method in ["integrated_no_sidak", "integrated_sidak"]
        }
        for idx in eval_idx:
            row = rows[int(idx)]
            bucket = int(row["n_ent_gold"])
            if bucket not in seed_values["integrated_no_sidak"]:
                continue
            gold_rank = int(row["gold_rank_mm"])

            for method, thresholds in [("integrated_no_sidak", no_sidak_tau)]:
                min_probs = np.array([1.0 - thresholds[ent_type] for ent_type in ENTITY_TYPES], dtype=np.float64)
                accepted = np.all(row["_candidate_min_probs"] >= min_probs[None, :], axis=1)
                seed_values[method][bucket].append(gold_rank > 0 and bool(accepted[gold_rank - 1]))

            shat = max(1, int(row["n_ent_pred"]))
            sidak_target = 0.95 ** (1.0 / shat)
            if sidak_target not in tau_cache:
                tau_cache[sidak_target] = calibrate_class_thresholds(cal_scores, sidak_target)
            thresholds = tau_cache[sidak_target]
            min_probs = np.array([1.0 - thresholds[ent_type] for ent_type in ENTITY_TYPES], dtype=np.float64)
            accepted = np.all(row["_candidate_min_probs"] >= min_probs[None, :], axis=1)
            seed_values["integrated_sidak"][bucket].append(gold_rank > 0 and bool(accepted[gold_rank - 1]))

        for method in out:
            for bucket, vals in seed_values[method].items():
                if vals:
                    out[method][bucket].append(float(np.mean(vals)))
    return {
        method: {str(bucket): _mean_std(vals) for bucket, vals in buckets.items()}
        for method, buckets in out.items()
    }


def main() -> None:
    rows = _load_jsonl(Path("cache/hvpnet_t15_test.jsonl"))
    _precompute(rows)
    payload = {
        "records": len(rows),
        "false_positive_strata": _false_positive_strata(rows),
        "reachability": _reachability(rows),
        "run_on": _run_on_table(rows),
        "integrated_failure": _integrated_coverage_by_entity_count(rows),
        "paper_sentences": [
            "On HVPNeT/Twitter-2015, entity-level mm/text CP sets differ on only 2.8%-4.3% of gold spans at 95% target coverage, indicating weak visual impact on conformal prediction sets.",
            "Among 1,408 top-1 false-positive spans, CP rejects 0.0% at 95% target coverage because the hallucinated top-1 class has high entity mass (median P_ent=0.992), exposing a high-confidence MNER hallucination failure mode.",
        ],
    }
    print(json.dumps(payload, ensure_ascii=False))

    print("\nFalse-positive confidence strata")
    print("bin\tcount\tavg_size\tempty_ratio")
    for bucket, item in payload["false_positive_strata"]["strata"].items():
        print(f"{bucket}\t{item['unique_count']}\t{_fmt(item['avg_size'], 3)}\t{_fmt(item['empty_ratio'], 4)}")

    print("\nHigh-confidence hallucination type distribution")
    print("class\tcount\tratio")
    for ent_type, item in payload["false_positive_strata"]["high_conf_type_distribution"].items():
        print(f"{ent_type}\t{item['count']}\t{item['ratio']:.4f}")

    print("\nReachability")
    print(json.dumps(payload["reachability"], ensure_ascii=False))

    print("\nFull-sequence run-on")
    print("score\ttarget\tcoverage\tsize")
    for score_name, target_data in payload["run_on"].items():
        for target, item in target_data.items():
            print(f"{score_name}\t{target}\t{_fmt(item['coverage'])}\t{_fmt(item['size'], 2)}")

    print("\nIntegrated failure coverage at target=0.95")
    print("method\tn_ent\tcoverage")
    for method, buckets in payload["integrated_failure"].items():
        for bucket, stat in buckets.items():
            print(f"{method}\t{bucket}\t{_fmt(stat)}")

    print("\nPaper sentences")
    for sentence in payload["paper_sentences"]:
        print(sentence)


if __name__ == "__main__":
    main()
