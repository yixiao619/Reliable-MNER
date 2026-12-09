from __future__ import annotations

import json
import math
import statistics
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

try:
    from cp.cp_core import conformal_quantile, deterministic_set, is_covered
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
    from cp_core import conformal_quantile, deterministic_set, is_covered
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
TARGETS = [0.90, 0.95]
ENTITY_COUNT_BUCKETS = [1, 2, 3, 4, 5]
SCORE_NAME = "nc1"


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def _summary(values: list[float]) -> dict[str, float]:
    values = sorted(values)
    if not values:
        return {"mean": 0.0, "std": 0.0, "p25": 0.0, "p50": 0.0, "p75": 0.0, "min": 0.0, "max": 0.0}

    def q(prob: float) -> float:
        if len(values) == 1:
            return values[0]
        pos = (len(values) - 1) * prob
        lo = math.floor(pos)
        hi = math.ceil(pos)
        return values[lo] if lo == hi else values[lo] * (hi - pos) + values[hi] * (pos - lo)

    return {
        "mean": statistics.mean(values),
        "std": statistics.pstdev(values) if len(values) > 1 else 0.0,
        "p25": q(0.25),
        "p50": q(0.50),
        "p75": q(0.75),
        "min": values[0],
        "max": values[-1],
    }


def _mean_std(values: list[float]) -> dict[str, float]:
    return {
        "mean": statistics.mean(values) if values else 0.0,
        "std": statistics.pstdev(values) if len(values) > 1 else 0.0,
    }


def _precompute(rows: list[dict[str, Any]]) -> None:
    type_to_idx = {ent_type: idx for idx, ent_type in enumerate(ENTITY_TYPES)}
    for row in rows:
        row["_gold_entities"] = [tuple(item) for item in row["gold_entities"]]
        row["_gold_set"] = set(row["_gold_entities"])
        row["_mm_ent_probs"] = entity_probability_map(row["topk_mm"])
        row["_topk_entities"] = [extract_entities(item["seq"]) for item in row["topk_mm"]]
        candidate_min_probs = np.full((len(row["_topk_entities"]), len(ENTITY_TYPES)), np.inf, dtype=np.float64)
        for idx, entities in enumerate(row["_topk_entities"]):
            for start, end, ent_type in entities:
                prob = float(row["_mm_ent_probs"].get((start, end, ent_type), 0.0))
                type_idx = type_to_idx[ent_type]
                if prob < candidate_min_probs[idx, type_idx]:
                    candidate_min_probs[idx, type_idx] = prob
        row["_candidate_min_probs"] = candidate_min_probs


def _gold_entity_scores(rows: list[dict[str, Any]], indices: np.ndarray) -> dict[str, list[float]]:
    scores: dict[str, list[float]] = {ent_type: [] for ent_type in ENTITY_TYPES}
    for idx in indices:
        row = rows[int(idx)]
        ent_probs = row["_mm_ent_probs"]
        for start, end, ent_type in row["_gold_entities"]:
            probs = class_probabilities(ent_probs, (start, end))
            scores[ent_type].append(entity_nc(probs, ent_type, SCORE_NAME))
    return scores


def _full_sequence_threshold(rows: list[dict[str, Any]], indices: np.ndarray, target: float) -> float:
    scores = []
    for idx in indices:
        row = rows[int(idx)]
        gold_rank = int(row["gold_rank_mm"])
        if gold_rank <= 0 or gold_rank > len(row["topk_mm"]):
            scores.append(1.0)
        else:
            scores.append(1.0 - float(row["topk_mm"][gold_rank - 1]["p"]))
    return conformal_quantile(scores, target)


def _accepted_integrated_indices(row: dict[str, Any], thresholds: dict[str, float]) -> list[int]:
    min_probs = np.array([1.0 - thresholds[ent_type] for ent_type in ENTITY_TYPES], dtype=np.float64)
    accepted = np.all(row["_candidate_min_probs"] >= min_probs[None, :], axis=1)
    return np.flatnonzero(accepted).astype(int).tolist()


def _entity_count_table(rows: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(rows)
    all_indices = np.arange(n)
    output: dict[str, Any] = {}
    for target in TARGETS:
        fold_stats = {
            method: {bucket: {"coverage": [], "size": []} for bucket in ENTITY_COUNT_BUCKETS}
            for method in ["full", "integrated_no_sidak", "integrated_sidak"]
        }
        fold_counts = {bucket: [] for bucket in ENTITY_COUNT_BUCKETS}
        sidak_checks = []
        for seed in SEEDS:
            rng = np.random.default_rng(seed)
            perm = rng.permutation(all_indices)
            cal_idx = perm[: n // 2]
            eval_idx = perm[n // 2 :]
            full_tau = _full_sequence_threshold(rows, cal_idx, target)
            no_sidak_tau = calibrate_class_thresholds(_gold_entity_scores(rows, cal_idx), target)
            sidak_tau_cache: dict[float, dict[str, float]] = {}
            seed_stats = {
                method: {bucket: {"coverage": [], "size": []} for bucket in ENTITY_COUNT_BUCKETS}
                for method in ["full", "integrated_no_sidak", "integrated_sidak"]
            }

            for idx in eval_idx:
                row = rows[int(idx)]
                n_gold = int(row["n_ent_gold"])
                if n_gold not in ENTITY_COUNT_BUCKETS:
                    continue
                topk = row["topk_mm"]
                gold_rank = int(row["gold_rank_mm"])

                full_indices = deterministic_set(topk, SCORE_NAME, full_tau).indices
                seed_stats["full"][n_gold]["coverage"].append(is_covered(topk, gold_rank, SCORE_NAME, full_tau))
                seed_stats["full"][n_gold]["size"].append(len(full_indices))

                no_sidak_indices = _accepted_integrated_indices(row, no_sidak_tau)
                seed_stats["integrated_no_sidak"][n_gold]["coverage"].append(
                    gold_rank > 0 and gold_rank - 1 in no_sidak_indices
                )
                seed_stats["integrated_no_sidak"][n_gold]["size"].append(len(no_sidak_indices))

                shat = max(1, int(row["n_ent_pred"]))
                sidak_target = target ** (1.0 / shat)
                if sidak_target not in sidak_tau_cache:
                    sidak_tau_cache[sidak_target] = calibrate_class_thresholds(
                        _gold_entity_scores(rows, cal_idx),
                        sidak_target,
                    )
                sidak_indices = _accepted_integrated_indices(row, sidak_tau_cache[sidak_target])
                seed_stats["integrated_sidak"][n_gold]["coverage"].append(
                    gold_rank > 0 and gold_rank - 1 in sidak_indices
                )
                seed_stats["integrated_sidak"][n_gold]["size"].append(len(sidak_indices))

                if len(sidak_checks) < 8 and int(row["n_ent_pred"]) in {1, 3, 4, 5}:
                    sidak_checks.append(
                        {
                            "id": row["id"],
                            "n_ent_pred": int(row["n_ent_pred"]),
                            "sidak_target": sidak_target,
                            "no_sidak_size": len(no_sidak_indices),
                            "sidak_size": len(sidak_indices),
                        }
                    )
            for bucket in ENTITY_COUNT_BUCKETS:
                counts = seed_stats["full"][bucket]["coverage"]
                if counts:
                    fold_counts[bucket].append(len(counts))
                for method in ["full", "integrated_no_sidak", "integrated_sidak"]:
                    if seed_stats[method][bucket]["coverage"]:
                        fold_stats[method][bucket]["coverage"].append(
                            float(np.mean(seed_stats[method][bucket]["coverage"]))
                        )
                        fold_stats[method][bucket]["size"].append(float(np.mean(seed_stats[method][bucket]["size"])))

        output[str(target)] = {
            method: {
                str(bucket): {
                    "coverage": _mean_std(vals["coverage"]),
                    "size": _mean_std(vals["size"]),
                    "n_eval_per_fold": _mean_std([float(v) for v in fold_counts[bucket]]),
                }
                for bucket, vals in method_stats.items()
            }
            for method, method_stats in fold_stats.items()
        }
        output[str(target)]["sidak_checks"] = sidak_checks[:4]
    return output


def _integrated_class_table(rows: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(rows)
    all_indices = np.arange(n)
    output: dict[str, Any] = {}
    for target in TARGETS:
        stats = {ent_type: {"coverage": [], "size": []} for ent_type in ENTITY_TYPES}
        for seed in SEEDS:
            rng = np.random.default_rng(seed)
            perm = rng.permutation(all_indices)
            cal_idx = perm[: n // 2]
            eval_idx = perm[n // 2 :]
            sidak_tau_cache: dict[float, dict[str, float]] = {}
            cal_scores = _gold_entity_scores(rows, cal_idx)
            seed_stats = {ent_type: {"coverage": [], "size": []} for ent_type in ENTITY_TYPES}
            for idx in eval_idx:
                row = rows[int(idx)]
                shat = max(1, int(row["n_ent_pred"]))
                sidak_target = target ** (1.0 / shat)
                if sidak_target not in sidak_tau_cache:
                    sidak_tau_cache[sidak_target] = calibrate_class_thresholds(cal_scores, sidak_target)
                accepted = set(_accepted_integrated_indices(row, sidak_tau_cache[sidak_target]))
                covered = int(row["gold_rank_mm"]) > 0 and int(row["gold_rank_mm"]) - 1 in accepted
                for _start, _end, ent_type in row["_gold_entities"]:
                    seed_stats[ent_type]["coverage"].append(covered)
                    seed_stats[ent_type]["size"].append(len(accepted))
            for ent_type in ENTITY_TYPES:
                if seed_stats[ent_type]["coverage"]:
                    stats[ent_type]["coverage"].append(float(np.mean(seed_stats[ent_type]["coverage"])))
                    stats[ent_type]["size"].append(float(np.mean(seed_stats[ent_type]["size"])))
        output[str(target)] = {
            ent_type: {
                "coverage": _mean_std(values["coverage"]),
                "size": _mean_std(values["size"]),
            }
            for ent_type, values in stats.items()
        }
    return output


def _false_positive_analysis(rows: list[dict[str, Any]]) -> dict[str, Any]:
    all_indices = np.arange(len(rows))
    seed = SEEDS[0]
    rng = np.random.default_rng(seed)
    perm = rng.permutation(all_indices)
    cal_idx = perm[: len(rows) // 2]
    thresholds = calibrate_class_thresholds(_gold_entity_scores(rows, cal_idx), 0.95)

    pred_class_probs = []
    sizes = []
    empty = []
    cases = []
    all_o_case_count = 0
    by_type = defaultdict(int)

    for row in rows:
        false_entities = [entity for entity in set(row["_topk_entities"][0]) if entity not in row["_gold_set"]]
        for start, end, ent_type in false_entities:
            probs = class_probabilities(row["_mm_ent_probs"], (start, end))
            pred_set = entity_prediction_set(probs, SCORE_NAME, thresholds)
            pred_class_probs.append(probs[ent_type])
            sizes.append(len(pred_set))
            empty.append(len(pred_set) == 0)
            by_type[ent_type] += 1
            if not row["_gold_entities"]:
                all_o_case_count += 1
                if len(cases) < 5:
                    cases.append(
                        {
                            "id": row["id"],
                            "tokens": row["tokens"],
                            "span": [start, end],
                            "span_text": row["tokens"][start : end + 1],
                            "top1_type": ent_type,
                            "p_ent": probs,
                            "tau_w": thresholds,
                            "nc_ent": {label: entity_nc(probs, label, SCORE_NAME) for label in ENTITY_TYPES},
                            "pred_set": sorted(pred_set),
                        }
                    )

    return {
        "definition": {
            "top1_false_positive_span": "entity tuple (start,end,type) in extract_entities(topk_mm[0]) but absent from gold_entities",
            "cp_rejected_false_positive_span": "a top1 false-positive span whose entity_prediction_set at target=0.95 is empty",
        },
        "total": len(pred_class_probs),
        "by_top1_type": dict(by_type),
        "avg_prediction_set_size": statistics.mean(sizes) if sizes else 0.0,
        "empty_set_ratio": statistics.mean(empty) if empty else 0.0,
        "top1_predicted_class_p_ent": _summary(pred_class_probs),
        "all_o_sentence_count": sum(1 for row in rows if not row["_gold_entities"]),
        "all_o_false_positive_span_count": all_o_case_count,
        "cases": cases,
        "thresholds_seed_20260701": thresholds,
    }


def _multi_entity_samples(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    seed = SEEDS[0]
    rng = np.random.default_rng(seed)
    perm = rng.permutation(np.arange(len(rows)))
    cal_idx = perm[: len(rows) // 2]
    cal_scores = _gold_entity_scores(rows, cal_idx)
    out = []
    for row in rows:
        if len(row["_gold_entities"]) < 3:
            continue
        shat = max(1, int(row["n_ent_pred"]))
        sidak_target = 0.95 ** (1.0 / shat)
        thresholds = calibrate_class_thresholds(cal_scores, sidak_target)
        accepted = _accepted_integrated_indices(row, thresholds)
        entity_sets = []
        for start, end, ent_type in row["_topk_entities"][0]:
            probs = class_probabilities(row["_mm_ent_probs"], (start, end))
            entity_sets.append(
                {
                    "span": [start, end],
                    "span_text": row["tokens"][start : end + 1],
                    "top1_type": ent_type,
                    "pred_set": sorted(entity_prediction_set(probs, SCORE_NAME, thresholds)),
                }
            )
        out.append(
            {
                "id": row["id"],
                "tokens": row["tokens"],
                "gold_entities": row["gold_entities"],
                "n_ent_pred": int(row["n_ent_pred"]),
                "sidak_target": sidak_target,
                "top1_entity_sets": entity_sets,
                "integrated_size": len(accepted),
                "gold_rank_mm": row["gold_rank_mm"],
                "covered": int(row["gold_rank_mm"]) > 0 and int(row["gold_rank_mm"]) - 1 in accepted,
            }
        )
        if len(out) == 2:
            break
    return out


def main() -> None:
    rows = _load_jsonl(Path("cache/hvpnet_t15_test.jsonl"))
    _precompute(rows)
    fp = _false_positive_analysis(rows)
    entity_count = _entity_count_table(rows)
    class_table = _integrated_class_table(rows)
    samples = _multi_entity_samples(rows)
    result = {
        "records": len(rows),
        "false_positive": fp,
        "entity_count_table": entity_count,
        "integrated_class_table": class_table,
        "multi_entity_samples": samples,
    }
    print(json.dumps(result, ensure_ascii=False))

    print("\nFalse-positive analysis")
    print(json.dumps(fp, ensure_ascii=False))
    print("\nIntegrated by entity count")
    print("target\tmethod\tn_gold_ent\tcoverage\tsize\tn")
    for target, target_data in entity_count.items():
        for method in ["full", "integrated_no_sidak", "integrated_sidak"]:
            for bucket in ENTITY_COUNT_BUCKETS:
                item = target_data[method][str(bucket)]
                cov = item["coverage"]
                size = item["size"]
                n_stat = item["n_eval_per_fold"]
                print(
                    f"{target}\t{method}\t{bucket}\t"
                    f"{cov['mean']:.4f}±{cov['std']:.4f}\t"
                    f"{size['mean']:.2f}±{size['std']:.2f}\t{n_stat['mean']:.1f}±{n_stat['std']:.1f}"
                )
    print("\nIntegrated class table")
    print("target\tclass\tcoverage\tsize")
    for target, target_data in class_table.items():
        for ent_type in ENTITY_TYPES:
            item = target_data[ent_type]
            cov = item["coverage"]
            size = item["size"]
            print(f"{target}\t{ent_type}\t{cov['mean']:.4f}±{cov['std']:.4f}\t{size['mean']:.2f}±{size['std']:.2f}")
    print(f"\nmulti_entity_samples={json.dumps(samples, ensure_ascii=False)}")


if __name__ == "__main__":
    main()
