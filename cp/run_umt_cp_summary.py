from __future__ import annotations

import json
import math
import statistics
from collections import Counter, defaultdict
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


TARGETS = [0.80, 0.90, 0.95, 0.975]
INTEGRATED_TARGETS = [0.90, 0.95]
SEEDS = [20260701 + idx for idx in range(20)]
ENTITY_COUNT_BUCKETS = [1, 2, 3, 4, 5]
SCORE_NAME = "nc1"


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def mean_std(values: list[float]) -> dict[str, float]:
    return {
        "mean": statistics.mean(values) if values else 0.0,
        "std": statistics.pstdev(values) if len(values) > 1 else 0.0,
    }


def summary(values: list[float]) -> dict[str, float]:
    values = sorted(values)
    if not values:
        return {k: 0.0 for k in ["mean", "std", "min", "p25", "p50", "p75", "p95", "max"]}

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
        "min": values[0],
        "p25": q(0.25),
        "p50": q(0.50),
        "p75": q(0.75),
        "p95": q(0.95),
        "max": values[-1],
    }


def build_intersection_manifest(root: Path) -> dict[str, Any]:
    manifest: dict[str, Any] = {"splits": {}}
    used_ids: set[str] = set()
    for split in ["train", "dev", "test"]:
        h_rows = {row["id"]: row for row in load_jsonl(root / f"cache/hvpnet_t15_{split}.jsonl")}
        u_rows = {row["id"]: row for row in load_jsonl(root / f"cache/umt_t15_{split}.jsonl")}
        h_ids = set(h_rows)
        u_ids = set(u_rows)
        common = sorted(h_ids & u_ids)
        token_diff = []
        gold_diff = []
        aligned = []
        for sample_id in common:
            same_tokens = h_rows[sample_id]["tokens"] == u_rows[sample_id]["tokens"]
            same_gold = h_rows[sample_id]["gold"] == u_rows[sample_id]["gold"]
            if not same_tokens:
                token_diff.append(sample_id)
            if not same_gold:
                gold_diff.append(sample_id)
            if same_tokens and same_gold:
                aligned.append(sample_id)
        overlap_with_other_splits = sorted(used_ids & set(common))
        used_ids.update(common)
        manifest["splits"][split] = {
            "hvpnet_count": len(h_rows),
            "umt_count": len(u_rows),
            "hvpnet_only": sorted(h_ids - u_ids),
            "umt_only": sorted(u_ids - h_ids),
            "common_count": len(common),
            "tokens_diff_count": len(token_diff),
            "gold_diff_count": len(gold_diff),
            "aligned_count": len(aligned),
            "aligned_ids": aligned,
            "token_diff_examples": token_diff[:10],
            "gold_diff_examples": gold_diff[:10],
            "overlap_with_other_splits": overlap_with_other_splits,
        }
    return manifest


def precompute(rows: list[dict[str, Any]]) -> None:
    type_to_idx = {ent_type: idx for idx, ent_type in enumerate(ENTITY_TYPES)}
    for row in rows:
        row["_gold_entities"] = [tuple(item) for item in row["gold_entities"]]
        row["_gold_set"] = set(row["_gold_entities"])
        row["_mm_ent_probs"] = entity_probability_map(row["topk_mm"])
        row["_text_ent_probs"] = entity_probability_map(row["topk_text"])
        row["_top1_entities"] = set(extract_entities(row["topk_mm"][0]["seq"]))
        topk_entities = [extract_entities(item["seq"]) for item in row["topk_mm"]]
        row["_topk_entities"] = topk_entities
        candidate_min_probs = np.full((len(topk_entities), len(ENTITY_TYPES)), np.inf, dtype=np.float64)
        for idx, entities in enumerate(topk_entities):
            for start, end, ent_type in entities:
                prob = float(row["_mm_ent_probs"].get((start, end, ent_type), 0.0))
                type_idx = type_to_idx[ent_type]
                if prob < candidate_min_probs[idx, type_idx]:
                    candidate_min_probs[idx, type_idx] = prob
        row["_candidate_min_probs"] = candidate_min_probs


def gold_entity_scores(
    rows: list[dict[str, Any]],
    indices: np.ndarray,
    distribution: str = "mm",
) -> dict[str, list[float]]:
    scores: dict[str, list[float]] = {ent_type: [] for ent_type in ENTITY_TYPES}
    map_key = "_mm_ent_probs" if distribution == "mm" else "_text_ent_probs"
    for idx in indices:
        row = rows[int(idx)]
        ent_probs = row[map_key]
        for start, end, ent_type in row["_gold_entities"]:
            probs = class_probabilities(ent_probs, (start, end))
            scores[ent_type].append(entity_nc(probs, ent_type, SCORE_NAME))
    return scores


def entity_reachability(rows: list[dict[str, Any]], distribution: str = "mm") -> dict[str, float]:
    map_key = "_mm_ent_probs" if distribution == "mm" else "_text_ent_probs"
    values: dict[str, list[bool]] = {ent_type: [] for ent_type in ENTITY_TYPES}
    values["ALL"] = []
    for row in rows:
        ent_probs = row[map_key]
        for start, end, ent_type in row["_gold_entities"]:
            reachable = float(ent_probs.get((start, end, ent_type), 0.0)) > 0.0
            values[ent_type].append(reachable)
            values["ALL"].append(reachable)
    return {key: float(np.mean(vals)) if vals else 0.0 for key, vals in values.items()}


def entity_cp_class_table(rows: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(rows)
    indices = np.arange(n)
    out: dict[str, Any] = {}
    reach = entity_reachability(rows, "mm")
    for target in TARGETS:
        stats = {ent_type: {"coverage": [], "size": [], "cal_n": []} for ent_type in ENTITY_TYPES}
        for seed in SEEDS:
            rng = np.random.default_rng(seed)
            perm = rng.permutation(indices)
            cal_idx = perm[: n // 2]
            eval_idx = perm[n // 2 :]
            cal_scores = gold_entity_scores(rows, cal_idx, "mm")
            thresholds = calibrate_class_thresholds(cal_scores, target)
            for ent_type in ENTITY_TYPES:
                stats[ent_type]["cal_n"].append(float(len(cal_scores[ent_type])))
            fold_cov = {ent_type: [] for ent_type in ENTITY_TYPES}
            fold_size = {ent_type: [] for ent_type in ENTITY_TYPES}
            for idx in eval_idx:
                row = rows[int(idx)]
                for start, end, ent_type in row["_gold_entities"]:
                    probs = class_probabilities(row["_mm_ent_probs"], (start, end))
                    pred = entity_prediction_set(probs, SCORE_NAME, thresholds)
                    fold_cov[ent_type].append(ent_type in pred)
                    fold_size[ent_type].append(len(pred))
            for ent_type in ENTITY_TYPES:
                if fold_cov[ent_type]:
                    stats[ent_type]["coverage"].append(float(np.mean(fold_cov[ent_type])))
                    stats[ent_type]["size"].append(float(np.mean(fold_size[ent_type])))
        out[str(target)] = {
            ent_type: {
                "coverage": mean_std(stats[ent_type]["coverage"]),
                "size": mean_std(stats[ent_type]["size"]),
                "cal_n": mean_std(stats[ent_type]["cal_n"]),
                "reachability": reach[ent_type],
            }
            for ent_type in ENTITY_TYPES
        }
    return out


def confidence_check(rows: list[dict[str, Any]]) -> dict[str, Any]:
    top1 = [float(row["topk_mm"][0]["p"]) for row in rows]
    gold = [float(row["topk_mm"][row["gold_rank_mm"] - 1]["p"]) if int(row["gold_rank_mm"]) > 0 else 0.0 for row in rows]
    ranks = [float(row["gold_rank_mm"]) if int(row["gold_rank_mm"]) > 0 else 501.0 for row in rows]
    return {"top1_p": summary(top1), "gold_p": summary(gold), "gold_rank": summary(ranks)}


def mm_text_entity_cp(rows: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(rows)
    indices = np.arange(n)
    target = 0.95
    out = {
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
        tau_mm = calibrate_class_thresholds(gold_entity_scores(rows, cal_idx, "mm"), target)
        tau_text = calibrate_class_thresholds(gold_entity_scores(rows, cal_idx, "text"), target)
        for idx in eval_idx:
            row = rows[int(idx)]
            for start, end, ent_type in row["_gold_entities"]:
                probs_mm = class_probabilities(row["_mm_ent_probs"], (start, end))
                probs_text = class_probabilities(row["_text_ent_probs"], (start, end))
                pred_mm = entity_prediction_set(probs_mm, SCORE_NAME, tau_mm)
                pred_text = entity_prediction_set(probs_text, SCORE_NAME, tau_text)
                out[ent_type]["mm_coverage"].append(ent_type in pred_mm)
                out[ent_type]["text_coverage"].append(ent_type in pred_text)
                out[ent_type]["mm_size"].append(len(pred_mm))
                out[ent_type]["text_size"].append(len(pred_text))
                out[ent_type]["different"].append(pred_mm != pred_text)
    return {
        ent_type: {
            "mm_coverage": float(np.mean(values["mm_coverage"])),
            "text_coverage": float(np.mean(values["text_coverage"])),
            "mm_size": float(np.mean(values["mm_size"])),
            "text_size": float(np.mean(values["text_size"])),
            "different_ratio": float(np.mean(values["different"])),
        }
        for ent_type, values in out.items()
    }


def confidence_bin(prob: float) -> str:
    if prob < 0.6:
        return "<0.6"
    if prob <= 0.9:
        return "0.6-0.9"
    return ">0.9"


def false_positive_strata(rows: list[dict[str, Any]]) -> dict[str, Any]:
    unique_counts: Counter[str] = Counter()
    unique_total = 0
    by_bin_values = {bucket: {"sizes": [], "empty": []} for bucket in ["<0.6", "0.6-0.9", ">0.9"]}
    for row in rows:
        for start, end, ent_type in row["_top1_entities"]:
            if (start, end, ent_type) in row["_gold_set"]:
                continue
            prob = class_probabilities(row["_mm_ent_probs"], (start, end))[ent_type]
            unique_counts[confidence_bin(prob)] += 1
            unique_total += 1

    indices = np.arange(len(rows))
    for seed in SEEDS:
        rng = np.random.default_rng(seed)
        perm = rng.permutation(indices)
        cal_idx = perm[: len(rows) // 2]
        eval_idx = perm[len(rows) // 2 :]
        thresholds = calibrate_class_thresholds(gold_entity_scores(rows, cal_idx, "mm"), 0.95)
        for idx in eval_idx:
            row = rows[int(idx)]
            for start, end, ent_type in row["_top1_entities"]:
                if (start, end, ent_type) in row["_gold_set"]:
                    continue
                probs = class_probabilities(row["_mm_ent_probs"], (start, end))
                bucket = confidence_bin(probs[ent_type])
                pred = entity_prediction_set(probs, SCORE_NAME, thresholds)
                by_bin_values[bucket]["sizes"].append(float(len(pred)))
                by_bin_values[bucket]["empty"].append(float(len(pred) == 0))

    return {
        "unique_total": unique_total,
        "bins": {
            bucket: {
                "count": unique_counts[bucket],
                "avg_size": mean_std(by_bin_values[bucket]["sizes"]),
                "empty_ratio": mean_std(by_bin_values[bucket]["empty"]),
            }
            for bucket in ["<0.6", "0.6-0.9", ">0.9"]
        },
    }


def full_sequence_tau(rows: list[dict[str, Any]], indices: np.ndarray, target: float) -> float:
    scores = []
    for idx in indices:
        row = rows[int(idx)]
        gold_rank = int(row["gold_rank_mm"])
        scores.append(1.0 if gold_rank <= 0 else 1.0 - float(row["topk_mm"][gold_rank - 1]["p"]))
    return conformal_quantile(scores, target)


def accepted_integrated_indices(row: dict[str, Any], thresholds: dict[str, float]) -> list[int]:
    min_probs = np.array([1.0 - thresholds[ent_type] for ent_type in ENTITY_TYPES], dtype=np.float64)
    accepted = np.all(row["_candidate_min_probs"] >= min_probs[None, :], axis=1)
    return np.flatnonzero(accepted).astype(int).tolist()


def integrated_table(rows: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(rows)
    indices = np.arange(n)
    out: dict[str, Any] = {}
    for target in INTEGRATED_TARGETS:
        fold_stats = {
            method: {bucket: {"coverage": [], "size": []} for bucket in ENTITY_COUNT_BUCKETS}
            for method in ["full", "integrated_no_sidak", "integrated_sidak"]
        }
        fold_counts = {bucket: [] for bucket in ENTITY_COUNT_BUCKETS}
        for seed in SEEDS:
            rng = np.random.default_rng(seed)
            perm = rng.permutation(indices)
            cal_idx = perm[: n // 2]
            eval_idx = perm[n // 2 :]
            full_tau = full_sequence_tau(rows, cal_idx, target)
            cal_scores = gold_entity_scores(rows, cal_idx, "mm")
            no_sidak_tau = calibrate_class_thresholds(cal_scores, target)
            sidak_cache: dict[float, dict[str, float]] = {}
            seed_stats = {
                method: {bucket: {"coverage": [], "size": []} for bucket in ENTITY_COUNT_BUCKETS}
                for method in ["full", "integrated_no_sidak", "integrated_sidak"]
            }
            for idx in eval_idx:
                row = rows[int(idx)]
                bucket = int(row["n_ent_gold"])
                if bucket not in seed_stats["full"]:
                    continue
                topk = row["topk_mm"]
                gold_rank = int(row["gold_rank_mm"])
                full_indices = deterministic_set(topk, SCORE_NAME, full_tau).indices
                seed_stats["full"][bucket]["coverage"].append(is_covered(topk, gold_rank, SCORE_NAME, full_tau))
                seed_stats["full"][bucket]["size"].append(len(full_indices))

                no_sidak_indices = accepted_integrated_indices(row, no_sidak_tau)
                seed_stats["integrated_no_sidak"][bucket]["coverage"].append(
                    gold_rank > 0 and gold_rank - 1 in no_sidak_indices
                )
                seed_stats["integrated_no_sidak"][bucket]["size"].append(len(no_sidak_indices))

                shat = max(1, int(row["n_ent_pred"]))
                sidak_target = target ** (1.0 / shat)
                if sidak_target not in sidak_cache:
                    sidak_cache[sidak_target] = calibrate_class_thresholds(cal_scores, sidak_target)
                sidak_indices = accepted_integrated_indices(row, sidak_cache[sidak_target])
                seed_stats["integrated_sidak"][bucket]["coverage"].append(
                    gold_rank > 0 and gold_rank - 1 in sidak_indices
                )
                seed_stats["integrated_sidak"][bucket]["size"].append(len(sidak_indices))
            for bucket in ENTITY_COUNT_BUCKETS:
                if seed_stats["full"][bucket]["coverage"]:
                    fold_counts[bucket].append(float(len(seed_stats["full"][bucket]["coverage"])))
                for method in fold_stats:
                    if seed_stats[method][bucket]["coverage"]:
                        fold_stats[method][bucket]["coverage"].append(
                            float(np.mean(seed_stats[method][bucket]["coverage"]))
                        )
                        fold_stats[method][bucket]["size"].append(float(np.mean(seed_stats[method][bucket]["size"])))
        out[str(target)] = {
            method: {
                str(bucket): {
                    "coverage": mean_std(values["coverage"]),
                    "size": mean_std(values["size"]),
                    "n_eval_per_fold": mean_std(fold_counts[bucket]),
                }
                for bucket, values in buckets.items()
            }
            for method, buckets in fold_stats.items()
        }
    return out


def sample_checks(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    indices = np.arange(len(rows))
    rng = np.random.default_rng(SEEDS[0])
    perm = rng.permutation(indices)
    cal_idx = perm[: len(rows) // 2]
    thresholds = calibrate_class_thresholds(gold_entity_scores(rows, cal_idx, "mm"), 0.95)
    out = []
    for idx in perm[len(rows) // 2 :]:
        row = rows[int(idx)]
        for start, end, ent_type in row["_gold_entities"]:
            probs = class_probabilities(row["_mm_ent_probs"], (start, end))
            out.append(
                {
                    "id": row["id"],
                    "span": [start, end],
                    "span_tokens": row["tokens"][start : end + 1],
                    "true_type": ent_type,
                    "p_ent": probs,
                    "tau_w": thresholds,
                    "pred_set": sorted(entity_prediction_set(probs, SCORE_NAME, thresholds)),
                }
            )
            if len(out) == 3:
                return out
    return out


def fmt(stat: dict[str, float], digits: int = 4) -> str:
    return f"{stat['mean']:.{digits}f}±{stat['std']:.{digits}f}"


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    manifest = build_intersection_manifest(root)
    manifest_path = root / "cache/xbackbone_intersection_t15.json"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    umt_rows = load_jsonl(root / "cache/umt_t15_test.jsonl")
    hvp_rows = load_jsonl(root / "cache/hvpnet_t15_test.jsonl")
    precompute(umt_rows)
    precompute(hvp_rows)

    payload = {
        "intersection": {
            split: {
                key: value
                for key, value in data.items()
                if key not in {"aligned_ids", "hvpnet_only", "umt_only"}
            }
            for split, data in manifest["splits"].items()
        },
        "umt_entity_table": entity_cp_class_table(umt_rows),
        "hvpnet_entity_table": entity_cp_class_table(hvp_rows),
        "umt_confidence": confidence_check(umt_rows),
        "hvpnet_confidence": confidence_check(hvp_rows),
        "umt_mm_text_095": mm_text_entity_cp(umt_rows),
        "umt_false_positive": false_positive_strata(umt_rows),
        "umt_integrated": integrated_table(umt_rows),
        "umt_reachability": {
            "sequence": float(np.mean([int(row["gold_rank_mm"]) > 0 for row in umt_rows])),
            "entity": entity_reachability(umt_rows, "mm"),
        },
        "hvpnet_reachability": {
            "sequence": float(np.mean([int(row["gold_rank_mm"]) > 0 for row in hvp_rows])),
            "entity": entity_reachability(hvp_rows, "mm"),
        },
        "sample_checks": sample_checks(umt_rows),
    }
    print(json.dumps(payload, ensure_ascii=False))

    print("\nIntersection manifest")
    print("split\taligned\ttoken_diff\tgold_diff\th_only\tu_only")
    for split, data in manifest["splits"].items():
        print(
            f"{split}\t{data['aligned_count']}\t{data['tokens_diff_count']}\t"
            f"{data['gold_diff_count']}\t{len(data['hvpnet_only'])}\t{len(data['umt_only'])}"
        )

    print("\nUMT entity CP nc1")
    print("target\tclass\tcoverage\tsize\treachability\tcal_n")
    for target, target_data in payload["umt_entity_table"].items():
        for ent_type in ENTITY_TYPES:
            item = target_data[ent_type]
            print(
                f"{target}\t{ent_type}\t{fmt(item['coverage'])}\t{fmt(item['size'], 2)}\t"
                f"{item['reachability']:.4f}\t{fmt(item['cal_n'], 1)}"
            )

    print("\nHVPNeT entity CP nc1")
    print("target\tclass\tcoverage\tsize\treachability")
    for target, target_data in payload["hvpnet_entity_table"].items():
        for ent_type in ENTITY_TYPES:
            item = target_data[ent_type]
            print(
                f"{target}\t{ent_type}\t{fmt(item['coverage'])}\t{fmt(item['size'], 2)}\t"
                f"{item['reachability']:.4f}"
            )

    print("\nConfidence")
    print("backbone\tmetric\tmean\tp50\tp95\tmax")
    for name, conf in [("UMT", payload["umt_confidence"]), ("HVPNeT", payload["hvpnet_confidence"])]:
        for metric, stat in conf.items():
            print(f"{name}\t{metric}\t{stat['mean']:.4f}\t{stat['p50']:.4f}\t{stat['p95']:.4f}\t{stat['max']:.4f}")

    print("\nUMT entity mm-vs-text at target=0.95")
    print("class\tmm_cov\ttext_cov\tmm_size\ttext_size\tdiff_ratio")
    for ent_type, item in payload["umt_mm_text_095"].items():
        print(
            f"{ent_type}\t{item['mm_coverage']:.4f}\t{item['text_coverage']:.4f}\t"
            f"{item['mm_size']:.2f}\t{item['text_size']:.2f}\t{item['different_ratio']:.4f}"
        )

    print("\nUMT false-positive strata")
    print("bin\tcount\tavg_size\tempty_ratio")
    for bucket, item in payload["umt_false_positive"]["bins"].items():
        print(f"{bucket}\t{item['count']}\t{fmt(item['avg_size'], 3)}\t{fmt(item['empty_ratio'], 4)}")

    print("\nUMT integrated table")
    print("target\tmethod\tn_ent\tcoverage\tsize\tn")
    for target, target_data in payload["umt_integrated"].items():
        for method in ["full", "integrated_no_sidak", "integrated_sidak"]:
            for bucket in ENTITY_COUNT_BUCKETS:
                item = target_data[method][str(bucket)]
                print(
                    f"{target}\t{method}\t{bucket}\t{fmt(item['coverage'])}\t"
                    f"{fmt(item['size'], 2)}\t{fmt(item['n_eval_per_fold'], 1)}"
                )

    print("\nSample checks")
    print(json.dumps(payload["sample_checks"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
