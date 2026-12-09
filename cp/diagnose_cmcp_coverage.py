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
SCORES: list[CMCPScoreName] = ["cm", "text", "mm"]
TARGETS = [0.90, 0.95, 0.975]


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
        return {"n": 0, "mean": 0.0, "p50": 0.0, "p90": 0.0, "p95": 0.0, "max": 0.0, "unique": 0}

    def q(prob: float) -> float:
        if len(values) == 1:
            return values[0]
        pos = (len(values) - 1) * prob
        lo = math.floor(pos)
        hi = math.ceil(pos)
        return values[lo] if lo == hi else values[lo] * (hi - pos) + values[hi] * (pos - lo)

    return {
        "n": len(values),
        "mean": statistics.mean(values),
        "p50": q(0.50),
        "p90": q(0.90),
        "p95": q(0.95),
        "max": values[-1],
        "unique": len(set(values)),
    }


def fmt(stat: dict[str, float], digits: int = 4) -> str:
    return f"{stat['mean']:.{digits}f}±{stat['std']:.{digits}f}"


def precompute(rows: list[dict[str, Any]]) -> None:
    for row in rows:
        row["_gold_entities"] = [tuple(item) for item in row["gold_entities"]]
        row["_mm_ent_probs"] = entity_probability_map(row["topk_mm"])
        row["_text_ent_probs"] = entity_probability_map(row["topk_text"])


def split_domains(rows: list[dict[str, Any]]) -> dict[str, np.ndarray]:
    values = np.array([float(row["v_delta"]) for row in rows], dtype=np.float64)
    lo = float(np.quantile(values, 1.0 / 3.0))
    hi = float(np.quantile(values, 2.0 / 3.0))
    return {
        "all": np.arange(len(rows), dtype=np.int64),
        "high": np.flatnonzero(values >= hi).astype(np.int64),
        "low": np.flatnonzero(values <= lo).astype(np.int64),
        "_bounds": np.array([lo, hi], dtype=np.float64),
    }


def gold_scores(rows: list[dict[str, Any]], indices: np.ndarray, score_name: CMCPScoreName) -> dict[str, list[float]]:
    scores = {ent_type: [] for ent_type in ENTITY_TYPES}
    for idx in indices:
        row = rows[int(idx)]
        for start, end, ent_type in row["_gold_entities"]:
            probs_mm = class_probabilities(row["_mm_ent_probs"], (start, end))
            probs_text = class_probabilities(row["_text_ent_probs"], (start, end))
            scores[ent_type].append(cmcp_nc(probs_mm[ent_type], probs_text[ent_type], score_name))
    return scores


def thresholds(scores: dict[str, list[float]], target: float) -> dict[str, float]:
    return {
        ent_type: conformal_quantile(scores[ent_type], target) if scores[ent_type] else math.inf
        for ent_type in ENTITY_TYPES
    }


def evaluate(
    rows: list[dict[str, Any]],
    indices: np.ndarray,
    score_name: CMCPScoreName,
    tau: dict[str, float],
) -> dict[str, dict[str, float]]:
    values = {ent_type: {"coverage": [], "size": []} for ent_type in ENTITY_TYPES}
    values["ALL"] = {"coverage": [], "size": []}
    for idx in indices:
        row = rows[int(idx)]
        for start, end, ent_type in row["_gold_entities"]:
            probs_mm = class_probabilities(row["_mm_ent_probs"], (start, end))
            probs_text = class_probabilities(row["_text_ent_probs"], (start, end))
            pred = prediction_set(probs_mm, probs_text, score_name, tau)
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


def reachability(rows: list[dict[str, Any]], distribution: str) -> dict[str, float]:
    key = "_mm_ent_probs" if distribution == "mm" else "_text_ent_probs"
    values = {ent_type: [] for ent_type in ENTITY_TYPES}
    values["ALL"] = []
    for row in rows:
        ent_probs = row[key]
        for start, end, ent_type in row["_gold_entities"]:
            reachable = float(ent_probs.get((start, end, ent_type), 0.0)) > 0.0
            values[ent_type].append(reachable)
            values["ALL"].append(reachable)
    return {ent_type: float(np.mean(vals)) if vals else 0.0 for ent_type, vals in values.items()}


def marginal_table(rows: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(rows)
    indices = np.arange(n, dtype=np.int64)
    out: dict[str, Any] = {}
    for target in TARGETS:
        out[str(target)] = {}
        for score_name in SCORES:
            fold = {
                ent_type: {"coverage": [], "size": [], "n_entities": []}
                for ent_type in ["ALL", *ENTITY_TYPES]
            }
            for seed in SEEDS:
                rng = np.random.default_rng(seed)
                perm = rng.permutation(indices)
                cal_idx = perm[: n // 2]
                eval_idx = perm[n // 2 :]
                tau = thresholds(gold_scores(rows, cal_idx, score_name), target)
                result = evaluate(rows, eval_idx, score_name, tau)
                for ent_type in ["ALL", *ENTITY_TYPES]:
                    fold[ent_type]["coverage"].append(result[ent_type]["coverage"])
                    fold[ent_type]["size"].append(result[ent_type]["size"])
                    fold[ent_type]["n_entities"].append(float(result[ent_type]["n_entities"]))
            out[str(target)][score_name] = {
                ent_type: {
                    "coverage": mean_std(vals["coverage"]),
                    "size": mean_std(vals["size"]),
                    "n_entities": mean_std(vals["n_entities"]),
                }
                for ent_type, vals in fold.items()
            }
    return out


def conditional_table(rows: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(rows)
    indices = np.arange(n, dtype=np.int64)
    domains = split_domains(rows)
    out: dict[str, Any] = {"domains": {}}
    values = [float(row["v_delta"]) for row in rows]
    lo, hi = [float(v) for v in domains["_bounds"]]
    out["domains"]["high"] = {
        "n_samples": len(domains["high"]),
        "v_delta_min": min(float(rows[int(i)]["v_delta"]) for i in domains["high"]),
        "v_delta_max": max(float(rows[int(i)]["v_delta"]) for i in domains["high"]),
        "threshold": hi,
    }
    out["domains"]["low"] = {
        "n_samples": len(domains["low"]),
        "v_delta_min": min(float(rows[int(i)]["v_delta"]) for i in domains["low"]),
        "v_delta_max": max(float(rows[int(i)]["v_delta"]) for i in domains["low"]),
        "threshold": lo,
    }
    out["domains"]["all"] = {"n_samples": len(rows), "v_delta_min": min(values), "v_delta_max": max(values)}
    for target in [0.95]:
        out[str(target)] = {}
        for domain in ["all", "high", "low"]:
            domain_set = set(int(i) for i in domains[domain])
            out[str(target)][domain] = {}
            for score_name in SCORES:
                fold = {ent_type: {"coverage": [], "size": []} for ent_type in ["ALL", *ENTITY_TYPES]}
                for seed in SEEDS:
                    rng = np.random.default_rng(seed)
                    perm = rng.permutation(indices)
                    cal_idx = perm[: n // 2]
                    eval_idx = np.array([idx for idx in perm[n // 2 :] if int(idx) in domain_set], dtype=np.int64)
                    tau = thresholds(gold_scores(rows, cal_idx, score_name), target)
                    result = evaluate(rows, eval_idx, score_name, tau)
                    for ent_type in ["ALL", *ENTITY_TYPES]:
                        fold[ent_type]["coverage"].append(result[ent_type]["coverage"])
                        fold[ent_type]["size"].append(result[ent_type]["size"])
                out[str(target)][domain][score_name] = {
                    ent_type: {"coverage": mean_std(vals["coverage"]), "size": mean_std(vals["size"])}
                    for ent_type, vals in fold.items()
                }
    return out


def quantile_diagnostics(rows: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(rows)
    rng = np.random.default_rng(SEEDS[0])
    perm = rng.permutation(np.arange(n, dtype=np.int64))
    cal_idx = perm[: n // 2]
    out: dict[str, Any] = {}
    for score_name in ["cm", "mm"]:
        score_map = gold_scores(rows, cal_idx, score_name)
        out[score_name] = {}
        for ent_type in ENTITY_TYPES:
            scores = sorted(score_map[ent_type])
            rank = math.ceil((len(scores) + 1) * 0.95)
            tau = math.inf if rank > len(scores) else scores[rank - 1]
            ties_at_tau = sum(1 for score in scores if score == tau)
            below = sum(1 for score in scores if score < tau)
            out[score_name][ent_type] = {
                "summary": summary(scores),
                "rank_095": rank,
                "tau_095": tau,
                "below_tau": below,
                "ties_at_tau": ties_at_tau,
            }
    return out


def same_coverage_efficiency(rows: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(rows)
    indices = np.arange(n, dtype=np.int64)
    domains = split_domains(rows)
    high_set = set(int(i) for i in domains["high"])
    candidate_targets = [0.900 + 0.005 * idx for idx in range(20)]
    records = []
    for score_name in ["cm", "text"]:
        for nominal in candidate_targets:
            covs = []
            sizes = []
            for seed in SEEDS:
                rng = np.random.default_rng(seed)
                perm = rng.permutation(indices)
                cal_idx = perm[: n // 2]
                eval_idx = np.array([idx for idx in perm[n // 2 :] if int(idx) in high_set], dtype=np.int64)
                tau = thresholds(gold_scores(rows, cal_idx, score_name), nominal)
                result = evaluate(rows, eval_idx, score_name, tau)
                covs.append(result["ALL"]["coverage"])
                sizes.append(result["ALL"]["size"])
            records.append({"score": score_name, "nominal": nominal, "coverage": statistics.mean(covs), "size": statistics.mean(sizes)})
    best = None
    for cm_rec in [r for r in records if r["score"] == "cm"]:
        for text_rec in [r for r in records if r["score"] == "text"]:
            gap = abs(cm_rec["coverage"] - text_rec["coverage"])
            if gap <= 0.005 and (best is None or gap < best["coverage_gap"]):
                best = {
                    "cm": cm_rec,
                    "text": text_rec,
                    "coverage_gap": gap,
                    "size_delta_cm_minus_text": cm_rec["size"] - text_rec["size"],
                }
    return {"records": records, "best_pair": best}


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    rows = load_jsonl(root / "cache/umt_t15_test.jsonl")
    precompute(rows)
    payload = {
        "marginal": marginal_table(rows),
        "conditional": conditional_table(rows),
        "reachability": {"mm": reachability(rows, "mm"), "text": reachability(rows, "text")},
        "quantile_diagnostics_seed_20260701": quantile_diagnostics(rows),
        "same_coverage_efficiency_high_v_delta": same_coverage_efficiency(rows),
        "implementation": "deterministic prediction sets; no ACP/randomized boundary in S3.1/S3.2",
    }
    print(json.dumps(payload, ensure_ascii=False))

    print("\nMarginal all-domain class table")
    print("target\tscore\tclass\tcoverage\tsize\treach_mm\treach_text")
    for target in [str(t) for t in TARGETS]:
        for score_name in SCORES:
            for ent_type in ENTITY_TYPES:
                item = payload["marginal"][target][score_name][ent_type]
                print(
                    f"{target}\t{score_name}\t{ent_type}\t{fmt(item['coverage'])}\t"
                    f"{fmt(item['size'], 2)}\t{payload['reachability']['mm'][ent_type]:.4f}\t"
                    f"{payload['reachability']['text'][ent_type]:.4f}"
                )

    print("\nConditional 0.95 ALL table")
    print("domain\tscore\tcoverage\tsize")
    for domain in ["all", "high", "low"]:
        for score_name in SCORES:
            item = payload["conditional"]["0.95"][domain][score_name]["ALL"]
            print(f"{domain}\t{score_name}\t{fmt(item['coverage'])}\t{fmt(item['size'], 2)}")

    print("\nQuantile diagnostics seed 20260701")
    print(json.dumps(payload["quantile_diagnostics_seed_20260701"], ensure_ascii=False))

    print("\nSame-coverage high-v_delta best pair")
    print(json.dumps(payload["same_coverage_efficiency_high_v_delta"]["best_pair"], ensure_ascii=False))


if __name__ == "__main__":
    main()
