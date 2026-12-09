from __future__ import annotations

import argparse
import json
import math
import statistics
from pathlib import Path
from typing import Any

import numpy as np

try:
    from cp.cp_core import (
        ScoreName,
        candidate_scores,
        conformal_quantile,
        deterministic_set,
        gold_score,
        is_covered,
    )
except ModuleNotFoundError:
    from cp_core import (
        ScoreName,
        candidate_scores,
        conformal_quantile,
        deterministic_set,
        gold_score,
        is_covered,
    )


TARGETS = [0.80, 0.90, 0.95, 0.975]
SCORES: list[ScoreName] = ["nc1", "nc2", "nc3"]
SEEDS = [20260701 + idx for idx in range(20)]


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def _mean_std(values: list[float]) -> dict[str, float]:
    if len(values) == 1:
        return {"mean": values[0], "std": 0.0}
    return {"mean": statistics.mean(values), "std": statistics.pstdev(values)}


def _format_pm(stat: dict[str, float], digits: int = 4) -> str:
    return f"{stat['mean']:.{digits}f}±{stat['std']:.{digits}f}"


def _evaluate_splits(rows: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(rows)
    indices = np.arange(n)
    out: dict[str, Any] = {}
    cal_ratio_values: list[float] = []
    for score_name in SCORES:
        out[score_name] = {}
        for target in TARGETS:
            coverages: list[float] = []
            sizes: list[float] = []
            reachabilities: list[float] = []
            taus: list[float] = []
            for seed in SEEDS:
                rng = np.random.default_rng(seed)
                perm = rng.permutation(indices)
                cal_size = n // 2
                cal_idx = perm[:cal_size]
                eval_idx = perm[cal_size:]
                cal_ratio_values.append(cal_size / n)
                cal_scores = [
                    gold_score(rows[idx]["topk_mm"], rows[idx]["gold_rank_mm"], score_name)
                    for idx in cal_idx
                ]
                tau = conformal_quantile(cal_scores, target)
                taus.append(tau)
                covered = []
                set_sizes = []
                reachable = []
                for idx in eval_idx:
                    row = rows[idx]
                    topk = row["topk_mm"]
                    covered.append(is_covered(topk, row["gold_rank_mm"], score_name, tau))
                    set_sizes.append(len(deterministic_set(topk, score_name, tau).indices))
                    reachable.append(row["gold_rank_mm"] != -1)
                coverages.append(float(np.mean(covered)))
                sizes.append(float(np.mean(set_sizes)))
                reachabilities.append(float(np.mean(reachable)))
            out[score_name][str(target)] = {
                "coverage": _mean_std(coverages),
                "size": _mean_std(sizes),
                "reachability": _mean_std(reachabilities),
                "tau": _mean_std([float(tau) if math.isfinite(tau) else 501.0 for tau in taus]),
            }
    out["cal_ratio"] = _mean_std(cal_ratio_values)
    return out


def _whole_test_text_mm_diagnostic(rows: list[dict[str, Any]], target: float = 0.95) -> dict[str, float]:
    mm_scores = [gold_score(row["topk_mm"], row["gold_rank_mm"], "nc1") for row in rows]
    text_scores = [gold_score(row["topk_text"], row["gold_rank_text"], "nc1") for row in rows]
    tau_mm = conformal_quantile(mm_scores, target)
    tau_text = conformal_quantile(text_scores, target)
    different = 0
    sizes_mm: list[int] = []
    sizes_text: list[int] = []
    for row in rows:
        mm_set = {tuple(seq) for seq in deterministic_set(row["topk_mm"], "nc1", tau_mm).sequences}
        text_set = {tuple(seq) for seq in deterministic_set(row["topk_text"], "nc1", tau_text).sequences}
        different += int(mm_set != text_set)
        sizes_mm.append(len(mm_set))
        sizes_text.append(len(text_set))
    return {
        "target": target,
        "tau_mm": float(tau_mm),
        "tau_text": float(tau_text),
        "different_ratio": different / len(rows),
        "avg_size_mm": statistics.mean(sizes_mm),
        "avg_size_text": statistics.mean(sizes_text),
    }


def _sample_checks(rows: list[dict[str, Any]], tau: float) -> list[dict[str, Any]]:
    samples = []
    for row in rows[:3]:
        nc_value = gold_score(row["topk_mm"], row["gold_rank_mm"], "nc1")
        pred = deterministic_set(row["topk_mm"], "nc1", tau)
        samples.append(
            {
                "id": row["id"],
                "tokens": row["tokens"],
                "gold": row["gold"],
                "gold_rank_mm": row["gold_rank_mm"],
                "nc1_gold": nc_value,
                "tau": tau,
                "set_size": len(pred.indices),
                "set_first3": pred.sequences[:3],
            }
        )
    return samples


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo-root", default="/home/jyx/yixiao/UQ")
    parser.add_argument("--test-cache", default="cache/hvpnet_t15_test.jsonl")
    args = parser.parse_args()
    repo_root = Path(args.repo_root).resolve()
    rows = _load_jsonl(repo_root / args.test_cache)
    results = _evaluate_splits(rows)
    diagnostic = _whole_test_text_mm_diagnostic(rows, target=0.95)
    tau_for_samples = conformal_quantile(
        [gold_score(row["topk_mm"], row["gold_rank_mm"], "nc1") for row in rows],
        0.95,
    )
    sample_checks = _sample_checks(rows, tau_for_samples)
    payload = {
        "records": len(rows),
        "seeds": SEEDS,
        "results": results,
        "mm_text_diagnostic": diagnostic,
        "sample_checks": sample_checks,
        "overshoot_selection": {
            "nc1_nc2": "linear score-space overshoot V=(tau-s_prev)/(s_next-s_prev)",
            "nc3": "fractional-rank overshoot V=tau-floor(tau)",
            "reason": "Matches Table 2 hand calculation and is the monotone local interpolation used for the ACP boundary item.",
        },
    }
    print(json.dumps(payload, ensure_ascii=False))

    print("\nMM deterministic full-sequence CP table")
    print("score\ttarget\tcoverage\tavg_size\treachability\ttau")
    for score_name in SCORES:
        for target in TARGETS:
            item = results[score_name][str(target)]
            print(
                f"{score_name}\t{target:.3f}\t"
                f"{_format_pm(item['coverage'])}\t"
                f"{_format_pm(item['size'], 2)}\t"
                f"{_format_pm(item['reachability'])}\t"
                f"{_format_pm(item['tau'], 3)}"
            )
    print("\nmm_text_nc1_target_095=" + json.dumps(diagnostic, ensure_ascii=False))
    print("sample_checks=" + json.dumps(sample_checks, ensure_ascii=False))


if __name__ == "__main__":
    main()
