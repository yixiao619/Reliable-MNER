from __future__ import annotations

import math
import random
from dataclasses import dataclass
from typing import Literal, Sequence


ScoreName = Literal["nc1", "nc2", "nc3"]


@dataclass(frozen=True)
class PredictionSet:
    indices: list[int]
    sequences: list[list[str]]


def candidate_scores(topk: Sequence[dict], score_name: ScoreName) -> list[float]:
    """Return candidate nonconformity scores in top-K order."""
    if score_name == "nc1":
        return [1.0 - float(item["p"]) for item in topk]
    if score_name == "nc2":
        out: list[float] = []
        total = 0.0
        for item in topk:
            total += float(item["p"])
            out.append(total)
        return out
    if score_name == "nc3":
        return [float(idx) for idx in range(1, len(topk) + 1)]
    raise ValueError(f"unknown score_name: {score_name}")


def gold_score(topk: Sequence[dict], gold_rank: int, score_name: ScoreName) -> float:
    """Return the gold sequence nonconformity score.

    A gold sequence absent from the truncated top-K receives the maximum
    truncated score. It is still not counted as covered by callers because it
    cannot be included in any top-K prediction set.
    """
    if gold_rank <= 0 or gold_rank > len(topk):
        if score_name in {"nc1", "nc2"}:
            return 1.0
        return float(len(topk) + 1)
    return candidate_scores(topk, score_name)[gold_rank - 1]


def conformal_quantile(scores: Sequence[float], target_coverage: float) -> float:
    """Split-conformal threshold for sets defined by score <= tau.

    This is the ascending order statistic at ceil((n + 1) * target_coverage).
    If that rank exceeds n, the threshold is +inf.
    """
    if not scores:
        raise ValueError("scores must not be empty")
    if not 0.0 < target_coverage < 1.0:
        raise ValueError("target_coverage must be in (0, 1)")
    rank = math.ceil((len(scores) + 1) * target_coverage)
    if rank > len(scores):
        return math.inf
    return sorted(float(score) for score in scores)[rank - 1]


def deterministic_set(topk: Sequence[dict], score_name: ScoreName, tau: float) -> PredictionSet:
    scores = candidate_scores(topk, score_name)
    indices = [idx for idx, score in enumerate(scores) if score <= tau]
    return PredictionSet(indices=indices, sequences=[topk[idx]["seq"] for idx in indices])


def next_boundary_probability(scores: Sequence[float], tau: float, score_name: ScoreName) -> tuple[int | None, float]:
    """Return the next excluded index and ACP inclusion probability.

    For nc1/nc2 this is the linear score-space overshoot approximation. For
    nc3 it reduces to fractional-rank overshoot.
    """
    if not scores or math.isinf(tau):
        return None, 0.0
    included = [idx for idx, score in enumerate(scores) if score <= tau]
    next_idx = len(included)
    if next_idx >= len(scores):
        return None, 0.0
    lower = scores[next_idx - 1] if next_idx > 0 else 0.0
    upper = scores[next_idx]
    if score_name == "nc3":
        lower_rank = math.floor(tau)
        next_rank = lower_rank + 1
        next_idx = next_rank - 1
        if next_idx < 0 or next_idx >= len(scores):
            return None, 0.0
        return next_idx, min(1.0, max(0.0, tau - lower_rank))
    if upper <= lower:
        return next_idx, 0.0
    return next_idx, min(1.0, max(0.0, (tau - lower) / (upper - lower)))


def acp_set(
    topk: Sequence[dict],
    score_name: ScoreName,
    tau: float,
    rng: random.Random,
) -> PredictionSet:
    """Randomized ACP set: deterministic prefix plus the next item with V probability."""
    scores = candidate_scores(topk, score_name)
    indices = [idx for idx, score in enumerate(scores) if score <= tau]
    boundary_idx, prob = next_boundary_probability(scores, tau, score_name)
    if boundary_idx is not None and boundary_idx not in indices and rng.random() < prob:
        indices.append(boundary_idx)
        indices.sort()
    return PredictionSet(indices=indices, sequences=[topk[idx]["seq"] for idx in indices])


def is_covered(topk: Sequence[dict], gold_rank: int, score_name: ScoreName, tau: float) -> bool:
    if gold_rank <= 0 or gold_rank > len(topk):
        return False
    return candidate_scores(topk, score_name)[gold_rank - 1] <= tau
