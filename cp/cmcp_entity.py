from __future__ import annotations

import math
from collections import defaultdict
from typing import Literal, Sequence

try:
    from cp.entities import extract_entities
except ModuleNotFoundError:
    from entities import extract_entities


CMCPScoreName = Literal["cm", "text", "mm"]
ENTITY_TYPES = ["PER", "LOC", "ORG", "MISC"]


def entity_probability_map(topk: Sequence[dict]) -> dict[tuple[int, int, str], float]:
    """Aggregate sequence mass for exact permissive-IOB entity spans."""
    probs: dict[tuple[int, int, str], float] = defaultdict(float)
    for item in topk:
        sequence_prob = float(item["p"])
        for entity in set(extract_entities(item["seq"])):
            probs[entity] += sequence_prob
    return dict(probs)


def class_probabilities(
    entity_probs: dict[tuple[int, int, str], float],
    span: tuple[int, int],
) -> dict[str, float]:
    start, end = span
    return {ent_type: float(entity_probs.get((start, end, ent_type), 0.0)) for ent_type in ENTITY_TYPES}


def combined_probability(p_mm: float, p_text: float, score_name: CMCPScoreName) -> float:
    """Return the probability surrogate used by an entity-level CP score.

    ``score_name="cm"`` is multimodal-specific: it requires two independently
    decoded distributions, one with visual input and one with visual input
    bypassed. This score is not definable for a pure-text NER system that has
    only one sequence distribution. If both distributions are identical, the
    geometric mean degenerates exactly to the pure-text probability.
    """
    if score_name == "cm":
        return math.sqrt(max(0.0, p_mm) * max(0.0, p_text))
    if score_name == "text":
        return max(0.0, p_text)
    if score_name == "mm":
        return max(0.0, p_mm)
    raise ValueError(f"unknown score_name: {score_name}")


def cmcp_nc(p_mm: float, p_text: float, score_name: CMCPScoreName) -> float:
    prob = combined_probability(p_mm, p_text, score_name)
    return 1.0 - min(1.0, max(0.0, prob))


def weighted_combined_probability(p_mm: float, p_text: float, beta: float) -> float:
    """Return P_mm**beta * P_text**(1-beta) for beta in [0.5, 1].

    This is the v_delta-adaptive CMCP probability surrogate. beta=0.5
    recovers the symmetric geometric mean used by ``score_name="cm"``;
    beta=1 recovers the multimodal-only probability used by ``score_name="mm"``.
    """
    if not 0.5 <= beta <= 1.0:
        raise ValueError("beta must be in [0.5, 1.0]")
    p_mm = min(1.0, max(0.0, p_mm))
    p_text = min(1.0, max(0.0, p_text))
    if p_mm == 0.0 or p_text == 0.0:
        return 0.0
    return (p_mm**beta) * (p_text ** (1.0 - beta))


def weighted_cmcp_nc(p_mm: float, p_text: float, beta: float) -> float:
    return 1.0 - weighted_combined_probability(p_mm, p_text, beta)


def weighted_prediction_set(
    probs_mm: dict[str, float],
    probs_text: dict[str, float],
    beta: float,
    thresholds: dict[str, float],
) -> set[str]:
    out = set()
    for ent_type in ENTITY_TYPES:
        prob = weighted_combined_probability(probs_mm[ent_type], probs_text[ent_type], beta)
        if prob > 0.0 and 1.0 - prob <= thresholds[ent_type]:
            out.add(ent_type)
    return out


def prediction_set(
    probs_mm: dict[str, float],
    probs_text: dict[str, float],
    score_name: CMCPScoreName,
    thresholds: dict[str, float],
) -> set[str]:
    out = set()
    for ent_type in ENTITY_TYPES:
        prob = combined_probability(probs_mm[ent_type], probs_text[ent_type], score_name)
        if prob > 0.0 and 1.0 - prob <= thresholds[ent_type]:
            out.add(ent_type)
    return out
