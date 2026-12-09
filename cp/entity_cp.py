from __future__ import annotations

from collections import defaultdict
from typing import Literal, Sequence

try:
    from cp.cp_core import conformal_quantile
    from cp.entities import extract_entities
except ModuleNotFoundError:
    from cp_core import conformal_quantile
    from entities import extract_entities


EntityScoreName = Literal["nc1", "nc2", "nc3"]
ENTITY_TYPES = ["PER", "LOC", "ORG", "MISC"]


def entity_probability_map(topk: Sequence[dict]) -> dict[tuple[int, int, str], float]:
    """Aggregate top-K sequence mass for exact permissive-IOB entity spans."""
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


def entity_nc(class_probs: dict[str, float], ent_type: str, score_name: EntityScoreName) -> float:
    prob = class_probs[ent_type]
    if score_name == "nc1":
        return 1.0 - prob
    if score_name == "nc2":
        if prob <= 0.0:
            return 1.0
        ranked = sorted(ENTITY_TYPES, key=lambda key: (-class_probs[key], ENTITY_TYPES.index(key)))
        total = 0.0
        for label in ranked:
            total += class_probs[label]
            if label == ent_type:
                return total
        return 1.0
    if score_name == "nc3":
        if prob <= 0.0:
            return float(len(ENTITY_TYPES) + 1)
        ranked = sorted(ENTITY_TYPES, key=lambda key: (-class_probs[key], ENTITY_TYPES.index(key)))
        return float(ranked.index(ent_type) + 1)
    raise ValueError(f"unknown score_name: {score_name}")


def calibrate_class_thresholds(
    gold_entity_scores: dict[str, list[float]],
    target_coverage: float,
) -> dict[str, float]:
    thresholds = {}
    for ent_type in ENTITY_TYPES:
        scores = gold_entity_scores[ent_type]
        thresholds[ent_type] = conformal_quantile(scores, target_coverage) if scores else float("inf")
    return thresholds


def entity_prediction_set(
    class_probs: dict[str, float],
    score_name: EntityScoreName,
    thresholds: dict[str, float],
) -> set[str]:
    return {
        ent_type
        for ent_type in ENTITY_TYPES
        if class_probs[ent_type] > 0.0 and entity_nc(class_probs, ent_type, score_name) <= thresholds[ent_type]
    }
