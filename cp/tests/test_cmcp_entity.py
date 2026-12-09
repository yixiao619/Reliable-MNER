import math

from cp.cmcp_entity import (
    class_probabilities,
    cmcp_nc,
    combined_probability,
    entity_probability_map,
    weighted_cmcp_nc,
    weighted_combined_probability,
)


def test_sarah_dual_distribution_known_answer() -> None:
    # Tokens: Sarah is from New York City
    y1 = ["O", "O", "O", "B-LOC", "I-LOC", "I-LOC"]
    y2 = ["B-PER", "O", "O", "B-LOC", "I-LOC", "I-LOC"]
    y3 = ["O", "O", "O", "B-ORG", "I-ORG", "I-ORG"]
    y4 = ["B-PER", "O", "O", "O", "O", "O"]
    topk_mm = [
        {"seq": y1, "p": 0.50},
        {"seq": y2, "p": 0.40},
        {"seq": y3, "p": 0.05},
        {"seq": y4, "p": 0.05},
    ]
    topk_text = [
        {"seq": y1, "p": 0.35},
        {"seq": y2, "p": 0.25},
        {"seq": y3, "p": 0.20},
        {"seq": y4, "p": 0.20},
    ]

    mm_probs = class_probabilities(entity_probability_map(topk_mm), (3, 5))
    text_probs = class_probabilities(entity_probability_map(topk_text), (3, 5))
    assert math.isclose(mm_probs["LOC"], 0.90)
    assert math.isclose(text_probs["LOC"], 0.60)
    assert math.isclose(cmcp_nc(mm_probs["LOC"], text_probs["LOC"], "cm"), 1.0 - math.sqrt(0.9 * 0.6))


def test_cmcp_degenerates_to_text_when_distributions_match() -> None:
    for prob in [0.0, 0.1, 0.5, 1.0]:
        assert math.isclose(cmcp_nc(prob, prob, "cm"), cmcp_nc(prob, prob, "text"))
        assert math.isclose(combined_probability(prob, prob, "cm"), prob)


def test_cmcp_score_between_mm_and_text_when_visual_strengthens() -> None:
    p_text = 0.60
    p_mm = 0.90
    nc_mm = cmcp_nc(p_mm, p_text, "mm")
    nc_text = cmcp_nc(p_mm, p_text, "text")
    nc_cm = cmcp_nc(p_mm, p_text, "cm")
    assert nc_mm < nc_cm < nc_text


def test_weighted_cmcp_degenerates_to_geometric_mean_and_mm() -> None:
    p_mm = 0.90
    p_text = 0.60
    assert math.isclose(weighted_cmcp_nc(p_mm, p_text, 0.5), cmcp_nc(p_mm, p_text, "cm"))
    assert math.isclose(weighted_combined_probability(p_mm, p_text, 0.5), math.sqrt(p_mm * p_text))
    assert math.isclose(weighted_cmcp_nc(p_mm, p_text, 1.0), cmcp_nc(p_mm, p_text, "mm"))
    assert math.isclose(weighted_combined_probability(p_mm, p_text, 1.0), p_mm)
