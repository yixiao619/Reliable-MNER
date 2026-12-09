from __future__ import annotations

from cp.entity_cp import entity_probability_map


def test_sarah_entity_probability_aggregation() -> None:
    topk = [
        {
            "seq": ["O", "O", "O", "B-LOC", "I-LOC", "I-LOC"],
            "p": 0.48,
        },
        {
            "seq": ["B-PER", "O", "O", "B-LOC", "I-LOC", "I-LOC"],
            "p": 0.28,
        },
        {
            "seq": ["O", "O", "O", "B-LOC", "I-LOC", "O"],
            "p": 0.22,
        },
        {
            "seq": ["B-PER", "O", "O", "O", "O", "O"],
            "p": 0.02,
        },
    ]

    probs = entity_probability_map(topk)

    assert abs(probs[(3, 5, "LOC")] - (0.48 + 0.28)) < 1e-12
    assert abs(probs[(0, 0, "PER")] - (0.28 + 0.02)) < 1e-12
