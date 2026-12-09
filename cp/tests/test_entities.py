from __future__ import annotations

from cp.entities import extract_entities


def test_extract_entities_normal_bii() -> None:
    labels = ["O", "B-PER", "I-PER", "I-PER", "O"]
    assert extract_entities(labels) == [(1, 3, "PER")]


def test_extract_entities_orphan_i_starts_span() -> None:
    labels = ["I-MISC", "I-MISC", "O"]
    assert extract_entities(labels) == [(0, 1, "MISC")]


def test_extract_entities_adjacent_same_type_b_forces_split() -> None:
    labels = ["B-ORG", "I-ORG", "B-ORG", "I-ORG"]
    assert extract_entities(labels) == [(0, 1, "ORG"), (2, 3, "ORG")]


def test_extract_entities_type_switch_without_o_closes_span() -> None:
    labels = ["B-PER", "I-PER", "I-ORG", "I-ORG"]
    assert extract_entities(labels) == [(0, 1, "PER"), (2, 3, "ORG")]


def test_extract_entities_all_o_returns_empty() -> None:
    assert extract_entities(["O", "O", "O"]) == []
