from __future__ import annotations

import random

from cp.cp_core import acp_set, deterministic_set, next_boundary_probability


def _table2_topk() -> list[dict]:
    return [
        {"seq": ["Sarah", "O"], "p": 0.48},
        {"seq": ["Sarah", "PER"], "p": 0.28},
        {"seq": ["New York", "LOC"], "p": 0.02},
        {"seq": ["City", "LOC"], "p": 0.00},
    ]


def test_table2_deterministic_nc1_tau_06() -> None:
    topk = _table2_topk()
    pred = deterministic_set(topk, "nc1", tau=0.6)

    assert pred.indices == [0]
    assert pred.sequences == [topk[0]["seq"]]


def test_table2_acp_boundary_probability() -> None:
    topk = _table2_topk()
    scores = [0.52, 0.72, 0.98, 1.0]

    boundary_idx, prob = next_boundary_probability(scores, tau=0.6, score_name="nc1")

    assert boundary_idx == 1
    assert abs(prob - 0.4) < 1e-12


def test_table2_acp_randomizes_between_y1_and_y1_y2() -> None:
    topk = _table2_topk()
    rng = random.Random(20260701)
    draws = [acp_set(topk, "nc1", tau=0.6, rng=rng).indices for _ in range(5000)]

    assert all(draw in ([0], [0, 1]) for draw in draws)
    include_rate = sum(draw == [0, 1] for draw in draws) / len(draws)
    assert abs(include_rate - 0.4) < 0.03
