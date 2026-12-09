from __future__ import annotations

import itertools

import torch
from torchcrf import CRF

from cp.decode import topk_viterbi


def _make_case() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    generator = torch.Generator().manual_seed(20260626)
    seq_length = 3
    num_tags = 4
    emissions = torch.randn(seq_length, num_tags, generator=generator)
    start_transitions = torch.randn(num_tags, generator=generator)
    end_transitions = torch.randn(num_tags, generator=generator)
    transitions = torch.randn(num_tags, num_tags, generator=generator)
    return emissions, start_transitions, end_transitions, transitions


def _score_path(
    path: list[int],
    emissions: torch.Tensor,
    start_transitions: torch.Tensor,
    end_transitions: torch.Tensor,
    transitions: torch.Tensor,
) -> float:
    score = start_transitions[path[0]] + emissions[0, path[0]]
    for timestep in range(1, len(path)):
        score = score + transitions[path[timestep - 1], path[timestep]]
        score = score + emissions[timestep, path[timestep]]
    score = score + end_transitions[path[-1]]
    return float(score.item())


def _brute_force(
    emissions: torch.Tensor,
    start_transitions: torch.Tensor,
    end_transitions: torch.Tensor,
    transitions: torch.Tensor,
) -> list[tuple[list[int], float]]:
    seq_length, num_tags = emissions.shape
    ranked = []
    for path_tuple in itertools.product(range(num_tags), repeat=seq_length):
        path = list(path_tuple)
        score = _score_path(path, emissions, start_transitions, end_transitions, transitions)
        ranked.append((path, score))
    ranked.sort(key=lambda item: item[1], reverse=True)
    return ranked


def test_topk_viterbi_matches_bruteforce_top_10() -> None:
    emissions, start, end, transitions = _make_case()
    expected = _brute_force(emissions, start, end, transitions)[:10]
    actual = topk_viterbi(emissions, start, end, transitions, k=10)

    assert [path for path, _ in actual] == [path for path, _ in expected]
    assert torch.allclose(
        torch.tensor([score for _, score in actual]),
        torch.tensor([score for _, score in expected]),
    )


def test_topk_viterbi_returns_all_paths_when_k_exceeds_path_count() -> None:
    emissions, start, end, transitions = _make_case()
    expected = _brute_force(emissions, start, end, transitions)
    actual = topk_viterbi(emissions, start, end, transitions, k=100)

    assert len(actual) == 64
    assert [path for path, _ in actual] == [path for path, _ in expected]
    assert torch.allclose(
        torch.tensor([score for _, score in actual]),
        torch.tensor([score for _, score in expected]),
    )


def test_top1_matches_real_torchcrf_decode() -> None:
    emissions, start, end, transitions = _make_case()
    num_tags = emissions.size(1)
    crf = CRF(num_tags, batch_first=False)
    with torch.no_grad():
        crf.start_transitions.copy_(start)
        crf.end_transitions.copy_(end)
        crf.transitions.copy_(transitions)

    library_path = crf.decode(emissions.unsqueeze(1), torch.ones(emissions.size(0), 1, dtype=torch.uint8))[0]
    actual_path = topk_viterbi(emissions, start, end, transitions, k=1)[0][0]

    assert actual_path == library_path
