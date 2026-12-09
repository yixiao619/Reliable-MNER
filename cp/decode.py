from __future__ import annotations

import torch


def _validate_inputs(
    emissions: torch.Tensor,
    start_transitions: torch.Tensor,
    end_transitions: torch.Tensor,
    transitions: torch.Tensor,
    k: int,
    allowed_mask: torch.Tensor | None = None,
) -> None:
    if emissions.dim() != 2:
        raise ValueError(f"emissions must have shape (seq_length, num_tags), got {tuple(emissions.shape)}")
    seq_length, num_tags = emissions.shape
    if seq_length <= 0:
        raise ValueError("emissions must contain at least one timestep")
    if start_transitions.shape != (num_tags,):
        raise ValueError("start_transitions must have shape (num_tags,)")
    if end_transitions.shape != (num_tags,):
        raise ValueError("end_transitions must have shape (num_tags,)")
    if transitions.shape != (num_tags, num_tags):
        raise ValueError("transitions must have shape (num_tags, num_tags)")
    if k <= 0:
        raise ValueError("k must be positive")
    if allowed_mask is not None and allowed_mask.shape != emissions.shape:
        raise ValueError("allowed_mask must have the same shape as emissions")


def topk_viterbi(
    emissions: torch.Tensor,
    start_transitions: torch.Tensor,
    end_transitions: torch.Tensor,
    transitions: torch.Tensor,
    k: int,
    allowed_mask: torch.Tensor | None = None,
) -> list[tuple[list[int], float]]:
    """Return the top-k CRF paths sorted by total score descending.

    The score follows pytorch-crf==0.7.2 semantics:
    start[tag_0] + sum_t emissions[t, tag_t]
    + sum_{t>0} transitions[tag_{t-1}, tag_t] + end[last_tag].
    """
    _validate_inputs(emissions, start_transitions, end_transitions, transitions, k, allowed_mask)
    if allowed_mask is not None:
        emissions = emissions.masked_fill(~allowed_mask, -torch.inf)

    seq_length, num_tags = emissions.shape
    device = emissions.device

    scores = start_transitions + emissions[0]
    scores = scores.unsqueeze(1)
    paths = torch.arange(num_tags, device=device, dtype=torch.long).view(num_tags, 1, 1)

    for timestep in range(1, seq_length):
        prev_width = scores.size(1)
        keep = min(k, prev_width * num_tags)
        candidate_scores = scores.unsqueeze(2) + transitions.unsqueeze(1)
        candidate_scores = candidate_scores + emissions[timestep].view(1, 1, num_tags)

        next_scores = []
        next_paths = []
        for next_tag in range(num_tags):
            flat_scores = candidate_scores[:, :, next_tag].reshape(-1)
            top_scores, top_indices = torch.topk(flat_scores, k=keep, largest=True, sorted=True)
            prev_tags = torch.div(top_indices, prev_width, rounding_mode="floor")
            prev_ranks = top_indices.remainder(prev_width)
            selected_paths = paths[prev_tags, prev_ranks]
            next_column = torch.full((keep, 1), next_tag, dtype=torch.long, device=device)
            next_paths.append(torch.cat((selected_paths, next_column), dim=1))
            next_scores.append(top_scores)

        scores = torch.stack(next_scores, dim=0)
        paths = torch.stack(next_paths, dim=0)

    complete_scores = scores + end_transitions.view(num_tags, 1)
    final_keep = min(k, complete_scores.numel())
    top_scores, top_indices = torch.topk(complete_scores.reshape(-1), k=final_keep, largest=True, sorted=True)
    path_width = scores.size(1)
    last_tags = torch.div(top_indices, path_width, rounding_mode="floor")
    path_ranks = top_indices.remainder(path_width)
    top_paths = paths[last_tags, path_ranks]

    return [
        (path.tolist(), float(score.item()))
        for path, score in zip(top_paths.detach().cpu(), top_scores.detach().cpu())
    ]
