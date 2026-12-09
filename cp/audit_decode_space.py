from __future__ import annotations

import argparse
import math
import statistics
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import torch
from torchcrf import CRF

from decode import topk_viterbi


ID_TO_LABEL = {
    0: "PAD",
    1: "O",
    2: "B-MISC",
    3: "I-MISC",
    4: "B-PER",
    5: "I-PER",
    6: "B-ORG",
    7: "I-ORG",
    8: "B-LOC",
    9: "I-LOC",
    10: "X",
    11: "[CLS]",
    12: "[SEP]",
}
CONTENT_IDS = {1, 2, 3, 4, 5, 6, 7, 8, 9}
SPECIAL_IDS = {0, 10, 11, 12}
KS = [100, 200, 500, 1000, 2000]
LENGTH_KS = [100, 500, 2000]


def _length_bin(length: int) -> str:
    if length <= 10:
        return "1-10"
    if length <= 20:
        return "11-20"
    if length <= 30:
        return "21-30"
    return "31+"


def _entity_bin(n_entities: int) -> str:
    return "3+" if n_entities >= 3 else str(n_entities)


def _entities(labels: list[str]) -> list[tuple[int, int, str]]:
    entities: list[tuple[int, int, str]] = []
    start: int | None = None
    ent_type: str | None = None
    for idx, label in enumerate(labels + ["O"]):
        if label.startswith("B-"):
            if start is not None and ent_type is not None:
                entities.append((start, idx, ent_type))
            start = idx
            ent_type = label[2:]
        elif label.startswith("I-"):
            cur_type = label[2:]
            if start is None or ent_type != cur_type:
                if start is not None and ent_type is not None:
                    entities.append((start, idx, ent_type))
                start = idx
                ent_type = cur_type
        else:
            if start is not None and ent_type is not None:
                entities.append((start, idx, ent_type))
            start = None
            ent_type = None
    return entities


def _is_iob2_legal(labels: list[str]) -> bool:
    prev_type: str | None = None
    for label in labels:
        if label == "O":
            prev_type = None
        elif label.startswith("B-"):
            prev_type = label[2:]
        elif label.startswith("I-"):
            cur_type = label[2:]
            if prev_type != cur_type:
                return False
        else:
            return False
    return True


def _fold_path(path: list[int], first_positions: list[int], sanitize: bool) -> list[str]:
    folded = []
    for position in first_positions:
        label = ID_TO_LABEL[path[position]]
        if sanitize and label in {"X", "[CLS]", "[SEP]", "PAD"}:
            label = "O"
        folded.append(label)
    return folded


def _fold_prefix(
    top_paths: list[tuple[list[int], float]],
    entry: dict[str, Any],
    k: int,
    sanitize: bool,
) -> list[list[str]]:
    out: list[list[str]] = []
    seen: set[tuple[str, ...]] = set()
    for path, _score in top_paths[:k]:
        folded = tuple(_fold_path(path, entry["first_subtoken_positions"], sanitize=sanitize))
        if folded not in seen:
            seen.add(folded)
            out.append(list(folded))
    return out


def _allowed_mask(entry: dict[str, Any]) -> torch.Tensor:
    emissions = entry["emissions"]
    mask = torch.zeros_like(emissions, dtype=torch.bool)
    valid_len = emissions.size(0)
    mask[0, 11] = True
    mask[valid_len - 1, 12] = True
    first_positions = set(entry["first_subtoken_positions"])
    continuation_positions = {
        pos
        for positions in entry["subword_positions"]
        for pos in positions[1:]
    }
    for pos in first_positions:
        mask[pos, list(CONTENT_IDS)] = True
    for pos in continuation_positions:
        mask[pos, 10] = True
    return mask


def _native_decode_folded(payload: dict[str, Any], entry: dict[str, Any]) -> list[str]:
    crf = CRF(len(ID_TO_LABEL), batch_first=False)
    with torch.no_grad():
        crf.start_transitions.copy_(payload["crf"]["start_transitions"])
        crf.end_transitions.copy_(payload["crf"]["end_transitions"])
        crf.transitions.copy_(payload["crf"]["transitions"])
    emissions = entry["emissions"].unsqueeze(1)
    mask = torch.ones(emissions.size(0), 1, dtype=torch.uint8)
    path = crf.decode(emissions, mask)[0]
    return _fold_path(path, entry["first_subtoken_positions"], sanitize=True)


def _scan(payload: dict[str, Any], masked: bool) -> dict[str, Any]:
    entries = payload["entries"]
    crf = payload["crf"]
    hits = {k: 0 for k in KS}
    length_totals: dict[str, int] = defaultdict(int)
    length_hits = {k: defaultdict(int) for k in LENGTH_KS}
    ent_count_totals: dict[str, int] = defaultdict(int)
    ent_count_hits = {k: defaultdict(int) for k in KS}
    entity_totals: dict[str, int] = defaultdict(int)
    entity_hits = {k: defaultdict(int) for k in KS}
    entity_total_all = 0
    entity_hit_all = {k: 0 for k in KS}
    decode_times = []
    legality_bad = 0
    prob_bad = 0
    top1_matches = 0
    mismatches = []
    zero_entity_examples = []

    start_total = time.perf_counter()
    native_crf = CRF(len(ID_TO_LABEL), batch_first=False)
    with torch.no_grad():
        native_crf.start_transitions.copy_(crf["start_transitions"])
        native_crf.end_transitions.copy_(crf["end_transitions"])
        native_crf.transitions.copy_(crf["transitions"])

    for entry in entries:
        allowed = _allowed_mask(entry) if masked else None
        start = time.perf_counter()
        top_paths = topk_viterbi(
            entry["emissions"],
            crf["start_transitions"],
            crf["end_transitions"],
            crf["transitions"],
            max(KS),
            allowed_mask=allowed,
        )
        decode_times.append(time.perf_counter() - start)
        folded_by_k = {k: _fold_prefix(top_paths, entry, k, sanitize=True) for k in KS}
        gold = entry["gold"]
        length_totals[_length_bin(entry["len"])] += 1
        ent_count_totals[_entity_bin(entry["n_ent_gold"])] += 1
        gold_entities = _entities(gold)
        entity_total_all += len(gold_entities)
        for _s, _e, ent_type in gold_entities:
            entity_totals[ent_type] += 1

        for k in KS:
            hit = any(path == gold for path in folded_by_k[k])
            hits[k] += int(hit)
            ent_count_hits[k][_entity_bin(entry["n_ent_gold"])] += int(hit)
            if k in length_hits and hit:
                length_hits[k][_length_bin(entry["len"])] += 1
            candidate_entities = set()
            for folded in folded_by_k[k]:
                candidate_entities.update(_entities(folded))
            for gold_entity in gold_entities:
                if gold_entity in candidate_entities:
                    entity_hit_all[k] += 1
                    entity_hits[k][gold_entity[2]] += 1

        top_folded = folded_by_k[max(KS)]
        if any(not _is_iob2_legal(path) for path in top_folded):
            legality_bad += 1
        scores = torch.tensor([score for _path, score in top_paths], dtype=torch.float64)
        probs = torch.exp(scores - torch.logsumexp(scores, dim=0))
        monotonic = bool(torch.all(probs[:-1] >= probs[1:])) if probs.numel() > 1 else True
        prob_sum = float(probs.sum().item())
        if not monotonic or not (0.99 <= prob_sum <= 1.01):
            prob_bad += 1

        native_path = native_crf.decode(
            entry["emissions"].unsqueeze(1),
            torch.ones(entry["emissions"].size(0), 1, dtype=torch.uint8),
        )[0]
        native_folded = _fold_path(native_path, entry["first_subtoken_positions"], sanitize=True)
        top1_folded = _fold_prefix(top_paths, entry, 1, sanitize=True)[0]
        if top1_folded == native_folded:
            top1_matches += 1
        elif len(mismatches) < 2:
            mismatches.append(
                {
                    "id": entry["id"],
                    "tokens": entry["tokens"],
                    "native_folded": native_folded,
                    "masked_top1": top1_folded,
                }
            )
        if entry["n_ent_gold"] == 0 and len(zero_entity_examples) < 3:
            zero_entity_examples.append(
                {
                    "id": entry["id"],
                    "tokens": entry["tokens"],
                    "gold": gold,
                    "top1": top1_folded,
                }
            )

    count = len(entries)
    return {
        "count": count,
        "total_seconds": time.perf_counter() - start_total,
        "avg_decode_seconds": sum(decode_times) / len(decode_times),
        "overall": {k: hits[k] / count for k in KS},
        "length": {
            k: {
                b: length_hits[k][b] / length_totals[b] if length_totals[b] else 0.0
                for b in ["1-10", "11-20", "21-30", "31+"]
            }
            for k in LENGTH_KS
        },
        "entity_count": {
            k: {
                b: ent_count_hits[k][b] / ent_count_totals[b] if ent_count_totals[b] else 0.0
                for b in ["0", "1", "2", "3+"]
            }
            for k in KS
        },
        "entity_level": {
            k: {
                "ALL": entity_hit_all[k] / entity_total_all if entity_total_all else 0.0,
                **{
                    ent_type: entity_hits[k][ent_type] / entity_totals[ent_type]
                    if entity_totals[ent_type]
                    else 0.0
                    for ent_type in ["PER", "LOC", "ORG", "MISC"]
                },
            }
            for k in KS
        },
        "validation": {
            "iob2_bad_samples": legality_bad,
            "prob_bad_samples": prob_bad,
            "top1_native_fold_match_ratio": top1_matches / count,
            "top1_mismatches": mismatches,
            "zero_entity_count": ent_count_totals["0"],
            "zero_entity_examples": zero_entity_examples,
        },
    }


def _collapse_stats(payload: dict[str, Any]) -> dict[str, Any]:
    crf = payload["crf"]
    counts = []
    leak_candidates = 0
    total_candidates = 0
    for entry in payload["entries"]:
        top_paths = topk_viterbi(
            entry["emissions"],
            crf["start_transitions"],
            crf["end_transitions"],
            crf["transitions"],
            max(KS),
        )
        folded = []
        for path, _score in top_paths:
            labels = _fold_path(path, entry["first_subtoken_positions"], sanitize=False)
            total_candidates += 1
            if any(label in {"X", "[CLS]", "[SEP]", "PAD"} for label in labels):
                leak_candidates += 1
            folded.append(tuple(labels))
        counts.append(len(set(folded)))
    return {
        "mean": statistics.mean(counts),
        "median": statistics.median(counts),
        "min": min(counts),
        "max": max(counts),
        "lt500_ratio": sum(1 for count in counts if count < 500) / len(counts),
        "special_leak_candidates": leak_candidates,
        "total_candidates": total_candidates,
        "special_leak_ratio": leak_candidates / total_candidates,
    }


def _print_table(title: str, rows: list[list[str]]) -> None:
    print(f"\n{title}")
    for row in rows:
        print("\t".join(row))


def _delta(new: float, old: float) -> str:
    return f"{new:.6f} ({new - old:+.6f})"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo-root", default="/home/jyx/yixiao/UQ")
    parser.add_argument("--cache", default="cache/emissions_hvpnet_t15_dev.pt")
    args = parser.parse_args()
    payload = torch.load((Path(args.repo_root) / args.cache).resolve(), map_location="cpu", weights_only=False)

    print("label_table")
    print("id\tlabel\tkind\tmeaning")
    for idx in sorted(ID_TO_LABEL):
        label = ID_TO_LABEL[idx]
        kind = "content" if idx in CONTENT_IDS else "special"
        if label == "X":
            meaning = "non-first subword placeholder"
        elif label == "[CLS]":
            meaning = "BERT CLS position"
        elif label == "[SEP]":
            meaning = "BERT SEP position"
        elif label == "PAD":
            meaning = "padding position"
        else:
            meaning = "word-level IOB2 content label"
        print(f"{idx}\t{label}\t{kind}\t{meaning}")

    print("\ncurrent_code_statement")
    print("folding=take first subword label for each word; continuation subwords ignored")
    print("dedup=yes, folded word-level candidates are deduplicated")
    print("probability_aggregation=yes in extract_topk JSONL path: probabilities of subword paths folding to the same word sequence are summed")

    collapse = _collapse_stats(payload)
    print("\ncollapse_stats_rawK2000_to_word")
    for key, value in collapse.items():
        print(f"{key}={value}")

    trigger_fix = collapse["lt500_ratio"] > 0.1 or collapse["special_leak_ratio"] > 0.001
    print(f"\ntrigger_structured_mask={trigger_fix}")
    if trigger_fix:
        print("reason=significant folded-candidate collapse or special-label leakage detected")
    else:
        print("reason=collapse negligible and no special-label leakage; plateau is model-inherent")

    old = _scan(payload, masked=False)
    if trigger_fix:
        new = _scan(payload, masked=True)
    else:
        new = old

    rows = [["K", "old", "masked", "delta"]]
    for k in KS:
        rows.append([str(k), f"{old['overall'][k]:.6f}", f"{new['overall'][k]:.6f}", f"{new['overall'][k] - old['overall'][k]:+.6f}"])
    _print_table("overall_gold_in_topK", rows)

    rows = [["K", "1-10", "11-20", "21-30", "31+"]]
    for k in LENGTH_KS:
        rows.append([str(k)] + [_delta(new["length"][k][b], old["length"][k][b]) for b in ["1-10", "11-20", "21-30", "31+"]])
    _print_table("length_bin_masked_with_delta", rows)

    rows = [["K", "0", "1", "2", "3+"]]
    for k in KS:
        rows.append([str(k)] + [_delta(new["entity_count"][k][b], old["entity_count"][k][b]) for b in ["0", "1", "2", "3+"]])
    _print_table("entity_count_masked_with_delta", rows)

    rows = [["K", "ALL", "PER", "LOC", "ORG", "MISC"]]
    for k in KS:
        rows.append([str(k)] + [_delta(new["entity_level"][k][b], old["entity_level"][k][b]) for b in ["ALL", "PER", "LOC", "ORG", "MISC"]])
    _print_table("entity_level_reachability_masked_with_delta", rows)

    print("\nvalidation_masked")
    for key, value in new["validation"].items():
        print(f"{key}={value}")
    print(f"masked_total_seconds={new['total_seconds']:.3f}")
    print(f"masked_avg_decode_seconds={new['avg_decode_seconds']:.6f}")
    print(f"old_total_seconds={old['total_seconds']:.3f}")
    print(f"old_avg_decode_seconds={old['avg_decode_seconds']:.6f}")


if __name__ == "__main__":
    main()
