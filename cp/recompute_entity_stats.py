from __future__ import annotations

import argparse
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import torch

from decode import topk_viterbi
from entities import extract_entities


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
KS = [100, 200, 500, 1000, 2000]
OLD_ENTITY_COUNT = {
    100: {"0": 0.622222, "1": 0.920518, "2": 0.815217, "3+": 0.673913},
    200: {"0": 0.666667, "1": 0.939002, "2": 0.840580, "3+": 0.724638},
    500: {"0": 0.688889, "1": 0.955638, "2": 0.869565, "3+": 0.775362},
    1000: {"0": 0.688889, "1": 0.963031, "2": 0.902174, "3+": 0.811594},
    2000: {"0": 0.711111, "1": 0.964880, "2": 0.920290, "3+": 0.826087},
}
OLD_ENTITY_LEVEL = {
    100: {"ALL": 0.946048, "PER": 0.977072, "LOC": 0.965009, "ORG": 0.924303, "MISC": 0.849785},
    200: {"ALL": 0.959849, "PER": 0.987654, "LOC": 0.970534, "ORG": 0.952191, "MISC": 0.875536},
    500: {"ALL": 0.970514, "PER": 0.994709, "LOC": 0.979742, "ORG": 0.968127, "MISC": 0.892704},
    1000: {"ALL": 0.977415, "PER": 0.996473, "LOC": 0.987109, "ORG": 0.972112, "MISC": 0.914163},
    2000: {"ALL": 0.981179, "PER": 0.996473, "LOC": 0.992634, "ORG": 0.980080, "MISC": 0.918455},
}


def _entity_bin(n_entities: int) -> str:
    return "3+" if n_entities >= 3 else str(n_entities)


def _fold_path(path: list[int], first_positions: list[int]) -> list[str]:
    folded = []
    for position in first_positions:
        label = ID_TO_LABEL[path[position]]
        if label in {"X", "[CLS]", "[SEP]", "PAD"}:
            label = "O"
        folded.append(label)
    return folded


def _fold_prefix(top_paths: list[tuple[list[int], float]], entry: dict[str, Any], k: int) -> list[list[str]]:
    out: list[list[str]] = []
    seen: set[tuple[str, ...]] = set()
    for path, _score in top_paths[:k]:
        folded = tuple(_fold_path(path, entry["first_subtoken_positions"]))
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
        pos for positions in entry["subword_positions"] for pos in positions[1:]
    }
    for pos in first_positions:
        mask[pos, list(CONTENT_IDS)] = True
    for pos in continuation_positions:
        mask[pos, 10] = True
    return mask


def _seqeval_entities(labels: list[str]) -> list[tuple[int, int, str]]:
    from seqeval.metrics.sequence_labeling import get_entities

    return [(start, end, ent_type) for ent_type, start, end in get_entities(labels)]


def _validate_spans(entries: list[dict[str, Any]]) -> int:
    bad = 0
    for entry in entries:
        labels = entry["gold"]
        for start, end, ent_type in extract_entities(labels):
            if start > end or end >= len(labels):
                bad += 1
                break
            span = labels[start : end + 1]
            if any((not label.endswith("-" + ent_type)) for label in span):
                bad += 1
                break
    return bad


def _print_delta_table(title: str, old: dict[int, dict[str, float]], new: dict[int, dict[str, float]], cols: list[str]) -> None:
    print(f"\n{title}")
    print("K\t" + "\t".join(cols))
    for k in KS:
        values = []
        for col in cols:
            new_value = new[k][col]
            old_value = old[k][col]
            values.append(f"{old_value:.6f}->{new_value:.6f} ({new_value - old_value:+.6f})")
        print(f"{k}\t" + "\t".join(values))


def _scan_masked(entries: list[dict[str, Any]], crf: dict[str, torch.Tensor]) -> tuple[dict[int, dict[str, float]], dict[int, dict[str, float]], float]:
    ent_count_totals: dict[str, int] = defaultdict(int)
    ent_count_hits = {k: defaultdict(int) for k in KS}
    entity_totals: dict[str, int] = defaultdict(int)
    entity_hits = {k: defaultdict(int) for k in KS}
    entity_total_all = 0
    entity_hit_all = {k: 0 for k in KS}

    start = time.perf_counter()
    for entry in entries:
        gold_entities = extract_entities(entry["gold"])
        ent_bin = _entity_bin(len(gold_entities))
        ent_count_totals[ent_bin] += 1
        entity_total_all += len(gold_entities)
        for _s, _e, ent_type in gold_entities:
            entity_totals[ent_type] += 1
        top_paths = topk_viterbi(
            entry["emissions"],
            crf["start_transitions"],
            crf["end_transitions"],
            crf["transitions"],
            max(KS),
            allowed_mask=_allowed_mask(entry),
        )
        folded_by_k = {k: _fold_prefix(top_paths, entry, k) for k in KS}
        for k in KS:
            hit = any(path == entry["gold"] for path in folded_by_k[k])
            ent_count_hits[k][ent_bin] += int(hit)
            candidate_entities = set()
            for folded in folded_by_k[k]:
                candidate_entities.update(extract_entities(folded))
            for gold_entity in gold_entities:
                if gold_entity in candidate_entities:
                    entity_hit_all[k] += 1
                    entity_hits[k][gold_entity[2]] += 1
    elapsed = time.perf_counter() - start

    ent_count_table = {
        k: {
            bucket: ent_count_hits[k][bucket] / ent_count_totals[bucket] if ent_count_totals[bucket] else 0.0
            for bucket in ["0", "1", "2", "3+"]
        }
        for k in KS
    }
    entity_level_table = {
        k: {
            "ALL": entity_hit_all[k] / entity_total_all if entity_total_all else 0.0,
            **{
                ent_type: entity_hits[k][ent_type] / entity_totals[ent_type] if entity_totals[ent_type] else 0.0
                for ent_type in ["PER", "LOC", "ORG", "MISC"]
            },
        }
        for k in KS
    }
    return ent_count_table, entity_level_table, elapsed


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo-root", default="/home/jyx/yixiao/UQ")
    parser.add_argument("--cache", default="cache/emissions_hvpnet_t15_dev.pt")
    parser.add_argument("--no-scan", action="store_true")
    args = parser.parse_args()

    payload = torch.load((Path(args.repo_root) / args.cache).resolve(), map_location="cpu", weights_only=False)
    entries = payload["entries"]

    new_counts = Counter(len(extract_entities(entry["gold"])) for entry in entries)
    print("n_ent_gold_new_distribution")
    for key in sorted(new_counts):
        print(f"{key}\t{new_counts[key]}")
    print(f"3+\t{sum(count for n, count in new_counts.items() if n >= 3)}")

    original_zero = [entry for entry in entries if entry["n_ent_gold"] == 0]
    original_zero_now_nonzero = sum(1 for entry in original_zero if extract_entities(entry["gold"]))
    print(f"original_zero_bucket_size={len(original_zero)}")
    print(f"original_zero_now_has_entity={original_zero_now_nonzero}")

    seqeval_matches = 0
    seqeval_mismatches = []
    for entry in entries:
        ours = extract_entities(entry["gold"])
        theirs = _seqeval_entities(entry["gold"])
        if ours == theirs:
            seqeval_matches += 1
        elif len(seqeval_mismatches) < 3:
            seqeval_mismatches.append({"id": entry["id"], "gold": entry["gold"], "ours": ours, "seqeval": theirs})
    print(f"seqeval_match_ratio={seqeval_matches / len(entries):.6f}")
    print(f"seqeval_mismatches={seqeval_mismatches}")
    print(f"span_self_consistency_bad={_validate_spans(entries)}")

    new_zero = [entry for entry in entries if len(extract_entities(entry["gold"])) == 0]
    all_o_zero = sum(1 for entry in new_zero if all(label == "O" for label in entry["gold"]))
    print(f"new_zero_bucket_size={len(new_zero)}")
    print(f"new_zero_all_o_count={all_o_zero}")
    for entry in new_zero[:2]:
        print(
            "zero_example="
            + repr(
                {
                    "id": entry["id"],
                    "tokens": entry["tokens"],
                    "gold": entry["gold"],
                    "top1": "computed_in_scan" if args.no_scan else None,
                }
            )
        )

    if args.no_scan:
        return

    ent_count_table, entity_level_table, elapsed = _scan_masked(entries, payload["crf"])
    print(f"masked_rescan_seconds={elapsed:.3f}")
    _print_delta_table("entity_level_reachability_old_to_new", OLD_ENTITY_LEVEL, entity_level_table, ["ALL", "PER", "LOC", "ORG", "MISC"])
    _print_delta_table("entity_count_reachability_old_to_new", OLD_ENTITY_COUNT, ent_count_table, ["0", "1", "2", "3+"])

    print("\nzero_bucket_examples_with_top1")
    examples_printed = 0
    for entry in entries:
        if len(extract_entities(entry["gold"])) != 0:
            continue
        top_paths = topk_viterbi(
            entry["emissions"],
            payload["crf"]["start_transitions"],
            payload["crf"]["end_transitions"],
            payload["crf"]["transitions"],
            1,
            allowed_mask=_allowed_mask(entry),
        )
        top1 = _fold_path(top_paths[0][0], entry["first_subtoken_positions"])
        print({"id": entry["id"], "tokens": entry["tokens"], "gold": entry["gold"], "top1": top1})
        examples_printed += 1
        if examples_printed == 2:
            break


if __name__ == "__main__":
    main()
