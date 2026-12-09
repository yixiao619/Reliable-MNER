from __future__ import annotations

import argparse
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import torch

from decode import topk_viterbi


ID_TO_LABEL = {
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
    0: "PAD",
}


def _fold_path(path: list[int], first_positions: list[int]) -> list[str]:
    folded = []
    for position in first_positions:
        label = ID_TO_LABEL[path[position]]
        if label in {"X", "[CLS]", "[SEP]", "PAD"}:
            label = "O"
        folded.append(label)
    return folded


def _length_bin(length: int) -> str:
    if length <= 10:
        return "1-10"
    if length <= 20:
        return "11-20"
    if length <= 30:
        return "21-30"
    return "31+"


def _entity_bin(n_entities: int) -> str:
    if n_entities >= 3:
        return "3+"
    return str(n_entities)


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


def _fold_prefix(top_paths: list[tuple[list[int], float]], entry: dict[str, Any], k: int) -> list[list[str]]:
    folded_paths: list[list[str]] = []
    seen: set[tuple[str, ...]] = set()
    for path, _score in top_paths[:k]:
        folded = tuple(_fold_path(path, entry["first_subtoken_positions"]))
        if folded in seen:
            continue
        seen.add(folded)
        folded_paths.append(list(folded))
    return folded_paths


def _gold_in_folded(folded_paths: list[list[str]], entry: dict[str, Any]) -> bool:
    return any(path == entry["gold"] for path in folded_paths)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo-root", default="/home/jyx/yixiao/UQ")
    parser.add_argument("--cache", default="cache/emissions_hvpnet_t15_dev.pt")
    parser.add_argument("--ks", default="100,200,500,1000,2000")
    parser.add_argument("--length-ks", default="100,500,2000")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--timing-samples", type=int, default=20)
    args = parser.parse_args()

    repo_root = Path(args.repo_root).resolve()
    payload = torch.load((repo_root / args.cache).resolve(), map_location="cpu", weights_only=False)
    entries = payload["entries"]
    if args.limit is not None:
        entries = entries[: args.limit]
    crf = payload["crf"]
    ks = [int(item) for item in args.ks.split(",")]
    length_ks = [int(item) for item in args.length_ks.split(",")]
    max_k = max(ks)

    hits = {k: 0 for k in ks}
    decode_seconds: list[float] = []
    length_totals: dict[str, int] = defaultdict(int)
    length_hits = {k: defaultdict(int) for k in length_ks}
    entity_count_totals: dict[str, int] = defaultdict(int)
    entity_count_hits = {k: defaultdict(int) for k in ks}
    entity_totals: dict[str, int] = defaultdict(int)
    entity_hits = {k: defaultdict(int) for k in ks}
    entity_total_all = 0
    entity_hit_all = {k: 0 for k in ks}

    start_total = time.perf_counter()
    for entry in entries:
        start = time.perf_counter()
        top_paths = topk_viterbi(
            entry["emissions"],
            crf["start_transitions"],
            crf["end_transitions"],
            crf["transitions"],
            max_k,
        )
        decode_seconds.append(time.perf_counter() - start)
        bin_name = _length_bin(entry["len"])
        ent_bin = _entity_bin(entry["n_ent_gold"])
        gold_entities = _entities(entry["gold"])
        length_totals[bin_name] += 1
        entity_count_totals[ent_bin] += 1
        entity_total_all += len(gold_entities)
        for _start, _end, ent_type in gold_entities:
            entity_totals[ent_type] += 1

        folded_by_k = {k: _fold_prefix(top_paths, entry, k) for k in ks}
        for k in ks:
            hit = _gold_in_folded(folded_by_k[k], entry)
            hits[k] += int(hit)
            entity_count_hits[k][ent_bin] += int(hit)
            if k in length_hits and hit:
                length_hits[k][bin_name] += 1
            candidate_entities = set()
            for folded_path in folded_by_k[k]:
                candidate_entities.update(_entities(folded_path))
            for gold_entity in gold_entities:
                if gold_entity in candidate_entities:
                    entity_hit_all[k] += 1
                    entity_hits[k][gold_entity[2]] += 1
    total_seconds = time.perf_counter() - start_total

    timing_entries = entries[: min(args.timing_samples, len(entries))]
    separate_timing: dict[int, float] = {}
    for k in ks:
        times = []
        for entry in timing_entries:
            start = time.perf_counter()
            topk_viterbi(
                entry["emissions"],
                crf["start_transitions"],
                crf["end_transitions"],
                crf["transitions"],
                k,
            )
            times.append(time.perf_counter() - start)
        separate_timing[k] = sum(times) / len(times) if times else 0.0

    count = len(entries)
    print(f"cache={(repo_root / args.cache).resolve()}")
    print(f"records={count}")
    print(f"max_k={max_k}")
    print(f"total_scan_seconds={total_seconds:.3f}")
    print(f"avg_maxk_decode_seconds={sum(decode_seconds) / len(decode_seconds) if decode_seconds else 0.0:.6f}")
    print("\nK\tgold_in_topK_ratio\tavg_decode_seconds_separate_timing")
    for k in ks:
        print(f"{k}\t{hits[k] / count if count else 0.0:.6f}\t{separate_timing[k]:.6f}")

    print("\nlength_bin_K_ratios")
    print("K\t1-10\t11-20\t21-30\t31+")
    for k in length_ks:
        values = []
        for bin_name in ["1-10", "11-20", "21-30", "31+"]:
            total = length_totals[bin_name]
            values.append(f"{length_hits[k][bin_name] / total if total else 0.0:.6f}")
        print(f"{k}\t" + "\t".join(values))

    print("\nentity_count_K_ratios")
    print("K\t0\t1\t2\t3+")
    for k in ks:
        values = []
        for bin_name in ["0", "1", "2", "3+"]:
            total = entity_count_totals[bin_name]
            values.append(f"{entity_count_hits[k][bin_name] / total if total else 0.0:.6f}")
        print(f"{k}\t" + "\t".join(values))

    print("\nentity_level_reachability")
    print("K\tALL\tPER\tLOC\tORG\tMISC")
    for k in ks:
        values = [f"{entity_hit_all[k] / entity_total_all if entity_total_all else 0.0:.6f}"]
        for ent_type in ["PER", "LOC", "ORG", "MISC"]:
            total = entity_totals[ent_type]
            values.append(f"{entity_hits[k][ent_type] / total if total else 0.0:.6f}")
        print(f"{k}\t" + "\t".join(values))


if __name__ == "__main__":
    main()
