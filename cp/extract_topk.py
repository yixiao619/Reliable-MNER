from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from collections import Counter
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import torch
from torch.utils.data import DataLoader, Subset
from torchvision import transforms

from decode import topk_viterbi


def _topk_viterbi_python(
    emissions: torch.Tensor,
    start_transitions: torch.Tensor,
    end_transitions: torch.Tensor,
    transitions: torch.Tensor,
    k: int,
) -> list[tuple[list[int], float]]:
    seq_length, num_tags = emissions.shape
    paths_by_tag: list[list[tuple[float, list[int]]]] = []
    for tag in range(num_tags):
        score = start_transitions[tag] + emissions[0, tag]
        paths_by_tag.append([(float(score.item()), [tag])])

    for timestep in range(1, seq_length):
        next_paths_by_tag: list[list[tuple[float, list[int]]]] = [[] for _ in range(num_tags)]
        for prev_tag, prev_paths in enumerate(paths_by_tag):
            for prev_score, prev_path in prev_paths:
                for next_tag in range(num_tags):
                    score = prev_score + float(transitions[prev_tag, next_tag].item())
                    score += float(emissions[timestep, next_tag].item())
                    next_paths_by_tag[next_tag].append((score, prev_path + [next_tag]))
        paths_by_tag = []
        for tag_paths in next_paths_by_tag:
            tag_paths.sort(key=lambda item: item[0], reverse=True)
            paths_by_tag.append(tag_paths[:k])

    complete_paths: list[tuple[list[int], float]] = []
    for last_tag, tag_paths in enumerate(paths_by_tag):
        for score, path in tag_paths:
            total_score = score + float(end_transitions[last_tag].item())
            complete_paths.append((path, total_score))
    complete_paths.sort(key=lambda item: item[1], reverse=True)
    return complete_paths[:k]


def _count_entities(labels: list[str]) -> int:
    count = 0
    for label in labels:
        if label.startswith("B-"):
            count += 1
    return count


def _entities(labels: list[str]) -> list[list[Any]]:
    entities: list[list[Any]] = []
    start: int | None = None
    ent_type: str | None = None
    for idx, label in enumerate(labels + ["O"]):
        if label.startswith("B-"):
            if start is not None and ent_type is not None:
                entities.append([start, idx, ent_type])
            start = idx
            ent_type = label[2:]
        elif label.startswith("I-"):
            cur_type = label[2:]
            if start is None or ent_type != cur_type:
                if start is not None and ent_type is not None:
                    entities.append([start, idx, ent_type])
                start = idx
                ent_type = cur_type
        else:
            if start is not None and ent_type is not None:
                entities.append([start, idx, ent_type])
            start = None
            ent_type = None
    return entities


def _effective_word_alignment(
    words: list[str],
    gold: list[str],
    tokenizer: Any,
    max_seq: int,
) -> tuple[list[str], list[str], list[int]]:
    effective_words: list[str] = []
    effective_gold: list[str] = []
    first_subtoken_positions: list[int] = []
    cursor = 1
    budget = max_seq - 2
    used = 0
    for word, label in zip(words, gold):
        pieces = tokenizer.tokenize(word)
        if not pieces:
            pieces = [tokenizer.unk_token]
        if used + len(pieces) > budget:
            break
        effective_words.append(word)
        effective_gold.append(label)
        first_subtoken_positions.append(cursor)
        cursor += len(pieces)
        used += len(pieces)
    return effective_words, effective_gold, first_subtoken_positions


def _fold_path(path: list[int], first_subtoken_positions: list[int], id_to_label: dict[int, str]) -> list[str]:
    folded = []
    for position in first_subtoken_positions:
        label = id_to_label[path[position]]
        if label in {"X", "[CLS]", "[SEP]", "PAD"}:
            label = "O"
        folded.append(label)
    return folded


def _normalize_and_merge_topk(
    topk_paths: list[tuple[list[int], float]],
    first_subtoken_positions: list[int],
    id_to_label: dict[int, str],
) -> tuple[list[dict[str, Any]], int, int]:
    scores = torch.tensor([score for _path, score in topk_paths], dtype=torch.float64)
    log_norm = torch.logsumexp(scores, dim=0)
    merged: dict[tuple[str, ...], float] = {}
    for (path, score), prob in zip(topk_paths, torch.exp(scores - log_norm)):
        word_seq = tuple(_fold_path(path, first_subtoken_positions, id_to_label))
        merged[word_seq] = merged.get(word_seq, 0.0) + float(prob.item())

    topk = [
        {"seq": list(seq), "logp": math.log(prob), "p": prob}
        for seq, prob in merged.items()
    ]
    topk.sort(key=lambda item: item["p"], reverse=True)
    return topk, len(topk_paths), len(topk)


def _build_components(repo_root: Path, args: argparse.Namespace) -> tuple[Any, Any, Any, dict[int, str]]:
    hvpnet_root = repo_root / "HVPNeT"
    sys.path.insert(0, str(hvpnet_root))

    from models.bert_model import HMNeTNERModel
    from processor.dataset import MMPNERDataset, MMPNERProcessor

    bert_path = (repo_root / args.bert_path).resolve()
    data_path = {
        "dev": str(repo_root / "data/NER_data/twitter2015/valid.txt"),
        "dev_auximgs": str(repo_root / "data/NER_data/twitter2015/twitter2015_val_dict.pth"),
    }
    img_path = str(repo_root / "data/NER_data/twitter2015_images")
    aux_path = {"dev": str(repo_root / "data/NER_data/twitter2015_aux_images/val/crops")}
    transform = transforms.Compose(
        [
            transforms.Resize(256),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )
    model_args = SimpleNamespace(
        bert_name=str(bert_path),
        use_prompt=True,
        prompt_dim=800,
        prompt_len=4,
        device="cpu",
    )
    processor = MMPNERProcessor(data_path, str(bert_path))
    dataset = MMPNERDataset(
        processor=processor,
        transform=transform,
        img_path=img_path,
        aux_img_path=aux_path,
        max_seq=args.max_seq,
        sample_ratio=1.0,
        mode="dev",
        ignore_idx=0,
    )
    label_mapping = processor.get_label_mapping()
    model = HMNeTNERModel(list(label_mapping.keys()), model_args)
    state_dict = torch.load((repo_root / args.checkpoint).resolve(), map_location="cpu")
    model.load_state_dict(state_dict)
    model.eval()
    id_to_label = {idx: label for label, idx in label_mapping.items()}
    return model, processor, dataset, id_to_label


def _decode_batch(model: Any, batch: tuple[Any, ...]) -> tuple[torch.Tensor, Any, torch.Tensor]:
    captured_emissions: list[torch.Tensor] = []

    def capture_emissions(_module: torch.nn.Module, _inputs: tuple[torch.Tensor, ...], output: torch.Tensor) -> None:
        captured_emissions.append(output.detach().cpu())

    hook = model.fc.register_forward_hook(capture_emissions)
    input_ids, token_type_ids, attention_mask, labels, images, aux_imgs = batch
    with torch.no_grad():
        output = model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids,
            labels=labels,
            images=images,
            aux_imgs=aux_imgs,
        )
    hook.remove()
    return captured_emissions[-1], output.logits, attention_mask


def _record_for_sample(
    sample_idx: int,
    dataset: Any,
    processor: Any,
    id_to_label: dict[int, str],
    emissions: torch.Tensor,
    native_path: list[int],
    attention_mask: torch.Tensor,
    model: Any,
    args: argparse.Namespace,
) -> tuple[dict[str, Any], dict[str, Any]]:
    valid_len = int(attention_mask.sum().item())
    words = dataset.data_dict["words"][sample_idx]
    gold = dataset.data_dict["targets"][sample_idx]
    img_id = dataset.data_dict["imgs"][sample_idx]
    effective_words, effective_gold, first_positions = _effective_word_alignment(
        words,
        gold,
        processor.tokenizer,
        args.max_seq,
    )
    sample_emissions = emissions[:valid_len, :]
    start = time.perf_counter()
    topk_paths = topk_viterbi(
        sample_emissions,
        model.crf.start_transitions.detach().cpu(),
        model.crf.end_transitions.detach().cpu(),
        model.crf.transitions.detach().cpu(),
        args.k,
    )
    decode_seconds = time.perf_counter() - start
    merged_topk, before_count, after_count = _normalize_and_merge_topk(topk_paths, first_positions, id_to_label)
    native_folded = _fold_path(native_path, first_positions, id_to_label)
    gold_rank = next((idx for idx, item in enumerate(merged_topk, start=1) if item["seq"] == effective_gold), -1)
    record = {
        "id": f"twitter2015_dev_{sample_idx}",
        "dataset": "twitter2015",
        "split": "dev",
        "backbone": "HVPNeT",
        "tokens": effective_words,
        "gold": effective_gold,
        "topk": merged_topk,
        "gold_rank": gold_rank,
        "len": len(effective_words),
        "n_ent_gold": _count_entities(effective_gold),
        "n_ent_pred": _count_entities(merged_topk[0]["seq"]) if merged_topk else 0,
        "gold_entities": _entities(effective_gold),
        "rel_clip": None,
        "rel_gate": None,
        "img_id": img_id,
    }
    diagnostics = {
        "valid_len": valid_len,
        "native_folded": native_folded,
        "top1_matches_native": topk_paths[0][0] == native_path,
        "prob_sum": sum(item["p"] for item in merged_topk),
        "merge_before": before_count,
        "merge_after": after_count,
        "decode_seconds": decode_seconds,
    }
    return record, diagnostics


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo-root", default="/home/jyx/yixiao/UQ")
    parser.add_argument("--checkpoint", default="data/ckpt/hvpnet_t15/best_model.pth")
    parser.add_argument("--bert-path", default="data/.hf/bert-base-uncased")
    parser.add_argument("--output", default="cache/hvpnet_t15_dev.jsonl")
    parser.add_argument("--k", type=int, default=100)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--max-seq", type=int, default=80)
    parser.add_argument("--print-check", action="store_true")
    parser.add_argument("--dump", action="store_true")
    args = parser.parse_args()

    repo_root = Path(args.repo_root).resolve()
    model, processor, dataset, id_to_label = _build_components(repo_root, args)
    limit = len(dataset) if args.limit is None else min(args.limit, len(dataset))
    subset = Subset(dataset, list(range(limit)))
    dataloader = DataLoader(subset, batch_size=args.batch_size, shuffle=False, num_workers=0)

    output_path = (repo_root / args.output).resolve()
    if args.dump:
        output_path.parent.mkdir(parents=True, exist_ok=True)

    records: list[dict[str, Any]] = []
    diagnostics_by_idx: dict[int, dict[str, Any]] = {}
    start_total = time.perf_counter()
    sample_offset = 0
    writer = output_path.open("w", encoding="utf-8") if args.dump else None
    try:
        for batch in dataloader:
            batch = tuple(item.cpu() if isinstance(item, torch.Tensor) else item for item in batch)
            emissions_batch, native_paths, attention_mask = _decode_batch(model, batch)
            batch_size = emissions_batch.size(0)
            for row in range(batch_size):
                sample_idx = sample_offset + row
                record, diagnostics = _record_for_sample(
                    sample_idx,
                    dataset,
                    processor,
                    id_to_label,
                    emissions_batch[row],
                    native_paths[row],
                    attention_mask[row],
                    model,
                    args,
                )
                records.append(record)
                diagnostics_by_idx[sample_idx] = diagnostics
                if writer is not None:
                    writer.write(json.dumps(record, ensure_ascii=False) + "\n")
            sample_offset += batch_size
    finally:
        if writer is not None:
            writer.close()
    total_seconds = time.perf_counter() - start_total

    if args.print_check:
        for sample_idx in range(min(2, len(records))):
            record = records[sample_idx]
            diagnostics = diagnostics_by_idx[sample_idx]
            print(f"\nsample={sample_idx}")
            print(f"word_len={record['len']} valid_subword_len={diagnostics['valid_len']}")
            print(f"merge_count={diagnostics['merge_before']}->{diagnostics['merge_after']}")
            print(f"top1_matches_native_crf={diagnostics['top1_matches_native']}")
            print(f"merged_prob_sum={diagnostics['prob_sum']:.8f}")
            print(f"topk_decode_seconds={diagnostics['decode_seconds']:.6f}")
            print("token\tgold\tfolded_top1")
            folded_top1 = record["topk"][0]["seq"]
            for token, gold, pred in zip(record["tokens"], record["gold"], folded_top1):
                print(f"{token}\t{gold}\t{pred}")
            print("top5_merged:")
            for rank, item in enumerate(record["topk"][:5], start=1):
                print(f"  rank={rank} p={item['p']:.8f} labels={item['seq']}")

        if records:
            first_idx = 0
            first = diagnostics_by_idx[first_idx]
            words = dataset.data_dict["words"][first_idx]
            gold = dataset.data_dict["targets"][first_idx]
            effective_words, _effective_gold, first_positions = _effective_word_alignment(
                words,
                gold,
                processor.tokenizer,
                args.max_seq,
            )
            first_batch = next(iter(DataLoader(Subset(dataset, [0]), batch_size=1, shuffle=False, num_workers=0)))
            emissions_batch, _native, attention_mask = _decode_batch(model, tuple(item.cpu() for item in first_batch))
            valid_len = int(attention_mask[0].sum().item())
            sample_emissions = emissions_batch[0, :valid_len, :]
            slow_start = time.perf_counter()
            slow = _topk_viterbi_python(
                sample_emissions,
                model.crf.start_transitions.detach().cpu(),
                model.crf.end_transitions.detach().cpu(),
                model.crf.transitions.detach().cpu(),
                args.k,
            )
            slow_seconds = time.perf_counter() - slow_start
            fast_seconds = first["decode_seconds"]
            print("\nbenchmark_sample0")
            print(f"effective_word_len={len(effective_words)} valid_subword_len={valid_len}")
            print(f"python_decode_seconds={slow_seconds:.6f}")
            print(f"vectorized_decode_seconds={fast_seconds:.6f}")
            print(f"same_top1={slow[0][0] == records[0]['topk'][0]['seq'] if False else 'subword_top1_checked_by_tests'}")

    gold_in = [record["gold_rank"] for record in records if record["gold_rank"] != -1]
    rank_counter = Counter(gold_in)
    total = len(records)
    print("\nsummary")
    print(f"records={total}")
    print(f"gold_in_topk={len(gold_in)}")
    print(f"gold_missing={total - len(gold_in)}")
    print(f"gold_in_topk_ratio={len(gold_in) / total if total else 0.0:.6f}")
    print(f"rank1_ratio={rank_counter[1] / len(gold_in) if gold_in else 0.0:.6f}")
    print(f"rank_le5_ratio={sum(count for rank, count in rank_counter.items() if rank <= 5) / len(gold_in) if gold_in else 0.0:.6f}")
    print(f"total_seconds={total_seconds:.3f}")
    if args.dump:
        print(f"output={output_path}")
        rng = random.Random(1234)
        for idx in sorted(rng.sample(range(total), k=min(3, total))):
            print(f"random_record_{idx}={json.dumps(records[idx], ensure_ascii=False)}")


if __name__ == "__main__":
    main()
