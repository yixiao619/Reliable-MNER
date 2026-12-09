from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
UMT_ROOT = REPO_ROOT / "UMT"
if str(UMT_ROOT) not in sys.path:
    sys.path.insert(0, str(UMT_ROOT))
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from cp.decode import topk_viterbi  # noqa: E402
from cp.entities import extract_entities  # noqa: E402
from cp.umt_topk_smoke import (  # noqa: E402
    assert_umt_label_space,
    build_allowed_mask,
    fold_subwords_to_words,
    load_model,
    masked_emissions,
)
from cp.umt_visual_activity import forward_emissions_and_gate, make_trans_matrix  # noqa: E402
from my_bert.tokenization import BertTokenizer  # noqa: E402
from run_mtmner_crf import MNERProcessor, convert_mm_examples_to_features  # noqa: E402


ENTITY_TYPES = ["PER", "LOC", "ORG", "MISC"]
SPLIT_READERS = {
    "train": "get_train_examples",
    "dev": "get_dev_examples",
    "test": "get_test_examples",
}
SPECIAL_LABELS = {"PAD", "X", "[CLS]", "[SEP]"}


def summary(values: list[float]) -> dict[str, float]:
    if not values:
        return {}
    values = sorted(float(v) for v in values)

    def q(pos: float) -> float:
        idx = min(len(values) - 1, max(0, round(pos * (len(values) - 1))))
        return values[idx]

    return {
        "mean": float(statistics.fmean(values)),
        "std": float(statistics.pstdev(values)) if len(values) > 1 else 0.0,
        "min": values[0],
        "p25": q(0.25),
        "median": q(0.50),
        "p75": q(0.75),
        "p95": q(0.95),
        "max": values[-1],
    }


def strict_iob2_legal(labels: list[str]) -> bool:
    previous_type: str | None = None
    previous_inside = False
    for label in labels:
        if label == "O":
            previous_type = None
            previous_inside = False
            continue
        prefix, ent_type = label.split("-", 1)
        if prefix == "B":
            previous_type = ent_type
            previous_inside = True
            continue
        if prefix == "I" and previous_inside and previous_type == ent_type:
            continue
        return False
    return True


def gold_rank(gold: list[str], topk: list[dict[str, Any]]) -> int:
    for idx, item in enumerate(topk, start=1):
        if item["seq"] == gold:
            return idx
    return -1


def validate_topk(topk: list[dict[str, Any]], gold: list[str], rank: int) -> bool:
    probs = [float(item["p"]) for item in topk]
    if not probs:
        return False
    monotone = all(left >= right for left, right in zip(probs, probs[1:]))
    prob_sum = sum(probs)
    no_leak = all(tag not in SPECIAL_LABELS for item in topk for tag in item["seq"])
    return monotone and 0.99 <= prob_sum <= 1.01 and no_leak and gold_rank(gold, topk) == rank


def topk_word_distribution(
    emissions: torch.Tensor,
    label_ids: torch.Tensor,
    id2label: dict[int, str],
    label2id: dict[str, int],
    num_labels: int,
    crf: torch.nn.Module,
    k: int,
) -> list[dict[str, Any]]:
    allowed = build_allowed_mask(label_ids.cpu(), label2id, num_labels)
    masked = masked_emissions(emissions.cpu(), allowed)
    decoded = topk_viterbi(
        masked,
        crf.start_transitions.detach().cpu(),
        crf.end_transitions.detach().cpu(),
        crf.transitions.detach().cpu(),
        k,
    )
    decoded = [(path, score) for path, score in decoded if math.isfinite(score)]
    scores = torch.tensor([score for _path, score in decoded], dtype=torch.float64)
    probs = torch.exp(scores - torch.logsumexp(scores, dim=0)).tolist()
    items: list[dict[str, Any]] = []
    seen: set[tuple[str, ...]] = set()
    for (path, score), prob in zip(decoded, probs):
        seq = tuple(fold_subwords_to_words(path, label_ids.tolist(), id2label))
        if seq in seen:
            continue
        seen.add(seq)
        items.append({"seq": list(seq), "logp": float(score), "p": float(prob)})
    return items


def entity_reach(gold_entities: list[tuple[int, int, str]], topk: list[dict[str, Any]]) -> tuple[int, Counter[str]]:
    candidates: set[tuple[int, int, str]] = set()
    for item in topk:
        candidates.update(extract_entities(item["seq"]))
    hit_by_type: Counter[str] = Counter()
    hits = 0
    for ent in gold_entities:
        if ent in candidates:
            hits += 1
            hit_by_type[ent[2]] += 1
    return hits, hit_by_type


def kl_shared(text_topk: list[dict[str, Any]], mm_topk: list[dict[str, Any]]) -> tuple[float, float, float, int]:
    text = {tuple(item["seq"]): item for item in text_topk}
    mm = {tuple(item["seq"]): item for item in mm_topk}
    shared = sorted(set(text) & set(mm))
    if not shared:
        return float("nan"), 0.0, 0.0, 0
    text_mass = sum(float(text[key]["p"]) for key in shared)
    mm_mass = sum(float(mm[key]["p"]) for key in shared)
    text_scores = torch.tensor([float(text[key]["logp"]) for key in shared], dtype=torch.float64)
    mm_scores = torch.tensor([float(mm[key]["logp"]) for key in shared], dtype=torch.float64)
    text_log_probs = text_scores - torch.logsumexp(text_scores, dim=0)
    mm_log_probs = mm_scores - torch.logsumexp(mm_scores, dim=0)
    text_probs = torch.exp(text_log_probs)
    return float(torch.sum(text_probs * (text_log_probs - mm_log_probs)).item()), float(text_mass), float(mm_mass), len(shared)


def read_rel_clip(repo_root: Path, split: str) -> dict[str, float | None]:
    rel: dict[str, float | None] = {}
    path = repo_root / "cache" / f"hvpnet_t15_{split}.jsonl"
    with path.open(encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            rel[row["id"]] = row.get("rel_clip")
    return rel


def load_hvpnet_schema(repo_root: Path, split: str) -> dict[str, str]:
    path = repo_root / "cache" / f"hvpnet_t15_{split}.jsonl"
    with path.open(encoding="utf-8") as f:
        row = json.loads(next(f))
    return {key: type(value).__name__ for key, value in row.items()}


def emission_payload(
    split: str,
    entries: list[dict[str, Any]],
    crf: torch.nn.Module,
    distribution: str,
    label2id: dict[str, int],
) -> dict[str, Any]:
    return {
        "split": split,
        "distribution": distribution,
        "backbone": "UMT",
        "label2id": label2id,
        "crf": {
            "start_transitions": crf.start_transitions.detach().cpu(),
            "end_transitions": crf.end_transitions.detach().cpu(),
            "transitions": crf.transitions.detach().cpu(),
        },
        "entries": entries,
    }


def file_info(path: Path) -> dict[str, Any]:
    return {"path": str(path), "bytes": path.stat().st_size}


def process_split(
    split: str,
    args: argparse.Namespace,
    processor: MNERProcessor,
    tokenizer: BertTokenizer,
    model: torch.nn.Module,
    encoder: torch.nn.Module,
    label2id: dict[str, int],
    id2label: dict[int, str],
    auxlabel_list: list[str],
    num_labels: int,
    auxnum_labels: int,
    device: torch.device,
) -> dict[str, Any]:
    split_start = time.perf_counter()
    examples = getattr(processor, SPLIT_READERS[split])(args.data_dir)
    if args.limit:
        examples = examples[: args.limit]
    features = convert_mm_examples_to_features(
        examples,
        processor.get_labels(),
        auxlabel_list,
        args.max_seq_length,
        tokenizer,
        args.crop_size,
        args.image_dir,
    )
    rel_clip = read_rel_clip(args.repo_root, split)
    trans_matrix = make_trans_matrix(auxnum_labels, num_labels, device)
    mm_entries: list[dict[str, Any]] = []
    text_entries: list[dict[str, Any]] = []
    rows: list[dict[str, Any]] = []
    stats: dict[str, Any] = {
        "split": split,
        "count": len(examples),
        "forward_seconds": 0.0,
        "decode_seconds": 0.0,
        "v_delta": [],
        "rel_gate_umt": [],
        "kl": [],
        "shared_text_mass": [],
        "shared_mm_mass": [],
        "shared_count": [],
        "top1_changed": 0,
        "entity_top1_changed": 0,
        "seq_hits_mm": 0,
        "seq_hits_text": 0,
        "entity_total_all": 0,
        "entity_hits_mm_all": 0,
        "entity_hits_text_all": 0,
        "entity_totals": Counter(),
        "entity_hits_mm": Counter(),
        "entity_hits_text": Counter(),
        "strict_iob2_violations": 0,
        "lengths": [],
        "entity_counts": Counter(),
        "class_counts": Counter(),
        "validation_bad": 0,
        "rel_clip_bad": 0,
        "missing_images": 0,
        "bad_images": 0,
        "emission_diff_examples": [],
        "changed_examples": [],
        "sample_records": [],
    }

    forward_start = time.perf_counter()
    with torch.no_grad():
        for idx, (example, feature) in enumerate(zip(examples, features)):
            input_ids = torch.tensor([feature.input_ids], dtype=torch.long, device=device)
            input_mask = torch.tensor([feature.input_mask], dtype=torch.long, device=device)
            added_mask = torch.tensor([feature.added_input_mask], dtype=torch.long, device=device)
            segment_ids = torch.tensor([feature.segment_ids], dtype=torch.long, device=device)
            image = feature.img_feat.unsqueeze(0).to(device)
            _img_f, _img_mean, img_att = encoder(image)
            emissions_mm, gate = forward_emissions_and_gate(
                model,
                input_ids,
                segment_ids,
                input_mask,
                added_mask,
                img_att,
                trans_matrix,
                zero_visual_gate=False,
            )
            emissions_text, _ = forward_emissions_and_gate(
                model,
                input_ids,
                segment_ids,
                input_mask,
                added_mask,
                img_att,
                trans_matrix,
                zero_visual_gate=True,
            )
            valid_len = int(input_mask[0].sum().item())
            label_ids = torch.tensor(feature.label_id[:valid_len], dtype=torch.long)
            tokens = example.text_a.split(" ")
            gold = list(example.label)
            row_id = f"{args.dataset_name}_{split}_{idx}"
            content_positions = [
                pos
                for pos, lab_id in enumerate(label_ids.tolist())
                if id2label[lab_id] not in SPECIAL_LABELS
            ]
            if content_positions:
                pos_tensor = torch.tensor(content_positions, dtype=torch.long, device=device)
                diff = emissions_mm[0, pos_tensor] - emissions_text[0, pos_tensor]
                v_delta = float(torch.linalg.vector_norm(diff, dim=-1).mean().item())
                rel_gate_umt = float(gate[0, pos_tensor, :].mean().item())
            else:
                v_delta = 0.0
                rel_gate_umt = float(gate[0, :valid_len, :].mean().item())
            if len(stats["emission_diff_examples"]) < 2:
                stats["emission_diff_examples"].append({"id": row_id, "v_delta": v_delta})
            stats["v_delta"].append(v_delta)
            stats["rel_gate_umt"].append(rel_gate_umt)
            base = {
                "id": row_id,
                "tokens": tokens,
                "gold": gold,
                "img_id": example.img_id,
                "sent_len": len(tokens),
                "valid_len": valid_len,
                "label_ids": label_ids.tolist(),
                "v_delta": v_delta,
                "rel_gate_umt": rel_gate_umt,
            }
            mm_entries.append({**base, "emissions": emissions_mm[0, :valid_len].detach().cpu()})
            text_entries.append({**base, "emissions": emissions_text[0, :valid_len].detach().cpu()})
    stats["forward_seconds"] = time.perf_counter() - forward_start

    decode_start = time.perf_counter()
    for mm_entry, text_entry in zip(mm_entries, text_entries):
        label_ids = torch.tensor(mm_entry["label_ids"], dtype=torch.long)
        topk_mm = topk_word_distribution(mm_entry["emissions"], label_ids, id2label, label2id, num_labels, model.crf, args.k)
        topk_text = topk_word_distribution(text_entry["emissions"], label_ids, id2label, label2id, num_labels, model.crf, args.k)
        gold = mm_entry["gold"]
        gold_rank_mm = gold_rank(gold, topk_mm)
        gold_rank_text = gold_rank(gold, topk_text)
        gold_entities = extract_entities(gold)
        top1_mm_entities = set(extract_entities(topk_mm[0]["seq"]))
        top1_text_entities = set(extract_entities(topk_text[0]["seq"]))
        kl, text_mass, mm_mass, shared_count = kl_shared(topk_text, topk_mm)
        clip_value = rel_clip.get(mm_entry["id"])
        if clip_value is not None and not (-1.0 <= float(clip_value) <= 1.0):
            stats["rel_clip_bad"] += 1
        row = {
            "id": mm_entry["id"],
            "tokens": mm_entry["tokens"],
            "gold": gold,
            "img_id": mm_entry["img_id"],
            "sent_len": mm_entry["sent_len"],
            "topk_mm": topk_mm,
            "gold_rank_mm": gold_rank_mm,
            "topk_text": topk_text,
            "gold_rank_text": gold_rank_text,
            "n_ent_gold": len(gold_entities),
            "n_ent_pred": len(extract_entities(topk_mm[0]["seq"])),
            "gold_entities": [list(item) for item in gold_entities],
            "rel_clip": clip_value,
            "v_delta": mm_entry["v_delta"],
            "rel_gate_umt": mm_entry["rel_gate_umt"],
        }
        rows.append(row)

        stats["seq_hits_mm"] += int(gold_rank_mm != -1)
        stats["seq_hits_text"] += int(gold_rank_text != -1)
        ent_hits_mm, ent_hits_by_type_mm = entity_reach(gold_entities, topk_mm)
        ent_hits_text, ent_hits_by_type_text = entity_reach(gold_entities, topk_text)
        stats["entity_total_all"] += len(gold_entities)
        stats["entity_hits_mm_all"] += ent_hits_mm
        stats["entity_hits_text_all"] += ent_hits_text
        for ent in gold_entities:
            stats["entity_totals"][ent[2]] += 1
            stats["class_counts"][ent[2]] += 1
        stats["entity_hits_mm"].update(ent_hits_by_type_mm)
        stats["entity_hits_text"].update(ent_hits_by_type_text)
        stats["top1_changed"] += int(topk_mm[0]["seq"] != topk_text[0]["seq"])
        stats["entity_top1_changed"] += int(top1_mm_entities != top1_text_entities)
        stats["kl"].append(kl)
        stats["shared_text_mass"].append(text_mass)
        stats["shared_mm_mass"].append(mm_mass)
        stats["shared_count"].append(shared_count)
        stats["strict_iob2_violations"] += int(not strict_iob2_legal(gold))
        stats["lengths"].append(mm_entry["sent_len"])
        stats["entity_counts"][len(gold_entities)] += 1
        if not (len(gold) == len(mm_entry["tokens"]) and validate_topk(topk_mm, gold, gold_rank_mm) and validate_topk(topk_text, gold, gold_rank_text)):
            stats["validation_bad"] += 1
        if topk_mm[0]["seq"] != topk_text[0]["seq"] and len(stats["changed_examples"]) < 2:
            stats["changed_examples"].append(
                {
                    "id": row["id"],
                    "tokens": row["tokens"],
                    "img_id": row["img_id"],
                    "rel_clip": row["rel_clip"],
                    "v_delta": row["v_delta"],
                    "rel_gate_umt": row["rel_gate_umt"],
                    "top1_mm": topk_mm[0]["seq"],
                    "top1_text": topk_text[0]["seq"],
                }
            )
        if len(stats["sample_records"]) < 2:
            stats["sample_records"].append(
                {
                    "id": row["id"],
                    "tokens": row["tokens"],
                    "gold": row["gold"],
                    "img_id": row["img_id"],
                    "gold_rank_mm": gold_rank_mm,
                    "gold_rank_text": gold_rank_text,
                    "top3_mm": topk_mm[:3],
                    "top3_text": topk_text[:3],
                }
            )
    stats["decode_seconds"] = time.perf_counter() - decode_start

    cache_dir = args.repo_root / "cache"
    suffix = args.suffix
    jsonl_path = cache_dir / f"{args.output_prefix}_{split}{suffix}.jsonl"
    mm_path = cache_dir / f"emissions_{args.output_prefix}_mm_{split}{suffix}.pt"
    text_path = cache_dir / f"emissions_{args.output_prefix}_text_{split}{suffix}.pt"
    with jsonl_path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    torch.save(emission_payload(split, mm_entries, model.crf, "mm", label2id), mm_path)
    torch.save(emission_payload(split, text_entries, model.crf, "text", label2id), text_path)
    stats["files"] = {
        "jsonl": file_info(jsonl_path),
        "emissions_mm": file_info(mm_path),
        "emissions_text": file_info(text_path),
    }
    stats["total_seconds"] = time.perf_counter() - split_start
    stats["schema"] = {key: type(value).__name__ for key, value in rows[0].items()} if rows else {}
    return finalize_stats(stats)


def finalize_stats(stats: dict[str, Any]) -> dict[str, Any]:
    count = stats["count"]
    entity_total = stats["entity_total_all"]
    out: dict[str, Any] = {
        "split": stats["split"],
        "count": count,
        "seconds": {
            "forward": stats["forward_seconds"],
            "decode": stats["decode_seconds"],
            "total": stats["total_seconds"],
        },
        "files": stats["files"],
        "v_delta": summary(stats["v_delta"]),
        "rel_gate_umt": summary(stats["rel_gate_umt"]),
        "kl_shared_renormalized": summary([v for v in stats["kl"] if math.isfinite(v)]),
        "shared_mass": {
            "text": summary(stats["shared_text_mass"]),
            "mm": summary(stats["shared_mm_mass"]),
            "count": summary([float(v) for v in stats["shared_count"]]),
        },
        "top1_changed_ratio": stats["top1_changed"] / count if count else 0.0,
        "entity_top1_changed_ratio": stats["entity_top1_changed"] / count if count else 0.0,
        "sequence_reachability": {
            "mm": stats["seq_hits_mm"] / count if count else 0.0,
            "text": stats["seq_hits_text"] / count if count else 0.0,
        },
        "entity_reachability": {
            "ALL": {
                "mm": stats["entity_hits_mm_all"] / entity_total if entity_total else 0.0,
                "text": stats["entity_hits_text_all"] / entity_total if entity_total else 0.0,
            }
        },
        "strict_iob2_violations": {
            "count": stats["strict_iob2_violations"],
            "ratio": stats["strict_iob2_violations"] / count if count else 0.0,
        },
        "image_counts": {"missing": stats["missing_images"], "bad": stats["bad_images"]},
        "rel_clip_bad": stats["rel_clip_bad"],
        "length_distribution": {
            "summary": summary([float(v) for v in stats["lengths"]]),
            "bins": {
                "1-10": sum(1 for v in stats["lengths"] if v <= 10),
                "11-20": sum(1 for v in stats["lengths"] if 10 < v <= 20),
                "21-30": sum(1 for v in stats["lengths"] if 20 < v <= 30),
                "31+": sum(1 for v in stats["lengths"] if v > 30),
            },
        },
        "entity_count_distribution": dict(sorted(stats["entity_counts"].items())),
        "class_entity_counts": {key: stats["class_counts"][key] for key in ENTITY_TYPES},
        "validation_bad": stats["validation_bad"],
        "emission_diff_examples": stats["emission_diff_examples"],
        "changed_examples": stats["changed_examples"],
        "sample_records": stats["sample_records"],
        "schema": stats["schema"],
    }
    for ent_type in ENTITY_TYPES:
        total = stats["entity_totals"][ent_type]
        out["entity_reachability"][ent_type] = {
            "mm": stats["entity_hits_mm"][ent_type] / total if total else 0.0,
            "text": stats["entity_hits_text"][ent_type] / total if total else 0.0,
        }
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo-root", type=Path, default=REPO_ROOT)
    parser.add_argument("--dataset-name", default="twitter2015")
    parser.add_argument("--output-prefix", default="umt_t15")
    parser.add_argument("--data-dir", default=str(UMT_ROOT / "data/twitter2015"))
    parser.add_argument("--image-dir", default=str(REPO_ROOT / "pytorch-pretrained-BERT/twitter15_images"))
    parser.add_argument("--bert-dir", default=str(REPO_ROOT / "data/.hf/bert-base-cased"))
    parser.add_argument("--model-ckpt", default=str(REPO_ROOT / "data/ckpt/umt_t15/model/pytorch_model.bin"))
    parser.add_argument("--encoder-ckpt", default=str(REPO_ROOT / "data/ckpt/umt_t15/model/pytorch_encoder.bin"))
    parser.add_argument("--resnet-ckpt", default=str(REPO_ROOT / "UMT/resnet/resnet152.pth"))
    parser.add_argument("--splits", default="train,dev,test")
    parser.add_argument("--max-seq-length", type=int, default=128)
    parser.add_argument("--crop-size", type=int, default=224)
    parser.add_argument("--k", type=int, default=500)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--suffix", default="")
    args = parser.parse_args()

    args.repo_root = args.repo_root.resolve()
    (args.repo_root / "cache").mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)
    processor = MNERProcessor()
    label2id = assert_umt_label_space(processor)
    id2label = {idx: label for label, idx in label2id.items()}
    auxlabel_list = processor.get_auxlabels()
    num_labels = len(processor.get_labels()) + 1
    auxnum_labels = len(auxlabel_list) + 1
    tokenizer = BertTokenizer.from_pretrained(args.bert_dir, do_lower_case=False)
    model, encoder = load_model(args, num_labels, auxnum_labels, device)

    results = []
    for split in [item.strip() for item in args.splits.split(",") if item.strip()]:
        results.append(
            process_split(
                split,
                args,
                processor,
                tokenizer,
                model,
                encoder,
                label2id,
                id2label,
                auxlabel_list,
                num_labels,
                auxnum_labels,
                device,
            )
        )
    schema_check = {}
    for split in [item["split"] for item in results]:
        schema_check[split] = {
            "hvpnet": load_hvpnet_schema(args.repo_root, split),
            "umt": next(item for item in results if item["split"] == split)["schema"],
        }
    output = {
        "k": args.k,
        "splits": results,
        "schema_check": schema_check,
        "hvpnet_baseline": {
            "dev_top1_changed_ratio": 0.006,
            "dev_entity_changed_ratio": 0.006,
            "dev_v_delta_mean": 0.5331,
            "dev_kl_mean": 0.0042,
            "test_sequence_reachability_mm": 0.9100,
        },
    }
    print(json.dumps(output, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
