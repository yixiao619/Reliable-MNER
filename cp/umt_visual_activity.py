from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
import time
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
    sequence_probability,
)
from my_bert.tokenization import BertTokenizer  # noqa: E402
from run_mtmner_crf import MNERProcessor, convert_mm_examples_to_features  # noqa: E402


def quantiles(values: list[float]) -> dict[str, float]:
    if not values:
        return {}
    sorted_values = sorted(values)

    def pick(q: float) -> float:
        idx = min(len(sorted_values) - 1, max(0, round(q * (len(sorted_values) - 1))))
        return float(sorted_values[idx])

    return {
        "mean": float(statistics.fmean(values)),
        "std": float(statistics.pstdev(values)) if len(values) > 1 else 0.0,
        "min": float(sorted_values[0]),
        "p25": pick(0.25),
        "median": pick(0.50),
        "p75": pick(0.75),
        "p95": pick(0.95),
        "max": float(sorted_values[-1]),
    }


def ranks(values: list[float]) -> list[float]:
    indexed = sorted(enumerate(values), key=lambda x: x[1])
    out = [0.0] * len(values)
    i = 0
    while i < len(indexed):
        j = i + 1
        while j < len(indexed) and indexed[j][1] == indexed[i][1]:
            j += 1
        rank = (i + j - 1) / 2.0
        for k in range(i, j):
            out[indexed[k][0]] = rank
        i = j
    return out


def spearman(xs: list[float], ys: list[float]) -> float:
    if len(xs) != len(ys) or len(xs) < 2:
        return float("nan")
    rx = ranks(xs)
    ry = ranks(ys)
    mx = statistics.fmean(rx)
    my = statistics.fmean(ry)
    num = sum((x - mx) * (y - my) for x, y in zip(rx, ry))
    den_x = math.sqrt(sum((x - mx) ** 2 for x in rx))
    den_y = math.sqrt(sum((y - my) ** 2 for y in ry))
    return float(num / (den_x * den_y)) if den_x and den_y else float("nan")


def make_trans_matrix(auxnum_labels: int, num_labels: int, device: torch.device) -> torch.Tensor:
    trans_matrix = torch.zeros((auxnum_labels, num_labels), dtype=torch.float, device=device)
    trans_matrix[0, 0] = 1
    trans_matrix[1, 1] = 1
    trans_matrix[2, 2] = trans_matrix[2, 4] = trans_matrix[2, 6] = trans_matrix[2, 8] = 0.25
    trans_matrix[3, 3] = trans_matrix[3, 5] = trans_matrix[3, 7] = trans_matrix[3, 9] = 0.25
    trans_matrix[4, 10] = 1
    trans_matrix[5, 11] = 1
    trans_matrix[6, 12] = 1
    return trans_matrix


def forward_emissions_and_gate(
    model: torch.nn.Module,
    input_ids: torch.Tensor,
    segment_ids: torch.Tensor,
    input_mask: torch.Tensor,
    added_attention_mask: torch.Tensor,
    visual_embeds_att: torch.Tensor,
    trans_matrix: torch.Tensor,
    zero_visual_gate: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    sequence_output, _ = model.bert(
        input_ids,
        token_type_ids=segment_ids,
        attention_mask=input_mask,
        output_all_encoded_layers=False,
    )
    sequence_output = model.dropout(sequence_output)

    extended_txt_mask = input_mask.unsqueeze(1).unsqueeze(2)
    extended_txt_mask = extended_txt_mask.to(dtype=next(model.parameters()).dtype)
    extended_txt_mask = (1.0 - extended_txt_mask) * -10000.0

    aux_addon_sequence_encoder = model.self_attention(sequence_output, extended_txt_mask)
    aux_addon_sequence_output = aux_addon_sequence_encoder[-1]
    aux_bert_feats = model.aux_classifier(aux_addon_sequence_output)
    trans_bert_feats = torch.matmul(aux_bert_feats, trans_matrix.float())

    main_addon_sequence_encoder = model.self_attention_v2(sequence_output, extended_txt_mask)
    main_addon_sequence_output = main_addon_sequence_encoder[-1]

    vis_embed_map = visual_embeds_att.view(-1, 2048, 49).permute(0, 2, 1)
    converted_vis_embed_map = model.vismap2text(vis_embed_map)

    img_mask = added_attention_mask[:, :49]
    extended_img_mask = img_mask.unsqueeze(1).unsqueeze(2)
    extended_img_mask = extended_img_mask.to(dtype=next(model.parameters()).dtype)
    extended_img_mask = (1.0 - extended_img_mask) * -10000.0

    cross_encoder = model.txt2img_attention(main_addon_sequence_output, converted_vis_embed_map, extended_img_mask)
    cross_output_layer = cross_encoder[-1]

    converted_vis_embed_map_v2 = model.vismap2text_v2(vis_embed_map)
    cross_txt_encoder = model.img2txt_attention(converted_vis_embed_map_v2, main_addon_sequence_output, extended_txt_mask)
    cross_txt_output_layer = cross_txt_encoder[-1]
    cross_final_txt_encoder = model.txt2txt_attention(main_addon_sequence_output, cross_txt_output_layer, extended_img_mask)
    cross_final_txt_layer = cross_final_txt_encoder[-1]

    merge_representation = torch.cat((cross_final_txt_layer, cross_output_layer), dim=-1)
    gate_value = torch.sigmoid(model.gate(merge_representation))
    gated_visual = torch.mul(gate_value, cross_output_layer)
    if zero_visual_gate:
        gated_visual = torch.zeros_like(gated_visual)

    final_output = torch.cat((cross_final_txt_layer, gated_visual), dim=-1)
    bert_feats = model.classifier(final_output)
    final_bert_feats = torch.add(torch.mul(bert_feats, 0.5), torch.mul(trans_bert_feats, 0.5))
    return final_bert_feats, gate_value


def topk_words(
    emissions: torch.Tensor,
    label_ids: torch.Tensor,
    id2label: dict[int, str],
    label2id: dict[str, int],
    num_labels: int,
    crf: torch.nn.Module,
    k: int,
) -> tuple[list[tuple[tuple[str, ...], float]], bool, int]:
    allowed = build_allowed_mask(label_ids.cpu(), label2id, num_labels)
    masked = masked_emissions(emissions.cpu(), allowed)
    decoded = topk_viterbi(
        masked,
        crf.start_transitions.detach().cpu(),
        crf.end_transitions.detach().cpu(),
        crf.transitions.detach().cpu(),
        k,
    )
    decoded = [(seq, score) for seq, score in decoded if math.isfinite(score)]
    probs = sequence_probability([score for _seq, score in decoded])
    folded = [tuple(fold_subwords_to_words(seq, label_ids.tolist(), id2label)) for seq, _score in decoded]
    paired = list(zip(folded, probs))
    p_monotone = all(probs[i] >= probs[i + 1] for i in range(len(probs) - 1))
    leak_count = sum(
        1
        for seq, _prob in paired
        for tag in seq
        if tag in {"PAD", "X", "[CLS]", "[SEP]"}
    )
    return paired, p_monotone and 0.99 <= sum(probs) <= 1.01, leak_count


def kl_text_to_mm(text: list[tuple[tuple[str, ...], float]], mm: list[tuple[tuple[str, ...], float]]) -> tuple[float, float]:
    eps = 1e-12
    mm_map = {seq: prob for seq, prob in mm}
    shared_mass = sum(prob for seq, prob in text if seq in mm_map)
    kl = 0.0
    for seq, q in text:
        p = max(mm_map.get(seq, eps), eps)
        kl += q * math.log(max(q, eps) / p)
    return float(kl), float(shared_mass)


def read_rel_clip(path: Path) -> dict[str, float]:
    rel: dict[str, float] = {}
    with path.open() as f:
        for line in f:
            row = json.loads(line)
            if row.get("rel_clip") is not None:
                rel[row["id"]] = float(row["rel_clip"])
    return rel


def sample_summary(
    example: Any,
    img_id: str,
    rel_clip: float | None,
    rel_gate: float,
    mm_top1: tuple[str, ...],
    text_top1: tuple[str, ...],
) -> dict[str, Any]:
    return {
        "id": example.guid,
        "tokens": example.text_a.split(" "),
        "img_id": img_id,
        "rel_clip": rel_clip,
        "rel_gate_umt": rel_gate,
        "mm_top1": list(mm_top1),
        "text_top1": list(text_top1),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default=str(UMT_ROOT / "data/twitter2015"))
    parser.add_argument("--image-dir", default=str(REPO_ROOT / "pytorch-pretrained-BERT/twitter15_images"))
    parser.add_argument("--bert-dir", default=str(REPO_ROOT / "data/.hf/bert-base-cased"))
    parser.add_argument("--model-ckpt", default=str(REPO_ROOT / "data/ckpt/umt_t15/model/pytorch_model.bin"))
    parser.add_argument("--encoder-ckpt", default=str(REPO_ROOT / "data/ckpt/umt_t15/model/pytorch_encoder.bin"))
    parser.add_argument("--resnet-ckpt", default=str(REPO_ROOT / "UMT/resnet/resnet152.pth"))
    parser.add_argument("--rel-path", default=str(REPO_ROOT / "cache/rel_hvpnet_t15_dev.jsonl"))
    parser.add_argument("--max-seq-length", type=int, default=128)
    parser.add_argument("--crop-size", type=int, default=224)
    parser.add_argument("--k", type=int, default=100)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()

    device = torch.device(args.device)
    processor = MNERProcessor()
    label2id = assert_umt_label_space(processor)
    id2label = {idx: label for label, idx in label2id.items()}
    auxlabel_list = processor.get_auxlabels()
    num_labels = len(processor.get_labels()) + 1
    auxnum_labels = len(auxlabel_list) + 1
    tokenizer = BertTokenizer.from_pretrained(args.bert_dir, do_lower_case=False)

    examples = processor.get_dev_examples(args.data_dir)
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
    model, encoder = load_model(args, num_labels, auxnum_labels, device)
    trans_matrix = make_trans_matrix(auxnum_labels, num_labels, device)
    rel_clip_by_id = read_rel_clip(Path(args.rel_path))

    top1_changed = 0
    entity_changed = 0
    p_ok = 0
    leak_total = 0
    deltas: list[float] = []
    kls: list[float] = []
    shared_masses: list[float] = []
    gates: list[float] = []
    rel_pairs_x: list[float] = []
    rel_pairs_y: list[float] = []
    changed_examples: list[dict[str, Any]] = []
    nonzero_delta_examples: list[dict[str, Any]] = []
    start = time.perf_counter()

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
            content_positions = [
                pos
                for pos, lab_id in enumerate(label_ids.tolist())
                if id2label[lab_id] not in {"PAD", "X", "[CLS]", "[SEP]"}
            ]
            if content_positions:
                pos_tensor = torch.tensor(content_positions, dtype=torch.long, device=device)
                diff = emissions_mm[0, pos_tensor] - emissions_text[0, pos_tensor]
                delta = float(torch.linalg.vector_norm(diff, dim=-1).mean().item())
                gate_scalar = float(gate[0, pos_tensor, :].mean().item())
            else:
                delta = 0.0
                gate_scalar = float(gate[0, :valid_len, :].mean().item())
            deltas.append(delta)
            gates.append(gate_scalar)

            mm_topk, mm_ok, mm_leaks = topk_words(
                emissions_mm[0, :valid_len],
                label_ids,
                id2label,
                label2id,
                num_labels,
                model.crf,
                args.k,
            )
            text_topk, text_ok, text_leaks = topk_words(
                emissions_text[0, :valid_len],
                label_ids,
                id2label,
                label2id,
                num_labels,
                model.crf,
                args.k,
            )
            p_ok += int(mm_ok and text_ok)
            leak_total += mm_leaks + text_leaks

            mm_top1 = mm_topk[0][0]
            text_top1 = text_topk[0][0]
            if mm_top1 != text_top1:
                top1_changed += 1
            mm_entities = set(extract_entities(list(mm_top1)))
            text_entities = set(extract_entities(list(text_top1)))
            if mm_entities != text_entities:
                entity_changed += 1

            kl, shared_mass = kl_text_to_mm(text_topk, mm_topk)
            kls.append(kl)
            shared_masses.append(shared_mass)

            rel_id = f"twitter2015_dev_{idx}"
            rel_clip = rel_clip_by_id.get(rel_id)
            if rel_clip is not None:
                rel_pairs_x.append(rel_clip)
                rel_pairs_y.append(gate_scalar)

            summary = sample_summary(
                example,
                example.img_id,
                rel_clip,
                gate_scalar,
                mm_top1,
                text_top1,
            )
            if delta > 1e-8 and len(nonzero_delta_examples) < 2:
                nonzero_delta_examples.append({**summary, "delta_emission": delta})
            if mm_top1 != text_top1 and len(changed_examples) < 3:
                changed_examples.append({**summary, "kl_text_mm": kl, "delta_emission": delta})

    n = len(examples)
    result = {
        "n": n,
        "k": args.k,
        "elapsed_seconds": time.perf_counter() - start,
        "label2id": label2id,
        "top1_change_rate": top1_changed / n,
        "top1_changed": top1_changed,
        "entity_change_rate": entity_changed / n,
        "entity_changed": entity_changed,
        "delta_emission": quantiles(deltas),
        "kl_text_to_mm": quantiles(kls),
        "kl_handling": "KL(text||mm) over text top-K support; missing mm probability floored at 1e-12.",
        "text_mass_shared_with_mm": quantiles(shared_masses),
        "rel_gate_umt": quantiles(gates),
        "spearman_rel_clip_rel_gate_umt": spearman(rel_pairs_x, rel_pairs_y),
        "rel_clip_pairs": len(rel_pairs_x),
        "p_norm_ok_count": p_ok,
        "special_leak_count": leak_total,
        "nonzero_delta_examples": nonzero_delta_examples,
        "changed_examples": changed_examples,
        "hvpnet_baseline": {
            "top1_change_rate": 0.006,
            "entity_change_rate": 0.006,
            "delta_emission_mean": 0.5331,
            "kl_mean": 0.0042,
            "spearman_rel_clip_rel_gate": 0.10,
        },
    }
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
