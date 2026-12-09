from __future__ import annotations

import argparse
import json
import math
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
from my_bert.mner_modeling import BertConfig, MTCCMBertForMMTokenClassificationCRF  # noqa: E402
from my_bert.tokenization import BertTokenizer  # noqa: E402
from resnet import resnet  # noqa: E402
from resnet.resnet_utils import myResnet  # noqa: E402
from run_mtmner_crf import MNERProcessor, convert_mm_examples_to_features  # noqa: E402


EXPECTED_LABEL2ID = {
    "PAD": 0,
    "O": 1,
    "B-MISC": 2,
    "I-MISC": 3,
    "B-PER": 4,
    "I-PER": 5,
    "B-ORG": 6,
    "I-ORG": 7,
    "B-LOC": 8,
    "I-LOC": 9,
    "X": 10,
    "[CLS]": 11,
    "[SEP]": 12,
}
CONTENT_LABELS = {"O", "B-MISC", "I-MISC", "B-PER", "I-PER", "B-ORG", "I-ORG", "B-LOC", "I-LOC"}


def assert_umt_label_space(processor: MNERProcessor) -> dict[str, int]:
    label2id = {label: idx for idx, label in enumerate(processor.get_labels(), 1)}
    label2id["PAD"] = 0
    if label2id != EXPECTED_LABEL2ID:
        raise RuntimeError(f"UMT label2id mismatch: {label2id}")
    return label2id


def build_allowed_mask(label_ids: torch.Tensor, label2id: dict[str, int], num_tags: int) -> torch.Tensor:
    """Build a per-position allowed tag mask for UMT's subword label scheme."""
    allowed = torch.zeros((label_ids.numel(), num_tags), dtype=torch.bool)
    content_ids = torch.tensor([label2id[label] for label in CONTENT_LABELS], dtype=torch.long)
    for pos, gold_label_id in enumerate(label_ids.tolist()):
        if gold_label_id == label2id["PAD"]:
            allowed[pos, label2id["PAD"]] = True
        elif gold_label_id == label2id["[CLS]"]:
            allowed[pos, label2id["[CLS]"]] = True
        elif gold_label_id == label2id["[SEP]"]:
            allowed[pos, label2id["[SEP]"]] = True
        elif gold_label_id == label2id["X"]:
            allowed[pos, label2id["X"]] = True
        else:
            allowed[pos, content_ids] = True
    return allowed


def masked_emissions(emissions: torch.Tensor, allowed_mask: torch.Tensor) -> torch.Tensor:
    out = emissions.clone()
    out[~allowed_mask] = -torch.inf
    return out


def fold_subwords_to_words(seq: list[int], label_ids: list[int], id2label: dict[int, str]) -> list[str]:
    folded = []
    for tag_id, gold_label_id in zip(seq, label_ids):
        gold_label = id2label[gold_label_id]
        if gold_label in {"PAD", "[CLS]", "[SEP]", "X"}:
            continue
        folded.append(id2label[tag_id])
    return folded


def sequence_probability(scores: list[float]) -> list[float]:
    max_score = max(scores)
    denom = max_score + math.log(sum(math.exp(score - max_score) for score in scores))
    return [math.exp(score - denom) for score in scores]


def load_model(args: argparse.Namespace, num_labels: int, auxnum_labels: int, device: torch.device):
    config = BertConfig.from_json_file(str(Path(args.bert_dir) / "config.json"))
    model = MTCCMBertForMMTokenClassificationCRF(
        config,
        layer_num1=1,
        layer_num2=1,
        layer_num3=1,
        num_labels=num_labels,
        auxnum_labels=auxnum_labels,
    )
    model.load_state_dict(torch.load(args.model_ckpt, map_location=device))
    model.to(device).eval()

    net = getattr(resnet, "resnet152")()
    resnet_state = torch.load(args.resnet_ckpt, map_location="cpu", weights_only=False)
    net.load_state_dict(resnet_state)
    encoder = myResnet(net, if_fine_tune=False, device=device)
    encoder_state = torch.load(args.encoder_ckpt, map_location=device)
    encoder.load_state_dict(encoder_state)
    encoder.to(device).eval()
    return model, encoder


def umt_forward_emissions(
    model: MTCCMBertForMMTokenClassificationCRF,
    input_ids: torch.Tensor,
    segment_ids: torch.Tensor,
    input_mask: torch.Tensor,
    added_attention_mask: torch.Tensor,
    visual_embeds_att: torch.Tensor,
    trans_matrix: torch.Tensor,
) -> tuple[torch.Tensor, list[list[int]]]:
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
    gated_converted_att_vis_embed = torch.mul(gate_value, cross_output_layer)

    final_output = torch.cat((cross_final_txt_layer, gated_converted_att_vis_embed), dim=-1)
    bert_feats = model.classifier(final_output)
    final_bert_feats = torch.add(torch.mul(bert_feats, 0.5), torch.mul(trans_bert_feats, 0.5))
    native_decode = model.crf.decode(final_bert_feats, mask=input_mask.byte())
    return final_bert_feats, native_decode


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default=str(UMT_ROOT / "data/twitter2015"))
    parser.add_argument("--image-dir", default=str(REPO_ROOT / "pytorch-pretrained-BERT/twitter15_images"))
    parser.add_argument("--bert-dir", default=str(REPO_ROOT / "data/.hf/bert-base-cased"))
    parser.add_argument("--model-ckpt", default=str(REPO_ROOT / "data/ckpt/umt_t15/pytorch_model.bin"))
    parser.add_argument("--encoder-ckpt", default=str(REPO_ROOT / "data/ckpt/umt_t15/pytorch_encoder.bin"))
    parser.add_argument("--resnet-ckpt", default=str(REPO_ROOT / "UMT/resnet/resnet152.pth"))
    parser.add_argument("--max-seq-length", type=int, default=128)
    parser.add_argument("--crop-size", type=int, default=224)
    parser.add_argument("--k", type=int, default=100)
    parser.add_argument("--num-samples", type=int, default=5)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()

    device = torch.device(args.device)
    processor = MNERProcessor()
    label2id = assert_umt_label_space(processor)
    id2label = {idx: label for label, idx in label2id.items()}
    auxlabel_list = processor.get_auxlabels()
    num_labels = len(processor.get_labels()) + 1
    auxnum_labels = len(auxlabel_list) + 1
    tokenizer = BertTokenizer.from_pretrained(args.bert_dir, do_lower_case=False)

    examples = processor.get_dev_examples(args.data_dir)[: args.num_samples]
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

    trans_matrix = torch.zeros((auxnum_labels, num_labels), dtype=torch.float, device=device)
    trans_matrix[0, 0] = 1
    trans_matrix[1, 1] = 1
    trans_matrix[2, 2] = trans_matrix[2, 4] = trans_matrix[2, 6] = trans_matrix[2, 8] = 0.25
    trans_matrix[3, 3] = trans_matrix[3, 5] = trans_matrix[3, 7] = trans_matrix[3, 9] = 0.25
    trans_matrix[4, 10] = 1
    trans_matrix[5, 11] = 1
    trans_matrix[6, 12] = 1

    reports: list[dict[str, Any]] = []
    with torch.no_grad():
        for example, feature in zip(examples, features):
            input_ids = torch.tensor([feature.input_ids], dtype=torch.long, device=device)
            input_mask = torch.tensor([feature.input_mask], dtype=torch.long, device=device)
            added_mask = torch.tensor([feature.added_input_mask], dtype=torch.long, device=device)
            segment_ids = torch.tensor([feature.segment_ids], dtype=torch.long, device=device)
            image = feature.img_feat.unsqueeze(0).to(device)
            _img_f, _img_mean, img_att = encoder(image)
            emissions, native_decode = umt_forward_emissions(
                model,
                input_ids,
                segment_ids,
                input_mask,
                added_mask,
                img_att,
                trans_matrix,
            )
            valid_len = int(input_mask[0].sum().item())
            label_ids = torch.tensor(feature.label_id[:valid_len], dtype=torch.long)
            allowed = build_allowed_mask(label_ids, label2id, num_labels)
            masked = masked_emissions(emissions[0, :valid_len].cpu(), allowed)
            start = time.perf_counter()
            decoded = topk_viterbi(
                masked,
                model.crf.start_transitions.detach().cpu(),
                model.crf.end_transitions.detach().cpu(),
                model.crf.transitions.detach().cpu(),
                args.k,
            )
            elapsed = time.perf_counter() - start
            probs = sequence_probability([score for _seq, score in decoded])
            folded = [fold_subwords_to_words(seq, label_ids.tolist(), id2label) for seq, _score in decoded]
            gold = example.label
            gold_rank = next((idx + 1 for idx, seq in enumerate(folded) if seq == gold), -1)
            top1 = folded[0]
            native_folded = fold_subwords_to_words(native_decode[0][:valid_len], label_ids.tolist(), id2label)
            leak_count = sum(
                1
                for seq in folded
                for tag in seq
                if tag in {"PAD", "X", "[CLS]", "[SEP]"}
            )
            reports.append(
                {
                    "id": example.guid,
                    "tokens": example.text_a.split(" "),
                    "gold": gold,
                    "top1": top1,
                    "gold_rank": gold_rank,
                    "p_sum": sum(probs),
                    "p_monotone": all(probs[i] >= probs[i + 1] for i in range(len(probs) - 1)),
                    "native_top1_equal": top1 == native_folded,
                    "special_leak_count": leak_count,
                    "decode_seconds": elapsed,
                    "top3": [{"seq": folded[idx], "p": probs[idx]} for idx in range(min(3, len(folded)))],
                }
            )

    print(json.dumps({"label2id": label2id, "reports": reports}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
