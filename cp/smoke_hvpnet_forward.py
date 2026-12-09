from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import torch
from torch.utils.data import DataLoader
from torchvision import transforms


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo-root", default="/home/jyx/yixiao/UQ")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--max-seq", type=int, default=80)
    args = parser.parse_args()

    repo_root = Path(args.repo_root).resolve()
    hvpnet_root = repo_root / "HVPNeT"
    sys.path.insert(0, str(hvpnet_root))

    from models.bert_model import HMNeTNERModel
    from processor.dataset import MMPNERDataset, MMPNERProcessor

    data_path = {
        "dev": str(repo_root / "data/NER_data/twitter2015/valid.txt"),
        "dev_auximgs": str(repo_root / "data/NER_data/twitter2015/twitter2015_val_dict.pth"),
    }
    img_path = str(repo_root / "data/NER_data/twitter2015_images")
    aux_path = {"dev": str(repo_root / "data/NER_data/twitter2015_aux_images/val/crops")}
    bert_path = str(repo_root / "data/.hf/bert-base-uncased")

    transform = transforms.Compose(
        [
            transforms.Resize(256),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )

    model_args = SimpleNamespace(
        bert_name=bert_path,
        use_prompt=True,
        prompt_dim=800,
        prompt_len=4,
        device=args.device,
    )

    start = time.perf_counter()
    processor = MMPNERProcessor(data_path, bert_path)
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
    dataloader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False, num_workers=0)

    label_mapping = processor.get_label_mapping()
    label_list = list(label_mapping.keys())
    model = HMNeTNERModel(label_list, model_args).to(args.device)
    model.eval()

    emission_shapes: list[tuple[int, ...]] = []

    def capture_emissions(_module: torch.nn.Module, _inputs: tuple[torch.Tensor, ...], output: torch.Tensor) -> None:
        emission_shapes.append(tuple(output.shape))

    hook = model.fc.register_forward_hook(capture_emissions)
    batch = next(iter(dataloader))
    batch = tuple(item.to(args.device) if isinstance(item, torch.Tensor) else item for item in batch)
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
    elapsed = time.perf_counter() - start

    logits = output.logits
    decode_lengths = [len(seq) for seq in logits]
    print(f"batch_size={input_ids.shape[0]}")
    print(f"input_ids_shape={tuple(input_ids.shape)}")
    print(f"attention_mask_shape={tuple(attention_mask.shape)}")
    print(f"images_shape={tuple(images.shape)}")
    print(f"aux_imgs_shape={tuple(aux_imgs.shape)}")
    print(f"emissions_shape={emission_shapes[-1] if emission_shapes else None}")
    print(f"decode_batch_size={len(logits)}")
    print(f"decode_lengths={decode_lengths}")
    print(f"loss_is_none={output.loss is None}")
    if output.loss is not None:
        print(f"loss={float(output.loss.detach().cpu().item()):.6f}")
    print(f"elapsed_seconds={elapsed:.3f}")


if __name__ == "__main__":
    main()
