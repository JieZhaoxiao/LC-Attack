"""Evaluate the released Res-50 adversarial examples on the Table 1 classifiers."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader

from data import ImageNetAttackDataset
from models import DISPLAY_NAMES, PAPER_MODELS, load_model


PAPER_ASR = {
    "resnet50": 99.5,
    "densenet121": 98.9,
    "resnext50_32x4d": 98.6,
    "regnet_y_8gf": 97.3,
    "vit_base_patch16_224": 83.5,
    "pit_b_224": 91.6,
    "visformer_small": 95.8,
    "swin_tiny_patch4_window7_224": 94.3,
}


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", default="data")
    parser.add_argument("--adv-dir", default="data/adversarial/resnet50")
    parser.add_argument("--models", default="all", help="all or comma-separated model names")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--output", help="optional JSON output path")
    return parser.parse_args()


def validate_data(data_root: str, adversarial_dir: str) -> dict[str, float | int]:
    dataset = ImageNetAttackDataset(data_root, adversarial_dir)
    if len(dataset) != 1000:
        raise ValueError(f"expected 1,000 samples, found {len(dataset)}")
    expected_names = [f"{index}.png" for index in range(1, 1001)]
    actual_names = [name for name, _ in dataset.records]
    if actual_names != expected_names:
        raise ValueError("labels.csv must list images consecutively from 1.png to 1000.png")

    clean_root = Path(data_root) / "clean"
    adv_root = Path(adversarial_dir)
    max_pixel_difference = 0
    for image_name in expected_names:
        with Image.open(clean_root / image_name) as clean_image:
            clean = np.asarray(clean_image.convert("RGB"), dtype=np.int16)
        with Image.open(adv_root / image_name) as adv_image:
            adversarial = np.asarray(adv_image.convert("RGB"), dtype=np.int16)
        if clean.shape != adversarial.shape:
            raise ValueError(f"shape mismatch for {image_name}")
        max_pixel_difference = max(
            max_pixel_difference, int(np.abs(clean - adversarial).max())
        )
    if max_pixel_difference > 16:
        raise ValueError(f"pixel difference {max_pixel_difference} exceeds 16/255")
    return {"sample_count": len(dataset), "maximum_pixel_difference": max_pixel_difference}


@torch.inference_mode()
def evaluate_model(model, loader, device):
    correct = total = 0
    for images, labels, _ in loader:
        predictions = model(images.to(device)).argmax(1).cpu()
        correct += int((predictions == labels).sum())
        total += labels.numel()
    return 100.0 * (1.0 - correct / total)


def main():
    args = parse_args()
    requested = PAPER_MODELS if args.models == "all" else tuple(args.models.split(","))
    unknown = set(requested) - set(PAPER_MODELS)
    if unknown:
        raise ValueError(f"unknown models: {sorted(unknown)}")

    validation = validate_data(args.data_root, args.adv_dir)
    dataset = ImageNetAttackDataset(args.data_root, args.adv_dir)
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.workers,
        pin_memory=args.device.startswith("cuda"),
    )
    metrics = {}
    matches = {}
    for name in requested:
        model = load_model(name, args.device)
        value = evaluate_model(model, loader, args.device)
        metrics[name] = value
        matches[name] = round(value, 1) == PAPER_ASR[name]
        print(
            f"{DISPLAY_NAMES[name]}: {value:.1f}% "
            f"(paper {PAPER_ASR[name]:.1f}%, match={matches[name]})"
        )
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    black_box = [metrics[name] for name in requested if name != "resnet50"]
    target_average = sum(black_box) / len(black_box) if black_box else None
    target_match = (
        round(target_average, 1) == 94.3 if len(requested) == len(PAPER_MODELS) else None
    )
    if target_average is not None:
        print(f"Target Avg.: {target_average:.1f}% (paper 94.3%, match={target_match})")
    output = {
        **validation,
        "source_model": "resnet50",
        "asr_percent": metrics,
        "target_average_percent": target_average,
        "matches_paper": {**matches, "target_average": target_match},
    }
    if args.output:
        Path(args.output).write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
