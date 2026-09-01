from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader

from data import ImageNetAttackDataset
from models import DISPLAY_NAMES, SOURCE_MODELS, SUPPORTED_MODELS, load_model


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", default="data")
    parser.add_argument("--source-model", choices=SOURCE_MODELS, default="resnet50")
    parser.add_argument("--adv-dir")
    parser.add_argument("--models", default="all", help="all or comma-separated models")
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
    requested = SUPPORTED_MODELS if args.models == "all" else tuple(args.models.split(","))
    unknown = set(requested) - set(SUPPORTED_MODELS)
    if unknown:
        raise ValueError(f"unknown models: {sorted(unknown)}")

    adversarial_dir = args.adv_dir or f"data/adversarial/{args.source_model}"
    validation = validate_data(args.data_root, adversarial_dir)
    dataset = ImageNetAttackDataset(args.data_root, adversarial_dir)
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.workers,
        pin_memory=args.device.startswith("cuda"),
    )
    metrics = {}
    model_seconds = {}
    evaluation_started = time.perf_counter()
    for name in requested:
        model = load_model(name, args.device)
        started = time.perf_counter()
        value = evaluate_model(model, loader, args.device)
        model_seconds[name] = time.perf_counter() - started
        metrics[name] = value
        print(f"{DISPLAY_NAMES[name]}: {value:.1f}%")
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    target_metrics = {
        name: value for name, value in metrics.items() if name != args.source_model
    }
    target_average = (
        sum(target_metrics.values()) / len(target_metrics) if target_metrics else None
    )
    if target_average is not None:
        print(f"Target Avg.: {target_average:.1f}%")
    output = {
        **validation,
        "source_model": args.source_model,
        "evaluated_models": list(requested),
        "asr_percent": metrics,
        "target_average_percent": target_average,
        "evaluation_seconds": time.perf_counter() - evaluation_started,
        "model_seconds": model_seconds,
    }
    if args.output:
        Path(args.output).write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
