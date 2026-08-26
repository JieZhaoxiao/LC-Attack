"""Decompose clean images into four ordered RGBA layers."""

from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from data import ImageNetAttackDataset


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", default="data")
    parser.add_argument("--output-dir", default="data/layers")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--layers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--steps", type=int, default=50)
    parser.add_argument("--resolution", type=int, default=640)
    parser.add_argument("--timing-output", default="data/layers/decomposition_timing.json")
    return parser.parse_args()


def main():
    args = parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("Qwen-Image-Layered decomposition requires a CUDA device")

    try:
        from diffusers import QwenImageLayeredPipeline
    except ImportError as error:
        raise RuntimeError(
            "Install the latest diffusers and transformers before decomposition"
        ) from error

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    pipeline = QwenImageLayeredPipeline.from_pretrained("Qwen/Qwen-Image-Layered")
    pipeline = pipeline.to(args.device, torch.bfloat16)
    pipeline.set_progress_bar_config(disable=None)
    generator = torch.Generator(device=args.device).manual_seed(args.seed)

    dataset = ImageNetAttackDataset(args.data_root)
    output_root = Path(args.output_dir)
    timing_path = Path(args.timing_output)
    seconds_by_image = {}
    if timing_path.is_file():
        previous = json.loads(timing_path.read_text(encoding="utf-8"))
        if previous.get("num_layers") == args.layers:
            seconds_by_image.update(previous.get("seconds_by_image", {}))
    for image_name, _ in dataset.records:
        destination = output_root / Path(image_name).stem
        expected = [destination / f"{index}.png" for index in range(1, args.layers + 1)]
        if all(path.is_file() for path in expected):
            continue

        with Image.open(dataset.image_dir / image_name) as handle:
            image = handle.convert("RGBA")
        torch.cuda.synchronize()
        started = time.perf_counter()
        with torch.inference_mode():
            result = pipeline(
                image=image,
                generator=generator,
                true_cfg_scale=4.0,
                negative_prompt=" ",
                num_inference_steps=args.steps,
                num_images_per_prompt=1,
                layers=args.layers,
                resolution=args.resolution,
                cfg_normalize=True,
                use_en_prompt=True,
            ).images[0]
        torch.cuda.synchronize()
        seconds_by_image[image_name] = time.perf_counter() - started
        if len(result) != args.layers:
            raise RuntimeError(f"expected {args.layers} layers, received {len(result)}")
        destination.mkdir(parents=True, exist_ok=True)
        for index, layer in enumerate(result, start=1):
            layer.convert("RGBA").save(destination / f"{index}.png")

    timing_path.parent.mkdir(parents=True, exist_ok=True)
    timing = {
        "model": "Qwen/Qwen-Image-Layered",
        "device": args.device,
        "num_layers": args.layers,
        "inference_steps": args.steps,
        "resolution": args.resolution,
        "seed": args.seed,
        "sample_count": len(seconds_by_image),
        "decomposition_seconds_per_image": (
            sum(seconds_by_image.values()) / len(seconds_by_image)
            if seconds_by_image
            else None
        ),
        "seconds_by_image": seconds_by_image,
    }
    timing_path.write_text(json.dumps(timing, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
