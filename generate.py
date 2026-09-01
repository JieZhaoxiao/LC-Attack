from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from data import ImageNetAttackDataset, save_images
from lc_attack import LCAttack
from models import SOURCE_MODELS, load_model


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", default="data")
    parser.add_argument("--layer-root", default="data/layers")
    parser.add_argument("--source-model", choices=SOURCE_MODELS, default="resnet50")
    parser.add_argument("--output-dir")
    parser.add_argument("--decomposition-timing")
    parser.add_argument("--timing-output")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--layers", type=int, default=4)
    parser.add_argument("--variations", type=int, default=20)
    parser.add_argument("--transformations", type=int, default=20)
    parser.add_argument("--iterations", type=int, default=10)
    parser.add_argument("--epsilon", type=float, default=16 / 255)
    parser.add_argument("--momentum", type=float, default=1.0)
    return parser.parse_args()


def main():
    args = parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    dataset = ImageNetAttackDataset(args.data_root)
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.workers,
        pin_memory=torch.cuda.is_available(),
    )
    output_dir = Path(args.output_dir or f"outputs/{args.source_model}")
    model = load_model(args.source_model, args.device)
    layer_root = Path(args.layer_root) / f"L{args.layers}"
    attack = LCAttack(
        model=model,
        layer_root=layer_root,
        device=args.device,
        num_layers=args.layers,
        num_variations=args.variations,
        num_transformations=args.transformations,
        iterations=args.iterations,
        epsilon=args.epsilon,
        step_size=args.epsilon / args.iterations,
        momentum=args.momentum,
    )
    generation_seconds = {}
    started = time.perf_counter()
    for images, labels, image_names in loader:
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        batch_started = time.perf_counter()
        adversarial = attack(images, labels, list(image_names))
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        elapsed = time.perf_counter() - batch_started
        per_image = elapsed / len(image_names)
        generation_seconds.update({name: per_image for name in image_names})
        save_images(output_dir, adversarial, list(image_names))

    decomposition_seconds = {}
    decomposition_path = Path(
        args.decomposition_timing or layer_root / "decomposition_timing.json"
    )
    if decomposition_path.is_file():
        payload = json.loads(decomposition_path.read_text(encoding="utf-8"))
        if payload.get("num_layers") != args.layers:
            raise ValueError("decomposition timing does not match --layers")
        decomposition_seconds = payload.get("seconds_by_image", {})
    combined = {
        name: generation_seconds[name] + float(decomposition_seconds[name])
        for name in generation_seconds.keys() & decomposition_seconds.keys()
    }
    timing = {
        "source_model": args.source_model,
        "device": args.device,
        "batch_size": args.batch_size,
        "sample_count": len(generation_seconds),
        "num_layers": args.layers,
        "num_variations": args.variations,
        "num_transformations": args.transformations,
        "iterations": args.iterations,
        "epsilon": args.epsilon,
        "step_size": args.epsilon / args.iterations,
        "momentum": args.momentum,
        "seed": args.seed,
        "wall_clock_seconds": time.perf_counter() - started,
        "attack_seconds_per_image": sum(generation_seconds.values()) / len(generation_seconds),
        "decomposition_seconds_per_image": (
            sum(float(decomposition_seconds[name]) for name in generation_seconds if name in decomposition_seconds)
            / len(combined)
            if combined
            else None
        ),
        "total_seconds_per_image": sum(combined.values()) / len(combined) if combined else None,
        "seconds_by_image": generation_seconds,
    }
    timing_path = Path(args.timing_output or output_dir / "generation_timing.json")
    timing_path.parent.mkdir(parents=True, exist_ok=True)
    timing_path.write_text(json.dumps(timing, indent=2) + "\n", encoding="utf-8")
    print(f"Generated {len(generation_seconds)} images with {args.source_model}.")
    print(f"Attack time: {timing['attack_seconds_per_image']:.3f} seconds per image.")
    if timing["total_seconds_per_image"] is not None:
        print(
            "Decomposition + attack time: "
            f"{timing['total_seconds_per_image']:.3f} seconds per image."
        )


if __name__ == "__main__":
    main()
