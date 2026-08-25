"""Generate LC-Attack adversarial examples on a Res-50 surrogate model."""

from __future__ import annotations

import argparse
import random

import numpy as np
import torch
from torch.utils.data import DataLoader

from data import ImageNetAttackDataset, save_images
from lc_attack import LCAttack
from models import load_model


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", default="data")
    parser.add_argument("--layer-root", default="data/layers")
    parser.add_argument("--output-dir", default="outputs/resnet50")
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
    model = load_model("resnet50", args.device)
    attack = LCAttack(
        model=model,
        layer_root=args.layer_root,
        device=args.device,
        num_layers=args.layers,
        num_variations=args.variations,
        num_transformations=args.transformations,
        iterations=args.iterations,
        epsilon=args.epsilon,
        step_size=args.epsilon / args.iterations,
        momentum=args.momentum,
    )
    for images, labels, image_names in loader:
        adversarial = attack(images, labels, list(image_names))
        save_images(args.output_dir, adversarial, list(image_names))


if __name__ == "__main__":
    main()
