"""Dataset and lossless image I/O for the 1,000-image benchmark."""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
import torch
from PIL import Image


class ImageNetAttackDataset(torch.utils.data.Dataset):
    def __init__(self, data_root: str | Path, image_dir: str | Path | None = None):
        self.root = Path(data_root)
        self.image_dir = Path(image_dir) if image_dir else self.root / "clean"
        with (self.root / "labels.csv").open(newline="", encoding="utf-8") as handle:
            rows = list(csv.DictReader(handle))
        self.records = [(row["image"], int(row["label"])) for row in rows]

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int):
        image_name, label = self.records[index]
        with Image.open(self.image_dir / image_name) as image:
            image = image.convert("RGB").resize((224, 224))
            array = np.asarray(image, dtype=np.float32) / 255.0
        return torch.from_numpy(array).permute(2, 0, 1), label, image_name


def save_images(output_dir: str | Path, images: torch.Tensor, image_names: list[str]) -> None:
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    arrays = images.clamp(0.0, 1.0).permute(0, 2, 3, 1).cpu().numpy()
    arrays = np.rint(arrays * 255.0).astype(np.uint8)
    for array, image_name in zip(arrays, image_names):
        Image.fromarray(array).save(output / image_name, format="PNG")
