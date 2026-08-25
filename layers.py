"""Ordered RGBA composition and layer-level input transformations."""

from __future__ import annotations

import random
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torchvision.transforms import InterpolationMode
from torchvision.transforms import functional as TF


ROTATION_ANGLES = (5, -5, 15, -15, 45, -45, 90, -90, 180)
INTENSITY_DIVISORS = tuple(range(2, 9))
RESIZE_RATES = tuple(round(1.1 + 0.2 * index, 1) for index in range(10))

TRANSFORM_POOL = (
    (("identity", None),)
    + (("vertical_flip", None), ("horizontal_flip", None))
    + (("vertical_shift", None), ("horizontal_shift", None))
    + tuple(("rotate", angle) for angle in ROTATION_ANGLES)
    + tuple(("intensity", divisor) for divisor in INTENSITY_DIVISORS)
    + tuple(("resize_pad", rate) for rate in RESIZE_RATES)
)


def alpha_composite(rgb: torch.Tensor, alpha: torch.Tensor) -> torch.Tensor:
    """Compose bottom-to-top layers with shapes [B, L, 3, H, W] and [B, L, 1, H, W]."""
    if rgb.ndim != 5 or alpha.ndim != 5:
        raise ValueError("rgb and alpha must be five-dimensional tensors")
    if rgb.shape[:2] != alpha.shape[:2] or rgb.shape[2] != 3 or alpha.shape[2] != 1:
        raise ValueError("incompatible RGB and alpha shapes")
    canvas = torch.zeros_like(rgb[:, 0])
    for layer_index in range(rgb.shape[1]):
        layer_alpha = alpha[:, layer_index].clamp(0.0, 1.0)
        canvas = layer_alpha * rgb[:, layer_index] + (1.0 - layer_alpha) * canvas
    return canvas


def load_layer_batch(
    layer_root: str | Path,
    image_names: list[str],
    num_layers: int,
    size: tuple[int, int],
    device: torch.device | str,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Load Qwen-Image-Layered RGBA outputs stored as layers/<image>/<1..L>.png."""
    batches = []
    root = Path(layer_root)
    for image_name in image_names:
        image_id = Path(image_name).stem
        paths = [root / image_id / f"{index}.png" for index in range(1, num_layers + 1)]
        missing = [path for path in paths if not path.is_file()]
        if missing:
            raise FileNotFoundError(f"missing RGBA layer: {missing[0]}")
        rgba = []
        for path in paths:
            with Image.open(path) as image:
                rgba.append(np.asarray(image.convert("RGBA"), dtype=np.float32) / 255.0)
        batches.append(torch.from_numpy(np.stack(rgba)).permute(0, 3, 1, 2))

    tensor = torch.stack(batches).to(device=device, dtype=torch.float32)
    if tensor.shape[-2:] != size:
        flat = tensor.flatten(0, 1)
        flat = F.interpolate(flat, size=size, mode="bilinear", align_corners=False)
        tensor = flat.unflatten(0, (len(batches), num_layers))
    return tensor[:, :, :3], tensor[:, :, 3:4].clamp(0.0, 1.0)


def sample_transform_chain() -> tuple[tuple[str, float | int | None], ...]:
    """Sample two to four common image operations for one RGBA layer."""
    return tuple(random.choice(TRANSFORM_POOL) for _ in range(random.randint(2, 4)))


def _resize_and_pad(rgb: torch.Tensor, alpha: torch.Tensor, rate: float):
    height, width = rgb.shape[-2:]
    if height != width:
        raise ValueError("resize-and-pad currently expects square inputs")
    outer_size = max(height + 1, int(round(height * rate)))
    inner_size = random.randrange(height, outer_size)
    joined = F.interpolate(
        torch.cat((rgb, alpha), dim=1),
        size=(inner_size, inner_size),
        mode="bilinear",
        align_corners=False,
    )
    remainder = outer_size - inner_size
    top = random.randint(0, remainder)
    left = random.randint(0, remainder)
    joined = F.pad(joined, (left, remainder - left, top, remainder - top))
    joined = F.interpolate(joined, size=(height, width), mode="bilinear", align_corners=False)
    return joined[:, :3], joined[:, 3:4]


def apply_transform_chain(
    rgb: torch.Tensor,
    alpha: torch.Tensor,
    chain: tuple[tuple[str, float | int | None], ...],
) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply spatial operations to RGB and an alpha copy with identical parameters."""
    for operation, value in chain:
        if operation == "identity":
            continue
        if operation == "vertical_flip":
            rgb, alpha = rgb.flip(-2), alpha.flip(-2)
        elif operation == "horizontal_flip":
            rgb, alpha = rgb.flip(-1), alpha.flip(-1)
        elif operation == "vertical_shift":
            offset = random.randrange(rgb.shape[-2])
            rgb, alpha = rgb.roll(offset, -2), alpha.roll(offset, -2)
        elif operation == "horizontal_shift":
            offset = random.randrange(rgb.shape[-1])
            rgb, alpha = rgb.roll(offset, -1), alpha.roll(offset, -1)
        elif operation == "rotate":
            joined = TF.rotate(
                torch.cat((rgb, alpha), dim=1),
                float(value),
                interpolation=InterpolationMode.BILINEAR,
            )
            rgb, alpha = joined[:, :3], joined[:, 3:4]
        elif operation == "intensity":
            rgb = rgb / float(value)
        elif operation == "resize_pad":
            rgb, alpha = _resize_and_pad(rgb, alpha, float(value))
        else:
            raise ValueError(f"unknown transformation: {operation}")
    return rgb, alpha
