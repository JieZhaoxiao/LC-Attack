"""Layered Composition Attack (LC-Attack)."""

from __future__ import annotations

import random

import torch
import torch.nn as nn

from layers import alpha_composite, apply_transform_chain, load_layer_batch, sample_transform_chain


class LCAttack:
    """Generate transferable adversarial examples from ordered RGBA layers."""

    VARIATION_SCALES = (0.5, 1.0, 1.5, 2.0, 2.5, 3.0)

    def __init__(
        self,
        model: nn.Module,
        layer_root: str,
        device: torch.device | str,
        num_layers: int = 4,
        num_variations: int = 20,
        num_transformations: int = 20,
        iterations: int = 10,
        epsilon: float = 16 / 255,
        step_size: float | None = None,
        momentum: float = 1.0,
        candidate_batch_size: int = 4,
    ):
        if num_layers < 1 or num_variations < 0 or num_transformations < 0:
            raise ValueError("L must be positive and N, M must be non-negative")
        if iterations < 1 or candidate_batch_size < 1:
            raise ValueError("iterations and candidate_batch_size must be positive")
        self.model = model.eval()
        self.layer_root = layer_root
        self.device = torch.device(device)
        self.num_layers = num_layers
        self.num_variations = num_variations
        self.num_transformations = num_transformations
        self.iterations = iterations
        self.epsilon = float(epsilon)
        self.step_size = float(step_size if step_size is not None else epsilon / iterations)
        self.momentum = float(momentum)
        self.candidate_batch_size = candidate_batch_size
        self.loss = nn.CrossEntropyLoss(reduction="sum")

    def _sample_variation(self, reference: torch.Tensor) -> torch.Tensor:
        radius = random.choice(self.VARIATION_SCALES) * self.epsilon
        return torch.empty_like(reference).uniform_(-radius, radius)

    def _rebuild_candidate(
        self,
        rgb: torch.Tensor,
        alpha: torch.Tensor,
        delta: torch.Tensor,
        variation: torch.Tensor,
        residual: torch.Tensor,
        transform: bool,
    ) -> torch.Tensor:
        candidate_rgb = (rgb + delta + variation).clamp(0.0, 1.0)
        transformed_rgb, transformed_alpha = [], []
        for layer_index in range(self.num_layers):
            layer_rgb = candidate_rgb[:, layer_index]
            layer_alpha = alpha[:, layer_index]
            if transform:
                layer_rgb, layer_alpha = apply_transform_chain(
                    layer_rgb, layer_alpha, sample_transform_chain()
                )
            transformed_rgb.append(layer_rgb)
            transformed_alpha.append(layer_alpha)
        rebuilt = alpha_composite(
            torch.stack(transformed_rgb, dim=1),
            torch.stack(transformed_alpha, dim=1),
        )
        return (rebuilt + residual).clamp(0.0, 1.0)

    def _joint_gradient(
        self,
        rgb: torch.Tensor,
        alpha: torch.Tensor,
        delta: torch.Tensor,
        residual: torch.Tensor,
        labels: torch.Tensor,
    ) -> torch.Tensor:
        variation_count = max(self.num_variations, 1)
        transform_count = max(self.num_transformations, 1)
        total_candidates = variation_count * transform_count
        gradient = torch.zeros_like(delta)

        for _ in range(variation_count):
            variation = (
                self._sample_variation(delta)
                if self.num_variations > 0
                else torch.zeros_like(delta)
            )
            remaining = transform_count
            while remaining:
                chunk_size = min(remaining, self.candidate_batch_size)
                rebuilt = [
                    self._rebuild_candidate(
                        rgb, alpha, delta, variation, residual,
                        transform=self.num_transformations > 0,
                    )
                    for _ in range(chunk_size)
                ]
                logits = self.model(torch.cat(rebuilt, dim=0))
                repeated_labels = labels.repeat(chunk_size)
                chunk_loss = self.loss(logits, repeated_labels) / total_candidates
                gradient += torch.autograd.grad(chunk_loss, delta)[0]
                remaining -= chunk_size
        return gradient

    def __call__(
        self,
        images: torch.Tensor,
        labels: torch.Tensor,
        image_names: list[str],
    ) -> torch.Tensor:
        images = images.detach().to(self.device)
        labels = labels.detach().to(self.device)
        rgb, alpha = load_layer_batch(
            self.layer_root,
            image_names,
            self.num_layers,
            images.shape[-2:],
            self.device,
        )
        residual = (images - alpha_composite(rgb, alpha)).detach()
        delta = torch.zeros_like(rgb, requires_grad=True)
        velocity = torch.zeros_like(rgb)

        for _ in range(self.iterations):
            gradient = self._joint_gradient(rgb, alpha, delta, residual, labels)
            normalizer = gradient.abs().sum(dim=(2, 3, 4), keepdim=True).clamp_min(1e-12)
            velocity = self.momentum * velocity + gradient / normalizer
            delta = (delta + self.step_size * velocity.sign()).clamp(-self.epsilon, self.epsilon)
            delta = torch.maximum(delta, -rgb)
            delta = torch.minimum(delta, 1.0 - rgb).detach().requires_grad_(True)

        adversarial = alpha_composite((rgb + delta).clamp(0.0, 1.0), alpha) + residual
        adversarial = torch.maximum(adversarial, images - self.epsilon)
        adversarial = torch.minimum(adversarial, images + self.epsilon)
        return adversarial.clamp(0.0, 1.0).detach()
