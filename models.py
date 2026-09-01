from __future__ import annotations

import torch
import torch.nn as nn
import torchvision.models as tv_models
import torchvision.transforms as transforms


SOURCE_MODELS = (
    "resnet50",
    "vit_base_patch16_224",
)

BLACK_BOX_TARGET_MODELS = (
    "densenet121",
    "resnext50_32x4d",
    "regnet_y_8gf",
    "vit_base_patch16_224",
    "pit_b_224",
    "visformer_small",
    "swin_tiny_patch4_window7_224",
)

SUPPORTED_MODELS = (
    "resnet50",
    "densenet121",
    "resnext50_32x4d",
    "regnet_y_8gf",
    "vit_base_patch16_224",
    "pit_b_224",
    "visformer_small",
    "swin_tiny_patch4_window7_224",
)

DISPLAY_NAMES = {
    "resnet50": "Res-50",
    "densenet121": "Dense-121",
    "resnext50_32x4d": "ResNeXt-50",
    "regnet_y_8gf": "RegNet-Y",
    "vit_base_patch16_224": "ViT-B",
    "pit_b_224": "PiT-B",
    "visformer_small": "Visformer-S",
    "swin_tiny_patch4_window7_224": "Swin-T",
}

TIMM_ALIASES = {
    "regnet_y_8gf": "regnety_080_tv.tv2_in1k",
    "vit_base_patch16_224": "vit_base_patch16_224.augreg2_in21k_ft_in1k",
    "pit_b_224": "pit_b_224.in1k",
    "visformer_small": "visformer_small.in1k",
    "swin_tiny_patch4_window7_224": "swin_tiny_patch4_window7_224.ms_in1k",
}

TORCHVISION_WEIGHTS = {
    "resnet50": tv_models.ResNet50_Weights.IMAGENET1K_V2,
    "resnet101": tv_models.ResNet101_Weights.IMAGENET1K_V2,
    "densenet121": tv_models.DenseNet121_Weights.IMAGENET1K_V1,
    "resnext50_32x4d": tv_models.ResNeXt50_32X4D_Weights.IMAGENET1K_V2,
}


class PreprocessingModel(nn.Module):
    def __init__(self, model: nn.Module, mean: tuple[float, ...], std: tuple[float, ...]):
        super().__init__()
        self.normalize = transforms.Normalize(mean, std)
        self.model = model

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        return self.model(self.normalize(images))


def load_model(name: str, device: torch.device | str, pretrained: bool = True) -> nn.Module:
    if name not in SUPPORTED_MODELS and name != "resnet101":
        raise ValueError(f"unsupported model: {name}")
    if name in tv_models.__dict__ and name not in TIMM_ALIASES:
        weights = TORCHVISION_WEIGHTS[name] if pretrained else None
        model = tv_models.__dict__[name](weights=weights)
        mean, std = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
    else:
        import timm

        model = timm.create_model(TIMM_ALIASES.get(name, name), pretrained=pretrained)
        mean = tuple(model.default_cfg["mean"])
        std = tuple(model.default_cfg["std"])
    wrapped = PreprocessingModel(model.eval(), mean, std).to(device).eval()
    for parameter in wrapped.parameters():
        parameter.requires_grad_(False)
    return wrapped
