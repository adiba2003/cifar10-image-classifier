"""Model definitions for CIFAR-10 image classification.

Includes:
- SmallCIFARCNN: lightweight custom CNN with BatchNorm, residual shortcuts, Dropout, and GAP.
- ResNet18 transfer learning model (ImageNet weights, configurable layer unfreezing).
- MobileNetV2 transfer learning model (ImageNet weights, configurable stage unfreezing).
"""

from __future__ import annotations

import torch
import torch.nn as nn
from torchvision import models

from .config import NUM_CLASSES


class ConvBlock(nn.Module):
    """Conv2d -> BatchNorm2d -> SiLU helper block."""

    def __init__(self, in_ch: int, out_ch: int, kernel_size: int = 3, stride: int = 1, padding: int = 1) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=kernel_size, stride=stride, padding=padding, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.SiLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class ResidualBlock(nn.Module):
    """Compact two-layer residual block with optional projection shortcut."""

    def __init__(self, in_ch: int, out_ch: int, stride: int = 1, dropout: float = 0.1) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch, out_ch, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_ch)
        self.act = nn.SiLU(inplace=True)
        self.dropout = nn.Dropout2d(dropout) if dropout > 0 else nn.Identity()
        self.conv2 = nn.Conv2d(out_ch, out_ch, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_ch)

        if stride != 1 or in_ch != out_ch:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_ch, out_ch, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(out_ch),
            )
        else:
            self.shortcut = nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.act(self.bn1(self.conv1(x)))
        out = self.dropout(out)
        out = self.bn2(self.conv2(out))
        out = self.act(out + self.shortcut(x))
        return out


class SmallCIFARCNN(nn.Module):
    """Custom lightweight residual CNN tailored for 32x32 CIFAR-10 images."""

    def __init__(self, num_classes: int = NUM_CLASSES, dropout: float = 0.25) -> None:
        super().__init__()
        self.stem = ConvBlock(3, 32)
        self.stage1 = nn.Sequential(
            ResidualBlock(32, 32, stride=1, dropout=0.05),
        )
        self.stage2 = nn.Sequential(
            ResidualBlock(32, 64, stride=2, dropout=0.10),
        )
        self.stage3 = nn.Sequential(
            ResidualBlock(64, 128, stride=2, dropout=0.15),
        )
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(dropout),
            nn.Linear(128, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        x = self.stage1(x)
        x = self.stage2(x)
        x = self.stage3(x)
        x = self.pool(x)
        return self.classifier(x)


def build_resnet18_transfer(
    num_classes: int = NUM_CLASSES,
    pretrained: bool = True,
    unfreeze_layers: tuple[str, ...] = ("layer4",),
    dropout: float = 0.25,
) -> nn.Module:
    """Build ImageNet-pretrained ResNet18 with a regularized CIFAR-10 head."""
    weights = models.ResNet18_Weights.DEFAULT if pretrained else None
    model = models.resnet18(weights=weights)

    if pretrained:
        for param in model.parameters():
            param.requires_grad = False
        for layer_name in unfreeze_layers:
            if hasattr(model, layer_name):
                for param in getattr(model, layer_name).parameters():
                    param.requires_grad = True

    in_features = model.fc.in_features
    model.fc = nn.Sequential(
        nn.Dropout(dropout),
        nn.Linear(in_features, num_classes),
    )
    return model


def build_mobilenet_v2_transfer(
    num_classes: int = NUM_CLASSES,
    pretrained: bool = True,
    unfreeze_last_blocks: int = 3,
    dropout: float = 0.25,
) -> nn.Module:
    """Build ImageNet-pretrained MobileNetV2 with a regularized CIFAR-10 head."""
    weights = models.MobileNet_V2_Weights.DEFAULT if pretrained else None
    model = models.mobilenet_v2(weights=weights)

    if pretrained:
        for param in model.parameters():
            param.requires_grad = False
        for block in model.features[-unfreeze_last_blocks:]:
            for param in block.parameters():
                param.requires_grad = True

    in_features = model.classifier[1].in_features
    model.classifier = nn.Sequential(
        nn.Dropout(dropout),
        nn.Linear(in_features, num_classes),
    )
    return model


def build_model(model_name: str, num_classes: int = NUM_CLASSES, pretrained: bool = True) -> nn.Module:
    """Factory function returning the requested architecture."""
    if model_name == "custom_cnn":
        return SmallCIFARCNN(num_classes=num_classes)
    if model_name == "resnet18":
        return build_resnet18_transfer(num_classes=num_classes, pretrained=pretrained)
    if model_name == "mobilenet_v2":
        return build_mobilenet_v2_transfer(num_classes=num_classes, pretrained=pretrained)
    raise ValueError(f"Unknown model name: {model_name!r}")


def get_gradcam_target_layer(model: nn.Module, model_name: str) -> nn.Module:
    """Return the last spatial convolutional layer suitable for Grad-CAM."""
    if model_name == "custom_cnn":
        return model.stage3[-1].conv2
    if model_name == "resnet18":
        return model.layer4[-1].conv2
    if model_name == "mobilenet_v2":
        return model.features[-1][0]
    raise ValueError(f"No Grad-CAM target layer configured for {model_name!r}")


def count_parameters(model: nn.Module) -> dict[str, int]:
    """Return total and trainable parameter counts."""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {"total": int(total), "trainable": int(trainable)}
