from __future__ import annotations

from typing import Dict, Tuple

import torch
import torch.nn as nn
from torchvision import models


class ConvBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, stride: int = 1):
        super().__init__()
        self.conv = nn.Conv2d(
            in_channels, out_channels, kernel_size=3, stride=stride, padding=1, bias=False
        )
        self.bn = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv(x)
        x = self.bn(x)
        x = self.relu(x)
        return x


class ResidualBlock(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        stride: int = 1,
        dropout: float = 0.0,
    ):
        super().__init__()
        self.conv1 = ConvBlock(in_channels, out_channels, stride=stride)
        self.conv2 = nn.Conv2d(
            out_channels, out_channels, kernel_size=3, stride=1, padding=1, bias=False
        )
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        self.dropout = nn.Dropout2d(p=dropout) if dropout > 0 else nn.Identity()

        if stride != 1 or in_channels != out_channels:
            self.downsample = nn.Sequential(
                nn.Conv2d(
                    in_channels,
                    out_channels,
                    kernel_size=1,
                    stride=stride,
                    bias=False,
                ),
                nn.BatchNorm2d(out_channels),
            )
        else:
            self.downsample = nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = self.downsample(x)

        out = self.conv1(x)
        out = self.conv2(out)
        out = self.bn2(out)
        out = self.dropout(out)

        out += identity
        out = self.relu(out)
        return out


class BaselineCNN(nn.Module):
    """A strong handcrafted CNN with residual-style connections for CIFAR-10."""

    def __init__(self, num_classes: int = 10, dropout: float = 0.3):
        super().__init__()
        self.stem = nn.Sequential(
            ConvBlock(3, 64, stride=1),
            ConvBlock(64, 64, stride=1),
        )

        self.layer1 = ResidualBlock(64, 128, stride=2, dropout=dropout)
        self.layer2 = ResidualBlock(128, 256, stride=2, dropout=dropout)
        self.layer3 = ResidualBlock(256, 256, stride=2, dropout=dropout)

        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Sequential(
            nn.Flatten(),
            nn.Linear(256, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout),
            nn.Linear(256, num_classes),
        )

        self._init_weights()

    def _init_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.kaiming_uniform_(m.weight, a=5**0.5)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.avgpool(x)
        x = self.fc(x)
        return x


class ResNet18Classifier(nn.Module):
    """ResNet18 backbone adapted for CIFAR-10 with configurable fine-tuning."""

    def __init__(self, num_classes: int = 10, pretrained: bool = True, dropout: float = 0.2):
        super().__init__()
        try:
            # Newer torchvision API with weights
            from torchvision.models import ResNet18_Weights

            weights = ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
            backbone = models.resnet18(weights=weights)
        except Exception:
            backbone = models.resnet18(pretrained=pretrained)

        in_features = backbone.fc.in_features
        backbone.fc = nn.Identity()
        self.backbone = backbone

        self.head = nn.Sequential(
            nn.Dropout(p=dropout),
            nn.Linear(in_features, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feats = self.backbone(x)
        logits = self.head(feats)
        return logits


def build_model(cfg: Dict) -> Tuple[nn.Module, str]:
    """Factory for models based on config."""
    model_cfg = cfg.get("model", {})
    name = model_cfg.get("model_name", "baseline_cnn").lower()
    num_classes = model_cfg.get("num_classes", 10)
    dropout = model_cfg.get("dropout", 0.3)

    if name == "baseline_cnn":
        model = BaselineCNN(num_classes=num_classes, dropout=dropout)
    elif name in ("resnet18", "improved_resnet18"):
        pretrained = model_cfg.get("pretrained", True)
        head_dropout = model_cfg.get("head_dropout", 0.2)
        model = ResNet18Classifier(
            num_classes=num_classes,
            pretrained=pretrained,
            dropout=head_dropout,
        )
    else:
        raise ValueError(f"Unknown model_name '{name}' in config.")

    return model, name

