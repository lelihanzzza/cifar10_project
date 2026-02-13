import random
from typing import Tuple

import torch
from torchvision import transforms


CIFAR10_MEAN: Tuple[float, float, float] = (0.4914, 0.4822, 0.4465)
CIFAR10_STD: Tuple[float, float, float] = (0.2470, 0.2435, 0.2616)


class Cutout(object):
    """Randomly mask out one or more patches from an image.

    This implementation operates on tensors in CHW format and assumes images are in [0, 1] range.
    """

    def __init__(self, n_holes: int = 1, length: int = 16):
        self.n_holes = n_holes
        self.length = length

    def __call__(self, img: torch.Tensor) -> torch.Tensor:
        h = img.size(1)
        w = img.size(2)

        mask = torch.ones((h, w), dtype=img.dtype, device=img.device)

        for _ in range(self.n_holes):
            y = random.randint(0, h - 1)
            x = random.randint(0, w - 1)

            y1 = int(max(0, y - self.length // 2))
            y2 = int(min(h, y + self.length // 2))
            x1 = int(max(0, x - self.length // 2))
            x2 = int(min(w, x + self.length // 2))

            mask[y1:y2, x1:x2] = 0.0

        mask = mask.expand_as(img)
        img = img * mask
        return img


def build_train_transform(cfg_aug: dict) -> transforms.Compose:
    """Build training data augmentation pipeline from config."""
    tfs = []

    if cfg_aug.get("random_crop", True):
        tfs.append(
            transforms.RandomCrop(
                32, padding=cfg_aug.get("random_crop_padding", 4)
            )
        )

    if cfg_aug.get("random_horizontal_flip", True):
        tfs.append(transforms.RandomHorizontalFlip())

    if cfg_aug.get("color_jitter", True):
        tfs.append(
            transforms.ColorJitter(
                brightness=cfg_aug.get("brightness", 0.2),
                contrast=cfg_aug.get("contrast", 0.2),
                saturation=cfg_aug.get("saturation", 0.2),
                hue=cfg_aug.get("hue", 0.02),
            )
        )

    if cfg_aug.get("random_rotation", True):
        tfs.append(transforms.RandomRotation(cfg_aug.get("rotation_degrees", 15)))

    tfs.append(transforms.ToTensor())
    tfs.append(transforms.Normalize(CIFAR10_MEAN, CIFAR10_STD))

    if cfg_aug.get("cutout", True):
        tfs.append(
            Cutout(
                n_holes=cfg_aug.get("cutout_n_holes", 1),
                length=cfg_aug.get("cutout_length", 16),
            )
        )

    return transforms.Compose(tfs)


def build_eval_transform() -> transforms.Compose:
    """Build evaluation (val/test) transforms with normalization only."""
    return transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize(CIFAR10_MEAN, CIFAR10_STD),
        ]
    )

