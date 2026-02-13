from __future__ import annotations

import csv
import os
from dataclasses import dataclass
from typing import Dict, List, Tuple

import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset, Subset
from torchvision import datasets

from .augmentations import build_eval_transform, build_train_transform


@dataclass
class DataLoaders:
    train: DataLoader
    val: DataLoader
    test: DataLoader
    classes: List[str]


class KaggleCIFAR10Dataset(Dataset):
    """CIFAR-10 dataset in Kaggle format (train images + trainLabels.csv)."""

    def __init__(self, image_paths: List[str], labels: List[int], transform=None):
        assert len(image_paths) == len(labels), "Image paths and labels length mismatch."
        self.image_paths = image_paths
        self.labels = labels
        self.transform = transform

    def __len__(self) -> int:
        return len(self.image_paths)

    def __getitem__(self, index: int):
        path = self.image_paths[index]
        label = self.labels[index]
        img = Image.open(path).convert("RGB")
        if self.transform is not None:
            img = self.transform(img)
        return img, label


def _is_kaggle_cifar10(root: str) -> bool:
    kaggle_root = os.path.join(root, "cifar-10")
    return os.path.isfile(os.path.join(kaggle_root, "trainLabels.csv"))


def _ensure_kaggle_extracted(root: str) -> str:
    """Ensure Kaggle CIFAR-10 7z archives are extracted.

    Returns the kaggle_root path containing train/ and test/ directories.
    """
    kaggle_root = os.path.join(root, "cifar-10")
    train_dir = os.path.join(kaggle_root, "train")

    if not os.path.isdir(train_dir):
        train_archive = os.path.join(kaggle_root, "train.7z")
        if not os.path.exists(train_archive):
            raise FileNotFoundError(
                f"Expected Kaggle CIFAR-10 archive at {train_archive}, "
                "but it was not found. Please ensure the dataset is placed correctly."
            )
        try:
            import py7zr
        except ImportError as e:
            raise ImportError(
                "py7zr is required to automatically extract CIFAR-10 Kaggle archives. "
                "Install it via 'pip install py7zr'."
            ) from e

        with py7zr.SevenZipFile(train_archive, mode="r") as z:
            z.extractall(path=kaggle_root)

    return kaggle_root


def _build_kaggle_dataset(
    data_dir: str,
    train_transform,
    eval_transform,
    seed: int,
    val_ratio: float,
    test_ratio: float,
) -> Tuple[DataLoader, DataLoader, DataLoader, List[str]]:
    kaggle_root = _ensure_kaggle_extracted(data_dir)
    labels_path = os.path.join(kaggle_root, "trainLabels.csv")

    ids: List[str] = []
    label_strs: List[str] = []
    with open(labels_path, "r") as f:
        reader = csv.DictReader(f)
        for row in reader:
            ids.append(row["id"])
            label_strs.append(row["label"])

    classes = sorted(set(label_strs))
    class_to_idx = {c: i for i, c in enumerate(classes)}

    image_paths = [os.path.join(kaggle_root, "train", f"{id_}.png") for id_ in ids]
    labels = [class_to_idx[lbl] for lbl in label_strs]

    full_aug = KaggleCIFAR10Dataset(image_paths, labels, transform=train_transform)
    full_eval = KaggleCIFAR10Dataset(image_paths, labels, transform=eval_transform)

    n_total = len(full_aug)
    n_val = int(n_total * val_ratio)
    n_test = int(n_total * test_ratio)
    n_train = n_total - n_val - n_test
    if n_train <= 0:
        raise ValueError("Invalid val_ratio/test_ratio; training set would be empty.")

    generator = torch.Generator().manual_seed(seed)
    indices = torch.randperm(n_total, generator=generator).tolist()

    val_indices = indices[:n_val]
    test_indices = indices[n_val : n_val + n_test]
    train_indices = indices[n_val + n_test :]

    train_ds = Subset(full_aug, train_indices)
    val_ds = Subset(full_eval, val_indices)
    test_ds = Subset(full_eval, test_indices)

    return train_ds, val_ds, test_ds, classes


def _build_torchvision_dataset(
    data_dir: str,
    train_transform,
    eval_transform,
    seed: int,
    val_ratio: float,
) -> Tuple[Dataset, Dataset, Dataset, List[str]]:
    train_full_aug = datasets.CIFAR10(
        root=data_dir,
        train=True,
        download=False,
        transform=train_transform,
    )
    train_full_eval = datasets.CIFAR10(
        root=data_dir,
        train=True,
        download=False,
        transform=eval_transform,
    )

    n_total = len(train_full_aug)
    n_val = int(n_total * val_ratio)
    n_train = n_total - n_val
    if n_train <= 0:
        raise ValueError("Invalid val_ratio; training set would be empty.")

    generator = torch.Generator().manual_seed(seed)
    indices = torch.randperm(n_total, generator=generator).tolist()

    val_indices = indices[:n_val]
    train_indices = indices[n_val:]

    train_ds = Subset(train_full_aug, train_indices)
    val_ds = Subset(train_full_eval, val_indices)

    test_ds = datasets.CIFAR10(
        root=data_dir,
        train=False,
        download=False,
        transform=eval_transform,
    )

    classes = train_full_aug.classes
    return train_ds, val_ds, test_ds, classes


def create_dataloaders(cfg: Dict) -> DataLoaders:
    """Create train/val/test dataloaders for CIFAR-10 based on config.

    Automatically supports:
      - torchvision CIFAR-10 format (default)
      - Kaggle CIFAR-10 format under dataset/cifar-10/ with train.7z and trainLabels.csv
    """
    data_cfg = cfg.get("data", {})
    batch_size = data_cfg.get("batch_size", 128)
    num_workers = data_cfg.get("num_workers", 4)
    pin_memory = data_cfg.get("pin_memory", True)
    val_ratio = data_cfg.get("val_ratio", 0.1)
    test_ratio = data_cfg.get("test_ratio", 0.1)
    data_dir = data_cfg.get("data_dir", "./dataset")
    seed = cfg.get("seed", 42)
    data_format = data_cfg.get("data_format", "auto")

    train_transform = build_train_transform(data_cfg.get("augmentations", {}))
    eval_transform = build_eval_transform()

    if data_format == "auto":
        if _is_kaggle_cifar10(data_dir):
            data_format = "kaggle"
        else:
            data_format = "torchvision"

    if data_format == "kaggle":
        train_ds, val_ds, test_ds, classes = _build_kaggle_dataset(
            data_dir=data_dir,
            train_transform=train_transform,
            eval_transform=eval_transform,
            seed=seed,
            val_ratio=val_ratio,
            test_ratio=test_ratio,
        )
    elif data_format == "torchvision":
        train_ds, val_ds, test_ds, classes = _build_torchvision_dataset(
            data_dir=data_dir,
            train_transform=train_transform,
            eval_transform=eval_transform,
            seed=seed,
            val_ratio=val_ratio,
        )
    else:
        raise ValueError(f"Unsupported data_format '{data_format}'. Use 'auto', 'torchvision', or 'kaggle'.")

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=True,
    )

    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )

    test_loader = DataLoader(
        test_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )

    return DataLoaders(train=train_loader, val=val_loader, test=test_loader, classes=classes)


