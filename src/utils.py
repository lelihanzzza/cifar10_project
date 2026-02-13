from __future__ import annotations

import logging
import os
import random
from datetime import datetime
from typing import Any, Dict, Iterable, List, Tuple

import numpy as np
import torch
import torch.nn as nn
from matplotlib import pyplot as plt
from sklearn.metrics import ConfusionMatrixDisplay
from thop import profile


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def get_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


class AverageMeter:
    """Computes and stores the average and current value."""

    def __init__(self, name: str):
        self.name = name
        self.reset()

    def reset(self) -> None:
        self.val = 0.0
        self.avg = 0.0
        self.sum = 0.0
        self.count = 0

    def update(self, val: float, n: int = 1) -> None:
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count if self.count > 0 else 0.0


def accuracy(output: torch.Tensor, target: torch.Tensor, topk=(1,)) -> List[torch.Tensor]:
    """Computes the precision@k for the specified values of k."""
    maxk = max(topk)
    batch_size = target.size(0)

    _, pred = output.topk(maxk, 1, True, True)
    pred = pred.t()
    correct = pred.eq(target.view(1, -1).expand_as(pred))

    res = []
    for k in topk:
        correct_k = correct[:k].reshape(-1).float().sum(0, keepdim=True)
        res.append(correct_k.mul_(100.0 / batch_size))
    return res


def create_logger(log_dir: str) -> logging.Logger:
    os.makedirs(log_dir, exist_ok=True)
    log_file = os.path.join(log_dir, f"train_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log")

    logger = logging.getLogger("cifar10_project")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()

    fmt = logging.Formatter("%(asctime)s - %(levelname)s - %(message)s")
    fh = logging.FileHandler(log_file)
    fh.setFormatter(fmt)
    ch = logging.StreamHandler()
    ch.setFormatter(fmt)

    logger.addHandler(fh)
    logger.addHandler(ch)

    return logger


def save_checkpoint(
    state: Dict[str, Any],
    is_best: bool,
    checkpoint_dir: str,
    filename_best: str = "best.pth",
    filename_last: str = "last.pth",
) -> None:
    os.makedirs(checkpoint_dir, exist_ok=True)
    last_path = os.path.join(checkpoint_dir, filename_last)
    torch.save(state, last_path)
    if is_best:
        best_path = os.path.join(checkpoint_dir, filename_best)
        torch.save(state, best_path)


def plot_training_curves(
    history: Dict[str, List[float]],
    out_dir: str,
) -> None:
    os.makedirs(out_dir, exist_ok=True)

    # Loss
    plt.figure()
    plt.plot(history["train_loss"], label="Train Loss")
    plt.plot(history["val_loss"], label="Val Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.legend()
    plt.title("Training and Validation Loss")
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "loss_curve.png"))
    plt.close()

    # Accuracy
    plt.figure()
    plt.plot(history["train_acc"], label="Train Acc")
    plt.plot(history["val_acc"], label="Val Acc")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy (%)")
    plt.legend()
    plt.title("Training and Validation Accuracy")
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "accuracy_curve.png"))
    plt.close()

    # Learning rate
    if "lr" in history:
        plt.figure()
        plt.plot(history["lr"])
        plt.xlabel("Epoch")
        plt.ylabel("Learning Rate")
        plt.title("Learning Rate Schedule")
        plt.tight_layout()
        plt.savefig(os.path.join(out_dir, "lr_schedule.png"))
        plt.close()


def plot_confusion_matrix(
    cm: np.ndarray,
    class_names: List[str],
    out_path: str,
) -> None:
    plt.figure(figsize=(8, 8))
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=class_names)
    disp.plot(cmap="Blues", xticks_rotation=45, colorbar=True)
    plt.tight_layout()
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    plt.savefig(out_path)
    plt.close()


def plot_classwise_accuracy(
    class_acc: List[float],
    class_names: List[str],
    out_path: str,
) -> None:
    plt.figure(figsize=(10, 4))
    idx = np.arange(len(class_names))
    plt.bar(idx, class_acc)
    plt.xticks(idx, class_names, rotation=45)
    plt.ylabel("Accuracy (%)")
    plt.title("Per-class Accuracy")
    plt.tight_layout()
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    plt.savefig(out_path)
    plt.close()


def plot_misclassified_grid(
    images: np.ndarray,
    true_labels: List[str],
    pred_labels: List[str],
    out_path: str,
    n_cols: int = 4,
) -> None:
    n_images = len(images)
    n_rows = int(np.ceil(n_images / n_cols))
    plt.figure(figsize=(3 * n_cols, 3 * n_rows))
    for i in range(n_images):
        ax = plt.subplot(n_rows, n_cols, i + 1)
        img = images[i].transpose(1, 2, 0)  # CHW -> HWC
        img = np.clip(img, 0, 1)
        ax.imshow(img)
        ax.set_title(f"T: {true_labels[i]}\nP: {pred_labels[i]}")
        ax.axis("off")
    plt.tight_layout()
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    plt.savefig(out_path)
    plt.close()


def model_summary_and_flops(model: nn.Module, input_size: Tuple[int, int, int] = (3, 32, 32)) -> Tuple[str, float, float]:
    """Return a text summary plus FLOPs and parameter count (in millions)."""
    device = next(model.parameters()).device
    dummy = torch.randn(1, *input_size, device=device)
    flops, params = profile(model, inputs=(dummy,), verbose=False)
    n_params_m = params / 1e6
    flops_m = flops / 1e6

    summary = f"Model: {model.__class__.__name__}\nParams: {n_params_m:.2f}M\nFLOPs (1x{input_size[1]}x{input_size[2]}): {flops_m:.2f}M"
    return summary, flops_m, n_params_m

