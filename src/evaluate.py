from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)
from torch.cuda.amp import autocast
from torch.utils.data import DataLoader

from .utils import (
    accuracy,
    plot_classwise_accuracy,
    plot_confusion_matrix,
    plot_misclassified_grid,
)


def evaluate_model(
    model: nn.Module,
    device: torch.device,
    test_loader: DataLoader,
    class_names: List[str],
    out_dir_plots: str,
    tta: bool = False,
    tta_runs: int = 8,
) -> Dict:
    model.eval()

    all_preds: List[int] = []
    all_targets: List[int] = []
    all_probs: List[np.ndarray] = []

    mis_images: List[np.ndarray] = []
    mis_true: List[str] = []
    mis_pred: List[str] = []

    with torch.no_grad():
        for images, targets in test_loader:
            images = images.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)

            if not tta:
                with autocast(enabled=torch.cuda.is_available()):
                    outputs = model(images)
            else:
                # Simple TTA: horizontal flip ensemble
                logits_sum = 0
                for _ in range(tta_runs):
                    imgs_aug = images
                    if _ % 2 == 1:
                        imgs_aug = torch.flip(images, dims=[3])
                    with autocast(enabled=torch.cuda.is_available()):
                        logits_sum = logits_sum + model(imgs_aug)
                outputs = logits_sum / float(tta_runs)

            probs = torch.softmax(outputs, dim=1)
            conf, preds = probs.max(dim=1)

            all_preds.extend(preds.cpu().tolist())
            all_targets.extend(targets.cpu().tolist())
            all_probs.extend(probs.cpu().numpy())

            # Track misclassified examples (up to some limit)
            mis_mask = preds != targets
            if mis_mask.any():
                mis_idx = mis_mask.nonzero(as_tuple=False).squeeze(1)
                for idx in mis_idx:
                    if len(mis_images) >= 16:
                        break
                    img = images[idx].detach().cpu().numpy()
                    t = targets[idx].item()
                    p = preds[idx].item()
                    mis_images.append(img)
                    mis_true.append(class_names[t])
                    mis_pred.append(class_names[p])

    y_true = np.array(all_targets)
    y_pred = np.array(all_preds)
    probs = np.stack(all_probs, axis=0)

    cm = confusion_matrix(y_true, y_pred)
    cm_path = f"{out_dir_plots}/confusion_matrix.png"
    plot_confusion_matrix(cm, class_names, cm_path)

    # Per-class accuracy
    class_acc = []
    for i in range(len(class_names)):
        mask = y_true == i
        correct = (y_pred[mask] == i).sum()
        total = mask.sum()
        acc = 100.0 * correct / max(total, 1)
        class_acc.append(acc)
    class_acc_path = f"{out_dir_plots}/classwise_accuracy.png"
    plot_classwise_accuracy(class_acc, class_names, class_acc_path)

    # Misclassified images grid
    if len(mis_images) > 0:
        mis_path = f"{out_dir_plots}/misclassified_grid.png"
        plot_misclassified_grid(
            images=np.stack(mis_images, axis=0),
            true_labels=mis_true,
            pred_labels=mis_pred,
            out_path=mis_path,
        )

    # Metrics
    top1, top5 = _compute_topk(probs, y_true, ks=(1, 5))
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average="macro", zero_division=0
    )
    report = classification_report(y_true, y_pred, target_names=class_names, zero_division=0)

    metrics = {
        "top1_acc": float(top1),
        "top5_acc": float(top5),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "classification_report": report,
        "class_accuracy": class_acc,
        "confusion_matrix": cm.tolist(),
    }

    return metrics


def _compute_topk(
    probs: np.ndarray,
    targets: np.ndarray,
    ks=(1, 5),
) -> Tuple[float, float]:
    topk_vals = []
    for k in ks:
        topk_pred = np.argsort(-probs, axis=1)[:, :k]
        match = (topk_pred == targets[:, None]).any(axis=1)
        topk_vals.append(100.0 * match.mean())
    return tuple(topk_vals)

