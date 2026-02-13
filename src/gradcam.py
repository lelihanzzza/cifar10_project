from __future__ import annotations

import os
from typing import List, Tuple

import matplotlib.cm as cm
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from .augmentations import CIFAR10_MEAN, CIFAR10_STD


def _get_target_layer(model: nn.Module) -> nn.Module:
    """Heuristic to select the last convolutional block for Grad-CAM."""
    # ResNet18 backbone
    if hasattr(model, "backbone") and hasattr(model.backbone, "layer4"):
        return model.backbone.layer4[-1]
    # Baseline CNN: use last residual block
    if hasattr(model, "layer3"):
        return model.layer3
    # Fallback: search last Conv2d
    last_conv = None
    for m in model.modules():
        if isinstance(m, nn.Conv2d):
            last_conv = m
    if last_conv is None:
        raise RuntimeError("No Conv2d layer found for Grad-CAM.")
    return last_conv


def _denormalize(img: torch.Tensor) -> np.ndarray:
    """Convert normalized CHW tensor back to [0,1] HWC numpy."""
    mean = torch.tensor(CIFAR10_MEAN, device=img.device).view(3, 1, 1)
    std = torch.tensor(CIFAR10_STD, device=img.device).view(3, 1, 1)
    img = img * std + mean
    img = img.clamp(0.0, 1.0)
    np_img = img.detach().cpu().numpy()
    return np.transpose(np_img, (1, 2, 0))  # HWC


def _compute_gradcam(
    activations: torch.Tensor,
    gradients: torch.Tensor,
) -> np.ndarray:
    """Compute Grad-CAM heatmap from activations and gradients."""
    # activations: [C, H, W], gradients: [C, H, W]
    weights = gradients.mean(dim=(1, 2), keepdim=True)  # [C,1,1]
    cam = (weights * activations).sum(dim=0)  # [H,W]
    cam = torch.relu(cam)
    if cam.max() > 0:
        cam = cam / cam.max()
    return cam.detach().cpu().numpy()


def generate_gradcam_visualizations(
    model: nn.Module,
    device: torch.device,
    dataloader: DataLoader,
    class_names: List[str],
    out_dir: str,
    num_images: int = 8,
) -> None:
    """Generate Grad-CAM overlays for a subset of test images."""
    os.makedirs(out_dir, exist_ok=True)

    target_layer = _get_target_layer(model)
    model.eval()

    # Hooks containers
    activations = []
    gradients = []

    def forward_hook(module, inp, out):
        activations.append(out.detach())

    def backward_hook(module, grad_in, grad_out):
        gradients.append(grad_out[0].detach())

    handle_fwd = target_layer.register_forward_hook(forward_hook)
    handle_bwd = target_layer.register_full_backward_hook(backward_hook)

    collected = 0
    figs: List[plt.Figure] = []

    try:
        for images, targets in dataloader:
            images = images.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)

            batch_size = images.size(0)
            for i in range(batch_size):
                if collected >= num_images:
                    break

                img = images[i : i + 1]  # [1,3,32,32]
                label = targets[i].item()

                activations.clear()
                gradients.clear()

                # Forward
                logits = model(img)
                probs = torch.softmax(logits, dim=1)
                pred = probs.argmax(dim=1).item()

                # Backward for predicted class
                score = logits[0, pred]
                model.zero_grad(set_to_none=True)
                score.backward(retain_graph=False)

                if not activations or not gradients:
                    continue

                act = activations[-1].squeeze(0)  # [C,H,W]
                grad = gradients[-1].squeeze(0)  # [C,H,W]
                cam = _compute_gradcam(act, grad)  # [H,W]

                # Resize CAM to input spatial size
                cam = np.maximum(cam, 0)
                cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
                cam = np.uint8(255 * cam)
                cam = np.stack([cam] * 3, axis=-1)  # HWC

                # Original image (denormalized)
                orig = _denormalize(images[i])

                heatmap = cm.jet(cam[..., 0] / 255.0)[..., :3]  # HWC
                overlay = 0.4 * heatmap + 0.6 * orig
                overlay = np.clip(overlay, 0, 1)

                fig = plt.figure(figsize=(4, 4))
                plt.imshow(overlay)
                plt.title(f"T: {class_names[label]}, P: {class_names[pred]}")
                plt.axis("off")
                figs.append(fig)

                collected += 1

            if collected >= num_images:
                break

        # Save grid
        if figs:
            n_cols = min(4, len(figs))
            n_rows = int(np.ceil(len(figs) / n_cols))
            grid_fig = plt.figure(figsize=(4 * n_cols, 4 * n_rows))
            for idx, fig in enumerate(figs):
                ax = grid_fig.add_subplot(n_rows, n_cols, idx + 1)
                # Draw image from fig onto new axes
                for child_ax in fig.axes:
                    for artist in child_ax.get_children():
                        if isinstance(artist, plt.AxesImage):
                            ax.imshow(artist.get_array())
                ax.set_title(fig.axes[0].get_title())
                ax.axis("off")
                plt.close(fig)

            out_path = os.path.join(out_dir, "gradcam_grid.png")
            grid_fig.tight_layout()
            grid_fig.savefig(out_path)
            plt.close(grid_fig)

    finally:
        handle_fwd.remove()
        handle_bwd.remove()

