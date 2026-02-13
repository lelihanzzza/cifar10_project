from __future__ import annotations

import json
import os
from typing import Any, Dict

import torch
import yaml

from src.data import create_dataloaders
from src.evaluate import evaluate_model
from src.gradcam import generate_gradcam_visualizations
from src.models import build_model
from src.train import Trainer
from src.utils import (
    create_logger,
    get_device,
    model_summary_and_flops,
    plot_training_curves,
    set_seed,
)


def load_config(path: str) -> Dict[str, Any]:
    with open(path, "r") as f:
        return yaml.safe_load(f)


def main():
    cfg_path = os.path.join("configs", "config.yaml")
    cfg = load_config(cfg_path)

    seed = cfg.get("seed", 42)
    set_seed(seed)

    logging_cfg = cfg.get("logging", {})
    output_root = logging_cfg.get("output_dir", "./outputs")
    checkpoints_dir = logging_cfg.get("checkpoints_dir", os.path.join(output_root, "checkpoints"))
    plots_dir = logging_cfg.get("plots_dir", os.path.join(output_root, "plots"))
    logs_dir = logging_cfg.get("logs_dir", os.path.join(output_root, "logs"))

    os.makedirs(output_root, exist_ok=True)
    os.makedirs(checkpoints_dir, exist_ok=True)
    os.makedirs(plots_dir, exist_ok=True)
    os.makedirs(logs_dir, exist_ok=True)

    logger = create_logger(logs_dir)
    logger.info("Loaded configuration.")

    device = get_device()
    logger.info(f"Using device: {device}")

    # Data
    dataloaders = create_dataloaders(cfg)
    class_names = dataloaders.classes

    # Model
    model, model_name = build_model(cfg)
    model.to(device)

    summary_str, flops_m, params_m = model_summary_and_flops(model)
    logger.info("Model summary and complexity:\n" + summary_str)

    # Training
    trainer = Trainer(
        model=model,
        device=device,
        train_loader=dataloaders.train,
        val_loader=dataloaders.val,
        cfg=cfg,
        logger=logger,
    )

    logger.info("Starting training.")
    history = trainer.train(checkpoint_dir=checkpoints_dir)
    plot_training_curves(history, plots_dir)

    # Load best checkpoint for evaluation
    best_ckpt_path = os.path.join(checkpoints_dir, "best.pth")
    if os.path.exists(best_ckpt_path):
        logger.info(f"Loading best checkpoint from {best_ckpt_path}")
        ckpt = torch.load(best_ckpt_path, map_location=device)
        model.load_state_dict(ckpt["state_dict"])
    else:
        logger.warning("Best checkpoint not found, using last epoch weights.")

    # Evaluation
    eval_cfg = cfg.get("eval", {})
    use_tta = eval_cfg.get("use_tta", False)
    tta_runs = eval_cfg.get("tta_runs", 8)

    logger.info("Evaluating on test set.")
    metrics = evaluate_model(
        model=model,
        device=device,
        test_loader=dataloaders.test,
        class_names=class_names,
        out_dir_plots=plots_dir,
        tta=use_tta,
        tta_runs=tta_runs,
    )

    # Save metrics
    metrics_path = os.path.join(output_root, "metrics.json")
    with open(metrics_path, "w") as f:
        json.dump(metrics, f, indent=2)

    logger.info("Final evaluation metrics:")
    logger.info(
        f"Top-1 Acc: {metrics['top1_acc']:.2f} | "
        f"Top-5 Acc: {metrics['top5_acc']:.2f} | "
        f"Precision: {metrics['precision']:.4f} | "
        f"Recall: {metrics['recall']:.4f} | "
        f"F1: {metrics['f1']:.4f}"
    )
    logger.info("Per-class accuracies: " + ", ".join(f"{a:.2f}" for a in metrics["class_accuracy"]))
    logger.info("Classification report:\n" + metrics["classification_report"])

    # Optional Grad-CAM visualization
    analysis_cfg = cfg.get("analysis", {})
    if analysis_cfg.get("enable_gradcam", False):
        num_imgs = analysis_cfg.get("gradcam_num_images", 8)
        gradcam_dir = os.path.join(plots_dir, "gradcam")
        logger.info(f"Generating Grad-CAM visualizations for {num_imgs} images.")
        generate_gradcam_visualizations(
            model=model,
            device=device,
            dataloader=dataloaders.test,
            class_names=class_names,
            out_dir=gradcam_dir,
            num_images=num_imgs,
        )
        logger.info(f"Grad-CAM grid saved under {gradcam_dir}.")

    print("======== CIFAR-10 Final Metrics ========")
    print(f"Model: {model_name}")
    print(f"Params: {params_m:.2f}M, FLOPs: {flops_m:.2f}M")
    print(f"Top-1 Accuracy: {metrics['top1_acc']:.2f}%")
    print(f"Top-5 Accuracy: {metrics['top5_acc']:.2f}%")
    print(f"Precision: {metrics['precision']:.4f}")
    print(f"Recall: {metrics['recall']:.4f}")
    print(f"F1-score: {metrics['f1']:.4f}")


if __name__ == "__main__":
    main()

