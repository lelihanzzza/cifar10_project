## CIFAR-10 Transfer Learning Bench

End-to-end, **production-ready** CIFAR-10 training pipeline in PyTorch, aiming for **90%+ Top-1 accuracy** with strong augmentations, transfer learning, and rigorous evaluation.  
The repository is organized to be **easy to run for practitioners** and **flexible enough for research / ablation studies**.

### Quick Start (TL;DR)

1. **Create & activate venv (optional but recommended)**

   ```bash
   cd cifar10_project
   python -m venv .venv
   source .venv/bin/activate      # Linux/macOS
   .\.venv\Scripts\Activate.ps1   # Windows PowerShell
   ```

2. **Install dependencies**

   ```bash
   pip install -r requirements.txt
   ```

3. **Place the dataset**

   - Recommended: Kaggle-style CIFAR-10 under `dataset/cifar-10/` with:
     - `train.7z`, `test.7z`, `trainLabels.csv`
   - Alternatively: torchvision CIFAR-10 files under `dataset/` (the code auto-detects the format).

4. **Train + evaluate**

   ```bash
   python main.py
   ```

   - Metrics are saved to `outputs/metrics.json`
   - Plots & Grad-CAM visualizations go to `outputs/plots/`
   - Checkpoints (best / last) go to `outputs/checkpoints/`

### Project Overview

- **Dataset**: CIFAR-10 (50k train / 10k test, 10 classes, 32×32 RGB), expected under `dataset/` in standard torchvision format.
- **Models**:
  - `BaselineCNN`: handcrafted residual CNN with Conv–BatchNorm–ReLU blocks, adaptive pooling, and dropout.
  - `ResNet18Classifier`: ImageNet-pretrained ResNet-18 with a custom classification head and staged fine-tuning.
- **Training Strategy**:
  - Strong data augmentation: RandomCrop, RandomHorizontalFlip, ColorJitter, RandomRotation, Cutout.
  - Optional Mixup regularization.
  - Label smoothing cross-entropy.
  - AdamW optimizer with weight decay.
  - CosineAnnealingLR scheduler.
  - Mixed precision training (AMP), gradient clipping, early stopping, and checkpointing.
- **Evaluation & Analysis**:
  - Comprehensive metrics (Top-1/Top-5, precision, recall, F1, per-class accuracy).
  - Confusion matrix and class-wise accuracy plots.
  - Misclassified image grids and learning-curve visualizations.
  - Test-time augmentation (TTA) option.

### Repository Structure

```text
cifar10_project/
  dataset/                 # CIFAR-10 data (place torchvision-format dataset here)
  configs/
    config.yaml            # Main experiment configuration
  src/
    augmentations.py       # Data augmentation and normalization pipelines
    data.py                # Dataset, splits, and DataLoaders
    models.py              # Baseline CNN and ResNet-18 models
    train.py               # Training loop with AMP, Mixup, early stopping
    evaluate.py            # Evaluation metrics and plots
    utils.py               # Utilities: logging, plots, FLOPs, etc.
  notebooks/
    analysis.ipynb         # Jupyter notebook for exploratory analysis
  outputs/
    checkpoints/           # Saved model checkpoints (best + last)
    plots/                 # Training curves, confusion matrix, etc.
    logs/                  # Training logs
  requirements.txt
  main.py
  README.md
```

### Configuration System

All experimental hyperparameters and options are centralized in `configs/config.yaml`:

- **Data**:
  - `data_dir`, `batch_size`, `num_workers`, `pin_memory`, `val_ratio`.
  - Augmentation toggles and strengths (crop, flip, jitter, rotation, Cutout).
- **Model**:
  - `model_name`: `baseline_cnn` or `resnet18`.
  - `num_classes`, `dropout`, `pretrained`, `head_dropout`.
- **Training**:
  - `num_epochs`, `label_smoothing`, `use_mixup`, `mixup_alpha`.
  - `grad_clip`, `early_stopping_patience`.
  - Optimizer: `lr`, `weight_decay` (AdamW).
  - Scheduler: `type` (cosine), `eta_min`.
- **Fine-tuning**:
  - `freeze_backbone_epochs`: freeze ResNet-18 backbone for initial epochs, then unfreeze for full fine-tuning.
- **Evaluation**:
  - `use_tta`, `tta_runs` for test-time augmentation.
- **Logging & Outputs**:
  - Paths for checkpoints, plots, and logs.

This design enables **reproducible experimentation** simply by versioning configuration files.

### Model Architectures

- **BaselineCNN**:
  - Shallow-to-deep hierarchy: 3×3 convolutions, BatchNorm, ReLU.
  - Residual-style blocks with optional downsampling.
  - Progressive channel expansion (64 → 128 → 256).
  - AdaptiveAvgPool2d + MLP head with dropout.
  - Kaiming initialization for convolutional layers, carefully initialized linear layers.

- **ResNet18Classifier**:
  - Standard ResNet-18 backbone initialized from ImageNet weights.
  - Final fully connected layer replaced with a dropout + linear head for 10-way classification.
  - Staged fine-tuning controlled via `freeze_backbone_epochs`:
    - Phase 1: freeze backbone and train only the head (stabilizes optimization).
    - Phase 2: unfreeze backbone and fine-tune end-to-end with a low learning rate.

### Training Strategy

Training is orchestrated by `src/train.py` via a `Trainer` class:

- **Objective**: `nn.CrossEntropyLoss` with configurable `label_smoothing`.
- **Optimizer**: `torch.optim.AdamW` with configurable `lr` and `weight_decay`.
- **Scheduler**: `CosineAnnealingLR` with configurable `eta_min`.
- **Regularization**:
  - Mixup (`use_mixup`, `mixup_alpha`).
  - Cutout, color jitter, rotation, and cropping.
  - Dropout in both baseline and transfer models.
  - Weight decay.
- **Stability**:
  - Mixed precision training (`torch.cuda.amp`) for memory and speed.
  - Gradient clipping to avoid exploding gradients.
  - Early stopping with patience on validation accuracy.
- **Checkpointing**:
  - Best model (by validation accuracy) and last model are both persisted.

The training loop logs epoch-wise **train/val loss, train/val accuracy, and learning rate** for downstream analysis and plotting.

### Evaluation & Analysis

`src/evaluate.py` provides research-grade evaluation:

- **Metrics**:
  - Final **Top-1** and **Top-5** accuracy on the test set.
  - Per-class accuracy and macro-averaged **precision**, **recall**, and **F1-score**.
  - Full scikit-learn classification report.
- **Visual Diagnostics**:
  - Confusion matrix heatmap (saved to `outputs/plots/confusion_matrix.png`).
  - Class-wise accuracy bar plot.
  - Misclassified image grid (input vs. predicted labels).
  - Training curves for loss and accuracy and LR schedule.
- **Test-Time Augmentation (TTA)**:
  - Simple horizontal-flip TTA with configurable ensemble size.

Together, these components support **rigorous model comparison** and **error analysis** aligned with national-level research expectations.

### Reproducibility & Complexity

- **Reproducibility**:
  - Global seeding of Python, NumPy, and PyTorch RNGs.
  - Deterministic cuDNN settings by default.
  - All experimental hyperparameters stored in `config.yaml`.
- **Model Complexity**:
  - FLOPs and parameter counts are automatically computed via `thop` in `src/utils.py`.
  - Summary is logged and printed at the beginning of training.

### How to Run

1. **Install Dependencies**

   ```bash
   cd cifar10_project
   pip install -r requirements.txt
   ```

2. **Prepare Dataset**

   - Place CIFAR-10 data under `cifar10_project/dataset/` in torchvision format.
   - Alternatively, run a small script once with `download=True` and then move/copy the files.

3. **Configure Experiment**

   - Edit `configs/config.yaml` to choose:
     - `model_name`: `baseline_cnn` (from scratch) or `resnet18` (transfer learning).
     - Training hyperparameters and augmentation settings.

4. **Train and Evaluate**

   ```bash
   python main.py
   ```

   - Check `outputs/logs/` for training logs.
   - Check `outputs/checkpoints/` for `best.pth` and `last.pth`.
   - Check `outputs/plots/` for training curves, confusion matrix, and diagnostics.

### Expected Accuracy

With the default configuration (`resnet18`, strong augmentations, Mixup, label smoothing, cosine annealing, and AdamW), the model is designed to **reach or exceed 90% Top-1 accuracy on CIFAR-10**, assuming:

- Standard training protocol (200 epochs).
- Proper GPU hardware or sufficient CPU time.
- Correct placement of CIFAR-10 data and dependencies installed.

The baseline CNN serves as a **strong non-transfer baseline**, typically achieving competitive accuracy while being computationally lighter.

### Extensibility

The codebase is intentionally modular:

- Add new architectures in `src/models.py` and register them in `build_model`.
- Introduce new schedulers or optimizers via the config and `src/train.py`.
- Extend augmentations in `src/augmentations.py`.
- Use `notebooks/analysis.ipynb` for experiment-level analysis and reporting.

This makes the repository suitable not just as a baseline, but as a **starting point for experimental research** on small-scale image classification, regularization techniques, and transfer learning strategies.

