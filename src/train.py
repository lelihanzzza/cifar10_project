from __future__ import annotations

from typing import Dict, List, Tuple

import torch
import torch.nn as nn
import torch.optim as optim
from torch.cuda.amp import GradScaler, autocast
from torch.utils.data import DataLoader

from .utils import AverageMeter, accuracy, save_checkpoint


def mixup_data(x, y, alpha: float = 1.0, device: torch.device = None):
    """Compute the mixup data. Return mixed inputs, pairs of targets, and lambda."""
    if alpha <= 0.0:
        return x, y, None
    if device is None:
        device = x.device
    lam = torch.distributions.Beta(alpha, alpha).sample().item()
    batch_size = x.size(0)
    index = torch.randperm(batch_size).to(device)

    mixed_x = lam * x + (1 - lam) * x[index, :]
    y_a, y_b = y, y[index]
    return mixed_x, y_a, y_b, lam


def mixup_criterion(criterion, pred, y_a, y_b, lam):
    return lam * criterion(pred, y_a) + (1 - lam) * criterion(pred, y_b)


class Trainer:
    def __init__(
        self,
        model: nn.Module,
        device: torch.device,
        train_loader: DataLoader,
        val_loader: DataLoader,
        cfg: Dict,
        logger,
    ):
        self.model = model
        self.device = device
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.cfg = cfg
        self.logger = logger

        train_cfg = cfg.get("train", {})
        self.epochs = train_cfg.get("num_epochs", 200)
        self.clip_grad = train_cfg.get("grad_clip", 1.0)
        self.patience = train_cfg.get("early_stopping_patience", 20)
        self.use_mixup = train_cfg.get("use_mixup", False)
        self.mixup_alpha = train_cfg.get("mixup_alpha", 1.0)

        model_cfg = cfg.get("model", {})
        self.model_name = model_cfg.get("model_name", "baseline_cnn")

        # Loss with label smoothing
        label_smoothing = train_cfg.get("label_smoothing", 0.0)
        self.criterion = nn.CrossEntropyLoss(label_smoothing=label_smoothing).to(device)

        # Optimizer
        optim_cfg = train_cfg.get("optimizer", {})
        lr = optim_cfg.get("lr", 1e-3)
        weight_decay = optim_cfg.get("weight_decay", 5e-4)
        self.optimizer = optim.AdamW(
            self.model.parameters(),
            lr=lr,
            weight_decay=weight_decay,
        )

        # LR scheduler
        sched_cfg = train_cfg.get("scheduler", {})
        sched_type = sched_cfg.get("type", "cosine")
        if sched_type == "cosine":
            self.scheduler = optim.lr_scheduler.CosineAnnealingLR(
                self.optimizer,
                T_max=self.epochs,
                eta_min=sched_cfg.get("eta_min", 1e-5),
            )
        else:
            self.scheduler = None

        self.scaler = GradScaler(enabled=torch.cuda.is_available())
        self.best_val_acc = 0.0
        self.no_improve_epochs = 0

        self.history = {
            "train_loss": [],
            "val_loss": [],
            "train_acc": [],
            "val_acc": [],
            "lr": [],
        }

    def _freeze_backbone(self):
        if "resnet18" in self.model_name:
            self.logger.info("Freezing ResNet18 backbone for initial epochs.")
            for param in self.model.backbone.parameters():
                param.requires_grad = False

    def _unfreeze_backbone(self):
        if "resnet18" in self.model_name:
            self.logger.info("Unfreezing ResNet18 backbone for fine-tuning.")
            for param in self.model.backbone.parameters():
                param.requires_grad = True

    def train(self, checkpoint_dir: str) -> Dict[str, List[float]]:
        # Optional staged fine-tuning
        finetune_cfg = self.cfg.get("finetune", {})
        freeze_epochs = finetune_cfg.get("freeze_backbone_epochs", 0)
        if freeze_epochs > 0:
            self._freeze_backbone()

        for epoch in range(1, self.epochs + 1):
            if freeze_epochs > 0 and epoch == freeze_epochs + 1:
                self._unfreeze_backbone()

            train_loss, train_acc = self._train_one_epoch(epoch)
            val_loss, val_acc = self._validate(epoch)

            if self.scheduler is not None:
                self.scheduler.step()
                current_lr = self.scheduler.get_last_lr()[0]
            else:
                current_lr = self.optimizer.param_groups[0]["lr"]

            self.history["train_loss"].append(train_loss)
            self.history["val_loss"].append(val_loss)
            self.history["train_acc"].append(train_acc)
            self.history["val_acc"].append(val_acc)
            self.history["lr"].append(current_lr)

            self.logger.info(
                f"Epoch [{epoch}/{self.epochs}] "
                f"Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.2f} | "
                f"Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.2f} | LR: {current_lr:.6f}"
            )

            # Checkpointing and early stopping
            is_best = val_acc > self.best_val_acc
            if is_best:
                self.best_val_acc = val_acc
                self.no_improve_epochs = 0
            else:
                self.no_improve_epochs += 1

            save_checkpoint(
                {
                    "epoch": epoch,
                    "state_dict": self.model.state_dict(),
                    "optimizer": self.optimizer.state_dict(),
                    "best_val_acc": self.best_val_acc,
                },
                is_best=is_best,
                checkpoint_dir=checkpoint_dir,
            )

            if self.no_improve_epochs >= self.patience:
                self.logger.info(
                    f"Early stopping triggered after {self.no_improve_epochs} epochs without improvement."
                )
                break

        return self.history

    def _train_one_epoch(self, epoch: int) -> Tuple[float, float]:
        self.model.train()
        loss_meter = AverageMeter("TrainLoss")
        acc_meter = AverageMeter("TrainAcc")

        for i, (images, targets) in enumerate(self.train_loader):
            images = images.to(self.device, non_blocking=True)
            targets = targets.to(self.device, non_blocking=True)

            self.optimizer.zero_grad(set_to_none=True)

            if self.use_mixup:
                images, targets_a, targets_b, lam = mixup_data(
                    images, targets, alpha=self.mixup_alpha, device=self.device
                )

            with autocast(enabled=torch.cuda.is_available()):
                outputs = self.model(images)
                if self.use_mixup:
                    loss = mixup_criterion(self.criterion, outputs, targets_a, targets_b, lam)
                else:
                    loss = self.criterion(outputs, targets)

            self.scaler.scale(loss).backward()

            if self.clip_grad is not None and self.clip_grad > 0:
                self.scaler.unscale_(self.optimizer)
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.clip_grad)

            self.scaler.step(self.optimizer)
            self.scaler.update()

            prec1 = accuracy(outputs.detach(), targets, topk=(1,))[0].item()
            loss_meter.update(loss.item(), images.size(0))
            acc_meter.update(prec1, images.size(0))

        return loss_meter.avg, acc_meter.avg

    def _validate(self, epoch: int) -> Tuple[float, float]:
        self.model.eval()
        loss_meter = AverageMeter("ValLoss")
        acc_meter = AverageMeter("ValAcc")

        with torch.no_grad():
            for images, targets in self.val_loader:
                images = images.to(self.device, non_blocking=True)
                targets = targets.to(self.device, non_blocking=True)

                with autocast(enabled=torch.cuda.is_available()):
                    outputs = self.model(images)
                    loss = self.criterion(outputs, targets)

                prec1 = accuracy(outputs, targets, topk=(1,))[0].item()
                loss_meter.update(loss.item(), images.size(0))
                acc_meter.update(prec1, images.size(0))

        return loss_meter.avg, acc_meter.avg

