"""
Fine-tuning for Disease Prediction Tasks.

Supports:
- Arrhythmia detection (5-class ECG)
- Atrial fibrillation detection (binary ECG)
- Heart failure prediction (3-class ECG+PPG)
- Sleep apnea detection (3-class PPG)
- HRV regression (continuous targets)

Training features:
- Progressive unfreezing
- Label smoothing
- Mixup / CutMix
- Early stopping
- Class-balanced loss
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Optional, Dict, List
import time

import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models.foundation_model import BioSignalFoundationModel
from data.augmentation import BatchAugmentation


class FocalLoss(nn.Module):
    """Focal Loss for handling class imbalance."""

    def __init__(self, alpha=None, gamma=2.0, label_smoothing=0.0):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.label_smoothing = label_smoothing

    def forward(self, logits, targets):
        ce_loss = F.cross_entropy(
            logits, targets,
            weight=self.alpha,
            label_smoothing=self.label_smoothing,
            reduction="none",
        )
        pt = torch.exp(-ce_loss)
        focal_loss = ((1 - pt) ** self.gamma) * ce_loss
        return focal_loss.mean()


class FineTuner:
    """
    Fine-tuning manager for disease prediction tasks.
    """

    def __init__(
        self,
        model: BioSignalFoundationModel,
        task_name: str,
        n_classes: int,
        config,
        device: str = "cpu",
    ):
        self.task_name = task_name
        self.config = config
        self.device = device
        self.n_classes = n_classes

        # Set task head FIRST, then move entire model to device
        model.set_task(task_name, n_classes=n_classes)
        self.model = model.to(device)

        # Plain CrossEntropyLoss — 불균형 보정은 안 함
        # 이중 보정(sampler + weight)이 collapse 원인이므로 둘 다 제거
        self.criterion = nn.CrossEntropyLoss(
            label_smoothing=config.label_smoothing,
        )

        # Optimizer (different LR for backbone and head)
        backbone_params = list(model.patch_embed.parameters()) + list(model.encoder.parameters())
        head_params = list(model.task_head.parameters())

        self.optimizer = torch.optim.AdamW([
            {"params": backbone_params, "lr": config.learning_rate * 0.1},
            {"params": head_params, "lr": config.learning_rate},
        ], weight_decay=config.weight_decay)

        self.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer, T_max=config.max_epochs, eta_min=1e-7,
        )

        # Training state
        self.best_val_acc = 0.0
        self.patience_counter = 0
        self.train_history: List[Dict] = []
        self.val_history: List[Dict] = []

    def train_epoch(self, dataloader, epoch: int, use_mixup: bool = True) -> dict:
        """Train for one epoch with GPU optimization."""
        self.model.train()

        # Progressive unfreezing
        if epoch < self.config.freeze_backbone_epochs:
            self.model.freeze_backbone()
        else:
            self.model.unfreeze_backbone()

        total_loss = 0
        correct = 0
        total = 0

        # AMP 설정
        use_amp = (self.device != "cpu" and torch.cuda.is_available())
        scaler = torch.cuda.amp.GradScaler() if use_amp else None

        for batch in dataloader:
            signals = batch["signal"].to(self.device, non_blocking=True)
            labels = batch["label"].to(self.device, non_blocking=True)
            

            # Batch-level augmentation (Mixup)
            use_mix = use_mixup and np.random.random() < 0.5
            if use_mix:
                signals, labels_a, labels_b, lam = BatchAugmentation.batch_mixup(
                    signals, labels, alpha=0.4,
                )

            self.optimizer.zero_grad()

            if use_amp:
                with torch.cuda.amp.autocast():
                    logits = self.model.forward_finetune(signals)
                    if use_mix:
                        loss = lam * self.criterion(logits, labels_a) + (1 - lam) * self.criterion(logits, labels_b)
                    else:
                        loss = self.criterion(logits, labels)
                scaler.scale(loss).backward()
                scaler.unscale_(self.optimizer)
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                scaler.step(self.optimizer)
                scaler.update()
            else:
                logits = self.model.forward_finetune(signals)
                if use_mix:
                    loss = lam * self.criterion(logits, labels_a) + (1 - lam) * self.criterion(logits, labels_b)
                else:
                    loss = self.criterion(logits, labels)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                self.optimizer.step()

            total_loss += loss.item()
            preds = logits.argmax(dim=1)
            if not use_mix:
                correct += (preds == labels).sum().item()
                total += labels.size(0)

        acc = correct / max(total, 1)
        return {
            "loss": total_loss / max(len(dataloader), 1),
            "accuracy": acc,
        }

    @torch.no_grad()
    def evaluate(self, dataloader) -> dict:
        """Evaluate on validation/test set."""
        self.model.eval()

        if len(dataloader) == 0:
            return {
                "loss": 0.0, "accuracy": 0.0, "per_class_accuracy": {},
                "predictions": np.array([]), "labels": np.array([]),
                "probabilities": np.array([]),
                "macro_precision": 0.0, "macro_recall": 0.0, "macro_f1": 0.0,
                "per_class_f1": np.zeros(self.n_classes), "auroc": 0.0, "ap": 0.0,
            }

        total_loss = 0
        all_preds = []
        all_labels = []
        all_probs = []

        for batch in dataloader:
            signals = batch["signal"].to(self.device, non_blocking=True)
            labels = batch["label"].to(self.device, non_blocking=True)
            

            logits = self.model.forward_finetune(signals)
            loss = self.criterion(logits, labels)

            total_loss += loss.item()
            probs = F.softmax(logits, dim=-1)
            preds = logits.argmax(dim=1)

            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
            all_probs.extend(probs.cpu().numpy())

        all_preds = np.array(all_preds)
        all_labels = np.array(all_labels)
        all_probs = np.array(all_probs)

        accuracy = (all_preds == all_labels).mean()

        # Per-class metrics
        per_class_acc = {}
        for c in range(self.n_classes):
            mask = all_labels == c
            if mask.sum() > 0:
                per_class_acc[c] = (all_preds[mask] == c).mean()

        # Compute F1, Precision, Recall
        metrics = self._compute_metrics(all_preds, all_labels, all_probs)

        return {
            "loss": total_loss / max(len(dataloader), 1),
            "accuracy": accuracy,
            "per_class_accuracy": per_class_acc,
            "predictions": all_preds,
            "labels": all_labels,
            "probabilities": all_probs,
            **metrics,
        }

    def _compute_metrics(self, preds, labels, probs) -> dict:
        """Compute precision, recall, F1, specificity (macro-averaged)."""
        n_classes = self.n_classes
        precision = np.zeros(n_classes)
        recall = np.zeros(n_classes)
        specificity = np.zeros(n_classes)
        f1 = np.zeros(n_classes)

        for c in range(n_classes):
            tp = ((preds == c) & (labels == c)).sum()
            fp = ((preds == c) & (labels != c)).sum()
            fn = ((preds != c) & (labels == c)).sum()
            tn = ((preds != c) & (labels != c)).sum()

            precision[c] = tp / max(tp + fp, 1)
            recall[c] = tp / max(tp + fn, 1)         # = Sensitivity
            specificity[c] = tn / max(tn + fp, 1)
            if precision[c] + recall[c] > 0:
                f1[c] = 2 * precision[c] * recall[c] / (precision[c] + recall[c])

        # AUROC and AP (one-vs-rest)
        auroc = self._compute_auroc(labels, probs)
        ap = self._compute_ap(labels, probs)

        return {
            "macro_precision": precision.mean(),
            "macro_recall": recall.mean(),
            "macro_specificity": specificity.mean(),
            "macro_f1": f1.mean(),
            "per_class_precision": precision,
            "per_class_recall": recall,
            "per_class_specificity": specificity,
            "per_class_f1": f1,
            "auroc": auroc,
            "ap": ap,
        }

    @staticmethod
    def _compute_auroc(labels, probs) -> float:
        """AUROC (one-vs-rest, macro-averaged)."""
        try:
            n_classes = probs.shape[1]
            aurocs = []
            for c in range(n_classes):
                binary_labels = (labels == c).astype(int)
                scores = probs[:, c]
                sorted_idx = np.argsort(-scores)
                sorted_labels = binary_labels[sorted_idx]
                n_pos = sorted_labels.sum()
                n_neg = len(sorted_labels) - n_pos
                if n_pos == 0 or n_neg == 0:
                    aurocs.append(0.5)
                    continue
                tpr = np.cumsum(sorted_labels) / n_pos
                fpr = np.cumsum(1 - sorted_labels) / n_neg
                auroc = np.trapz(tpr, fpr)
                aurocs.append(auroc)
            return np.mean(aurocs)
        except Exception:
            return 0.0

    @staticmethod
    def _compute_ap(labels, probs) -> float:
        """Average Precision (one-vs-rest, macro-averaged)."""
        try:
            n_classes = probs.shape[1]
            aps = []
            for c in range(n_classes):
                binary_labels = (labels == c).astype(int)
                scores = probs[:, c]
                sorted_idx = np.argsort(-scores)
                sorted_labels = binary_labels[sorted_idx]
                n_pos = sorted_labels.sum()
                if n_pos == 0:
                    aps.append(0.0)
                    continue
                # Precision at each recall point
                tp_cumsum = np.cumsum(sorted_labels)
                precision_at_k = tp_cumsum / np.arange(1, len(sorted_labels) + 1)
                # AP = sum of precision at each positive * is_positive / n_pos
                ap = (precision_at_k * sorted_labels).sum() / n_pos
                aps.append(ap)
            return np.mean(aps)
        except Exception:
            return 0.0

    def train(
        self,
        train_loader,
        val_loader,
        n_epochs: Optional[int] = None,
    ) -> Dict[str, list]:
        """
        Full fine-tuning loop with early stopping.
        """
        n_epochs = n_epochs or self.config.max_epochs
        print(f"\n{'='*60}")
        print(f"Fine-tuning for task: {self.task_name}")
        print(f"  Classes: {self.n_classes}")
        print(f"  Epochs: {n_epochs}")
        print(f"  Freeze backbone for first {self.config.freeze_backbone_epochs} epochs")
        print(f"{'='*60}\n")

        for epoch in range(n_epochs):
            start = time.time()

            # Train
            train_metrics = self.train_epoch(train_loader, epoch)
            self.train_history.append(train_metrics)

            # Validate
            val_metrics = self.evaluate(val_loader)
            self.val_history.append(val_metrics)

            self.scheduler.step()
            elapsed = time.time() - start

            # Early stopping
            if val_metrics["accuracy"] > self.best_val_acc:
                self.best_val_acc = val_metrics["accuracy"]
                self.patience_counter = 0
                self.save_checkpoint(f"best_{self.task_name}.pt")
            else:
                self.patience_counter += 1

            # Log
            if (epoch + 1) % max(1, n_epochs // 10) == 0 or epoch == 0:
                backbone_status = "frozen" if epoch < self.config.freeze_backbone_epochs else "unfrozen"
                print(
                    f"Epoch [{epoch+1}/{n_epochs}] ({backbone_status}) "
                    f"Train Loss: {train_metrics['loss']:.4f} Acc: {train_metrics['accuracy']:.4f} | "
                    f"Val Loss: {val_metrics['loss']:.4f} Acc: {val_metrics['accuracy']:.4f} "
                    f"F1: {val_metrics['macro_f1']:.4f} AUROC: {val_metrics['auroc']:.4f} "
                    f"AP: {val_metrics['ap']:.4f} "
                    f"({elapsed:.1f}s)"
                )

            if self.patience_counter >= self.config.early_stopping_patience:
                print(f"\nEarly stopping at epoch {epoch+1}")
                break

        print(f"\nBest validation accuracy: {self.best_val_acc:.4f}")
        return {
            "train": self.train_history,
            "val": self.val_history,
        }

    def save_checkpoint(self, path: str):
        torch.save({
            "model_state_dict": self.model.state_dict(),
            "task_name": self.task_name,
            "best_val_acc": self.best_val_acc,
        }, path)

    def load_checkpoint(self, path: str):
        checkpoint = torch.load(path, map_location=self.device)
        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.best_val_acc = checkpoint.get("best_val_acc", 0.0)