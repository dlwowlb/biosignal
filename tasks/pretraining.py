"""
Self-Supervised Pre-training for BioSignal Foundation Model.

Two pre-training objectives:
1. Masked Signal Modeling (MSM) - reconstruct masked signal patches
2. Temporal Contrastive Learning - align augmented views of same signal

Inspired by MAE (He et al., 2022) and TS2Vec for time series.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.amp import autocast, GradScaler
import numpy as np
from typing import Optional
import time
from tqdm import tqdm

import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models.foundation_model import BioSignalFoundationModel
from data.augmentation import SignalAugmentation, GPUAugmentation


class NTXentLoss(nn.Module):
    """Normalized Temperature-scaled Cross Entropy Loss for contrastive learning."""

    def __init__(self, temperature: float = 0.07):
        super().__init__()
        self.temperature = temperature

    def forward(self, z1: torch.Tensor, z2: torch.Tensor) -> torch.Tensor:
        """
        Args:
            z1, z2: (B, D) normalized projection vectors from two views
        Returns:
            contrastive loss
        """
        B = z1.size(0)
        z = torch.cat([z1, z2], dim=0)  # (2B, D)
        sim = torch.mm(z, z.t()) / self.temperature  # (2B, 2B)

        # Create positive pair mask
        sim_ij = torch.diag(sim, B)
        sim_ji = torch.diag(sim, -B)
        positives = torch.cat([sim_ij, sim_ji], dim=0)  # (2B,)

        # Mask out self-similarity
        mask = ~torch.eye(2 * B, dtype=torch.bool, device=z.device)
        negatives = sim[mask].reshape(2 * B, -1)  # (2B, 2B-1)

        logits = torch.cat([positives.unsqueeze(1), negatives], dim=1)
        labels = torch.zeros(2 * B, dtype=torch.long, device=z.device)

        return F.cross_entropy(logits, labels)


class CosineSchedulerWithWarmup:
    """Cosine learning rate scheduler with linear warmup."""

    def __init__(self, optimizer, warmup_epochs, max_epochs, base_lr, min_lr=1e-6):
        self.optimizer = optimizer
        self.warmup_epochs = warmup_epochs
        self.max_epochs = max_epochs
        self.base_lr = base_lr
        self.min_lr = min_lr

    def step(self, epoch):
        if epoch < self.warmup_epochs:
            lr = self.base_lr * epoch / max(1, self.warmup_epochs)
        else:
            progress = (epoch - self.warmup_epochs) / max(1, self.max_epochs - self.warmup_epochs)
            lr = self.min_lr + 0.5 * (self.base_lr - self.min_lr) * (1 + np.cos(np.pi * progress))
        for param_group in self.optimizer.param_groups:
            param_group["lr"] = lr
        return lr


class PreTrainer:
    """
    Pre-training manager for the BioSignal Foundation Model.

    GPU 최적화:
    - GPU-side augmentation (CPU↔GPU 전송 병목 제거)
    - Gradient accumulation (effective batch size 증대)
    - Mixed precision (AMP) 기본 활성화
    - 2-pass 구조로 최적화 (기존 3-pass → 2-pass)
    - Non-blocking data transfer
    - Memory monitoring
    """

    def __init__(
        self,
        model: BioSignalFoundationModel,
        config,
        device: str = "cpu",
        accumulation_steps: int = 1,
    ):
        self.model = model.to(device)
        self.config = config
        self.device = device
        self.accumulation_steps = accumulation_steps

        # Optimizer
        self.optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=config.learning_rate,
            weight_decay=config.weight_decay,
            betas=(0.9, 0.95),
        )

        # Scheduler
        self.scheduler = CosineSchedulerWithWarmup(
            self.optimizer,
            warmup_epochs=config.warmup_epochs,
            max_epochs=config.max_epochs,
            base_lr=config.learning_rate,
        )

        # Losses
        self.contrastive_loss_fn = NTXentLoss(temperature=config.temperature)

        # Mixed precision - GPU에서는 항상 활성화
        self.use_amp = (config.use_mixed_precision and device != "cpu")
        self.scaler = GradScaler("cuda") if self.use_amp else None

        # GPU-side augmentation (ECG-safe 3가지: noise, scale, time_mask)
        self.gpu_augmentation = GPUAugmentation(
            p_noise=0.5, p_scale=0.5, p_time_mask=0.3,
            noise_std=0.05, scale_range=(0.8, 1.2), time_mask_ratio=0.1,
        )

        # CPU augmentation 제거 (기존: self.augmentation = SignalAugmentation())

        # Logging
        self.train_losses = []

    def train_epoch(self, dataloader) -> dict:
        """
        Train for one epoch.

        최적화 포인트:
        - non_blocking=True로 CPU→GPU 전송과 연산 오버랩
        - GPU에서 contrastive view 생성 (CPU for-loop 제거)
        - Gradient accumulation으로 effective batch size 증대
        """
        self.model.train()
        total_recon_loss = 0
        total_contrast_loss = 0
        total_loss = 0
        n_batches = 0
        n_updates = 0

        self.optimizer.zero_grad()  # accumulation 시작 전 초기화

        n_steps = len(dataloader)
        pbar = tqdm(dataloader, total=n_steps, desc="  step", leave=False,
                    dynamic_ncols=True, unit="batch")

        t_data_start = time.time()
        for batch_idx, batch in enumerate(pbar):
            t_data = time.time() - t_data_start  # 데이터 로딩 시간

            t_gpu_start = time.time()
            signals = batch["signal"].to(self.device, non_blocking=True)

            if self.use_amp:
                with autocast("cuda"):
                    loss, losses = self._compute_loss(signals)
                scaled_loss = loss / self.accumulation_steps
                self.scaler.scale(scaled_loss).backward()

                if (batch_idx + 1) % self.accumulation_steps == 0:
                    self.scaler.unscale_(self.optimizer)
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                    self.scaler.step(self.optimizer)
                    self.scaler.update()
                    self.optimizer.zero_grad()
                    n_updates += 1
            else:
                loss, losses = self._compute_loss(signals)
                scaled_loss = loss / self.accumulation_steps
                scaled_loss.backward()

                if (batch_idx + 1) % self.accumulation_steps == 0:
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                    self.optimizer.step()
                    self.optimizer.zero_grad()
                    n_updates += 1

            t_gpu = time.time() - t_gpu_start

            total_recon_loss += losses["recon_loss"]
            total_contrast_loss += losses["contrastive_loss"]
            total_loss += loss.item()
            n_batches += 1

            avg_loss = total_loss / n_batches
            pbar.set_postfix(
                loss=f"{avg_loss:.4f}",
                recon=f"{losses['recon_loss']:.3f}",
                cont=f"{losses['contrastive_loss']:.3f}",
                data=f"{t_data*1000:.0f}ms",
                gpu=f"{t_gpu*1000:.0f}ms",
            )
            t_data_start = time.time()

        # 남은 gradient flush
        if n_batches % self.accumulation_steps != 0:
            if self.scaler:
                self.scaler.unscale_(self.optimizer)
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                self.scaler.step(self.optimizer)
                self.scaler.update()
            else:
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                self.optimizer.step()
            self.optimizer.zero_grad()

        return {
            "total_loss": total_loss / n_batches,
            "recon_loss": total_recon_loss / n_batches,
            "contrastive_loss": total_contrast_loss / n_batches,
        }

    def _compute_loss(self, signals):
        """Compute combined pre-training loss (2-pass)."""
        # Pass 1: MSM
        pretrain_out = self.model.forward_pretrain(
            signals, mask_ratio=self.config.mask_ratio,
        )
        recon_loss = pretrain_out["recon_loss"]
        z1 = F.normalize(pretrain_out["cls_projection"], dim=-1)

        # Pass 2: Contrastive view2
        view2 = self.gpu_augmentation(signals)
        out2 = self.model.forward_pretrain(view2, mask_ratio=0.0)
        z2 = F.normalize(out2["cls_projection"], dim=-1)

        contrastive_loss = self.contrastive_loss_fn(z1, z2)

        # Combined loss
        total_loss = (
            self.config.lambda_recon * recon_loss
            + self.config.lambda_contrast * contrastive_loss
        )

        return total_loss, {
            "recon_loss": recon_loss.item(),
            "contrastive_loss": contrastive_loss.item(),
        }

    def train(self, dataloader, n_epochs: Optional[int] = None):
        """Full pre-training loop with GPU monitoring."""
        n_epochs = n_epochs or self.config.max_epochs

        # GPU 상태 출력
        effective_batch = dataloader.batch_size * self.accumulation_steps
        print(f"Starting pre-training for {n_epochs} epochs...")
        print(f"  Mask ratio: {self.config.mask_ratio}")
        print(f"  Micro batch: {dataloader.batch_size}")
        print(f"  Gradient accumulation: {self.accumulation_steps}x")
        print(f"  Effective batch size: {effective_batch}")
        print(f"  Mixed precision (AMP): {self.use_amp}")
        print(f"  Learning rate: {self.config.learning_rate}")
        print(f"  Device: {self.device}")
        if self.device != "cpu" and torch.cuda.is_available():
            gpu_idx = torch.device(self.device).index or 0
            mem = torch.cuda.get_device_properties(gpu_idx).total_memory / 1e9
            print(f"  GPU: {torch.cuda.get_device_name(gpu_idx)} ({mem:.1f} GB)")
        print("-" * 60)

        best_loss = float("inf")

        for epoch in range(n_epochs):
            start = time.time()
            lr = self.scheduler.step(epoch)
            losses = self.train_epoch(dataloader)
            elapsed = time.time() - start

            self.train_losses.append(losses)

            if losses["total_loss"] < best_loss:
                best_loss = losses["total_loss"]
                self.save_checkpoint("best_pretrain.pt")

            if (epoch + 1) % max(1, n_epochs // 10) == 0 or epoch == 0:
                # GPU 메모리 상태 함께 출력
                mem_str = ""
                if self.device != "cpu" and torch.cuda.is_available():
                    gpu_idx = torch.device(self.device).index or 0
                    alloc = torch.cuda.memory_allocated(gpu_idx) / 1e9
                    total = torch.cuda.get_device_properties(gpu_idx).total_memory / 1e9
                    mem_str = f" GPU: {alloc:.1f}/{total:.1f}GB"

                throughput = len(dataloader.dataset) / elapsed
                print(
                    f"Epoch [{epoch+1}/{n_epochs}] "
                    f"Loss: {losses['total_loss']:.4f} "
                    f"(Recon: {losses['recon_loss']:.4f}, "
                    f"Contrast: {losses['contrastive_loss']:.4f}) "
                    f"LR: {lr:.6f} "
                    f"{throughput:.0f} samples/s "
                    f"({elapsed:.1f}s){mem_str}"
                )

        print(f"\nPre-training complete. Best loss: {best_loss:.4f}")
        return self.train_losses

    def save_checkpoint(self, path: str):
        """Save model checkpoint."""
        torch.save({
            "model_state_dict": self.model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "train_losses": self.train_losses,
        }, path)

    def load_checkpoint(self, path: str):
        """Load model checkpoint."""
        checkpoint = torch.load(path, map_location=self.device)
        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        self.train_losses = checkpoint.get("train_losses", [])