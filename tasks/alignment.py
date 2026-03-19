"""
ECG-PPG Alignment Training & Evaluation.

2-Phase 학습:
  Phase 1 — Alignment:  ECG backbone frozen, PPG encoder 학습
                         Loss = InfoNCE(ecg_proj, ppg_proj)
                         목적: ECG FM 지식을 PPG encoder에 전이

  Phase 2 — BP Finetune: PPG encoder + BPHead jointly
                          Loss = λ_c * InfoNCE + λ_bp * MSE(SBP/DBP)
                          ECG backbone은 계속 frozen (or unfreeze 선택)

평가 지표 (BP regression):
  MAE, RMSE per SBP/DBP
  BHS grade: < 5mmHg, < 10mmHg, < 15mmHg 비율
"""
import os
import time
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from typing import Optional


# ══════════════════════════════════════════════════════════════
#  Learning Rate Scheduler
# ══════════════════════════════════════════════════════════════

def cosine_schedule_with_warmup(optimizer, warmup_steps: int, total_steps: int):
    import math

    def lr_lambda(step):
        if step < warmup_steps:
            return step / max(1, warmup_steps)
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.5 * (1.0 + math.cos(math.pi * progress))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


# ══════════════════════════════════════════════════════════════
#  Evaluation Metrics (BP)
# ══════════════════════════════════════════════════════════════

def evaluate_bp(
    model,
    loader: DataLoader,
    device: str,
) -> dict:
    """
    BP regression 평가.

    Returns:
        dict with MAE, RMSE, BHS grade percentages for SBP and DBP
    """
    model.eval()
    all_preds = []
    all_labels = []

    with torch.no_grad():
        for batch in loader:
            ppg = batch["ppg"].to(device)
            sbp = batch["sbp"].to(device)
            dbp = batch["dbp"].to(device)
            labels = torch.stack([sbp, dbp], dim=1)  # (B, 2)

            out = model.extract_ppg_features(ppg)
            bp_pred = out["bp_pred"]
            if bp_pred is None:
                break

            all_preds.append(bp_pred.cpu())
            all_labels.append(labels.cpu())

    if not all_preds:
        return {}

    preds  = torch.cat(all_preds,  dim=0).numpy()   # (N, 2)
    labels = torch.cat(all_labels, dim=0).numpy()   # (N, 2)

    errors = np.abs(preds - labels)  # (N, 2)

    def bhs_grade(err_1d):
        n = len(err_1d)
        return {
            "le5":  (err_1d <= 5).sum() / n * 100,
            "le10": (err_1d <= 10).sum() / n * 100,
            "le15": (err_1d <= 15).sum() / n * 100,
        }

    sbp_err = errors[:, 0]
    dbp_err = errors[:, 1]

    return {
        "sbp_mae":  float(sbp_err.mean()),
        "sbp_rmse": float(np.sqrt((sbp_err**2).mean())),
        "dbp_mae":  float(dbp_err.mean()),
        "dbp_rmse": float(np.sqrt((dbp_err**2).mean())),
        "sbp_bhs":  bhs_grade(sbp_err),
        "dbp_bhs":  bhs_grade(dbp_err),
    }


def evaluate_alignment(
    model,
    loader: DataLoader,
    device: str,
    temperature: float = 0.07,
) -> dict:
    """
    Alignment 평가: ECG-PPG retrieval top-1 accuracy.

    배치 내에서 ECG → PPG retrieval (diagonal이 정답).
    """
    from models.alignment_module import info_nce_loss

    model.eval()
    total_correct = 0
    total = 0
    total_loss = 0.0
    n_batches = 0

    with torch.no_grad():
        for batch in loader:
            ecg = batch["ecg"].to(device)
            ppg = batch["ppg"].to(device)
            sbp = batch["sbp"].to(device)
            dbp = batch["dbp"].to(device)
            abp = batch["abp"].to(device) if "abp" in batch else None
            bp_label = torch.stack([sbp, dbp], dim=1)

            out = model(ecg, ppg, bp_label=bp_label, abp=abp)

            ecg_proj = out["ecg_proj"]  # (B, D)
            ppg_proj = out["ppg_proj"]  # (B, D)

            # Retrieval accuracy (ECG → PPG)
            sim = torch.matmul(ecg_proj, ppg_proj.T)  # (B, B)
            pred = sim.argmax(dim=1)
            gt = torch.arange(ecg.size(0), device=device)
            total_correct += (pred == gt).sum().item()
            total += ecg.size(0)

            total_loss += out["loss_contrast"].item()
            n_batches += 1

    return {
        "retrieval_acc": total_correct / max(1, total) * 100,
        "contrast_loss": total_loss / max(1, n_batches),
    }


# ══════════════════════════════════════════════════════════════
#  Training Loop
# ══════════════════════════════════════════════════════════════

class AlignmentTrainer:
    """
    ECG-PPG Alignment 학습기.

    Usage:
        trainer = AlignmentTrainer(model, optimizer, device)
        trainer.train(train_loader, val_loader, epochs=50, phase='alignment')
    """

    def __init__(
        self,
        model,
        optimizer: torch.optim.Optimizer,
        device: str,
        scheduler=None,
        save_dir: str = "./checkpoints",
        mixed_precision: bool = True,
        lambda_contrast: float = 1.0,
        lambda_bp: float = 1.0,
        log_interval: int = 50,
    ):
        self.model = model
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.device = device
        self.save_dir = save_dir
        self.lambda_contrast = lambda_contrast
        self.lambda_bp = lambda_bp
        self.log_interval = log_interval

        os.makedirs(save_dir, exist_ok=True)

        self.scaler = torch.cuda.amp.GradScaler() if mixed_precision and "cuda" in device else None
        self.use_amp = mixed_precision and "cuda" in device

    def _train_epoch(
        self,
        loader: DataLoader,
        phase: str,
        epoch: int,
    ) -> dict:
        self.model.train()
        total_loss = 0.0
        total_contrast = 0.0
        total_bp = 0.0
        n_batches = 0

        for batch_idx, batch in enumerate(loader):
            ecg = batch["ecg"].to(self.device)
            ppg = batch["ppg"].to(self.device)
            sbp = batch["sbp"].to(self.device)
            dbp = batch["dbp"].to(self.device)
            abp = batch["abp"].to(self.device) if "abp" in batch else None

            bp_label = torch.stack([sbp, dbp], dim=1) if phase == "bp_finetune" else None

            self.optimizer.zero_grad()

            if self.use_amp:
                with torch.cuda.amp.autocast():
                    out = self.model(
                        ecg, ppg, bp_label=bp_label,
                        lambda_contrast=self.lambda_contrast,
                        lambda_bp=self.lambda_bp if phase == "bp_finetune" else 0.0,
                        abp=abp,
                    )
                    loss = out["loss"]

                # Skip batch if loss is NaN/inf (e.g. corrupted data)
                if not torch.isfinite(loss):
                    self.optimizer.zero_grad()
                    if self.scheduler is not None:
                        self.scheduler.step()
                    continue

                self.scaler.scale(loss).backward()
                self.scaler.unscale_(self.optimizer)
                nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
                self.scaler.step(self.optimizer)
                self.scaler.update()
            else:
                out = self.model(
                    ecg, ppg, bp_label=bp_label,
                    lambda_contrast=self.lambda_contrast,
                    lambda_bp=self.lambda_bp if phase == "bp_finetune" else 0.0,
                    abp=abp,
                )
                loss = out["loss"]

                # Skip batch if loss is NaN/inf
                if not torch.isfinite(loss):
                    self.optimizer.zero_grad()
                    if self.scheduler is not None:
                        self.scheduler.step()
                    continue

                loss.backward()
                nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
                self.optimizer.step()

            if self.scheduler is not None:
                self.scheduler.step()

            total_loss     += loss.item()
            total_contrast += out["loss_contrast"].item()
            total_bp       += out["loss_bp"].item()
            n_batches += 1

            if (batch_idx + 1) % self.log_interval == 0:
                lr = self.optimizer.param_groups[0]["lr"]
                print(f"    Epoch {epoch} [{batch_idx+1}/{len(loader)}] "
                      f"loss={total_loss/n_batches:.4f} "
                      f"contrast={total_contrast/n_batches:.4f} "
                      f"bp={total_bp/n_batches:.4f} lr={lr:.2e}")

        return {
            "loss":     total_loss / max(1, n_batches),
            "contrast": total_contrast / max(1, n_batches),
            "bp":       total_bp / max(1, n_batches),
        }

    def train(
        self,
        train_loader: DataLoader,
        val_loader: DataLoader,
        epochs: int,
        phase: str = "alignment",
        save_name: str = "best_alignment.pt",
    ):
        """
        Args:
            train_loader: 학습 DataLoader
            val_loader:   검증 DataLoader
            epochs:       학습 epoch 수
            phase:        'alignment' or 'bp_finetune'
            save_name:    저장할 checkpoint 파일명
        """
        assert phase in ("alignment", "bp_finetune"), \
            f"Unknown phase: {phase}"

        best_val_metric = float("inf")
        save_path = os.path.join(self.save_dir, save_name)

        print(f"\n{'='*60}")
        print(f"  Phase: {phase.upper()}, Epochs: {epochs}")
        print(f"{'='*60}\n")

        for epoch in range(1, epochs + 1):
            t0 = time.time()

            # Train
            train_metrics = self._train_epoch(train_loader, phase, epoch)

            # Validate
            if phase == "alignment":
                val_metrics = evaluate_alignment(self.model, val_loader, self.device)
                val_key = "contrast_loss"
                val_display = (f"retrieval_acc={val_metrics.get('retrieval_acc', 0):.1f}% "
                               f"contrast_loss={val_metrics.get('contrast_loss', 0):.4f}")
            else:
                val_metrics = evaluate_bp(self.model, val_loader, self.device)
                val_key = "sbp_mae"
                val_display = (f"SBP MAE={val_metrics.get('sbp_mae', 0):.2f} "
                               f"DBP MAE={val_metrics.get('dbp_mae', 0):.2f} mmHg")

            elapsed = time.time() - t0
            print(f"  Epoch {epoch:3d}/{epochs} [{elapsed:.1f}s] "
                  f"train_loss={train_metrics['loss']:.4f} | {val_display}")

            # Save best
            val_score = val_metrics.get(val_key, float("inf"))
            if val_score < best_val_metric:
                best_val_metric = val_score
                torch.save({
                    "epoch": epoch,
                    "phase": phase,
                    "model_state_dict": self.model.state_dict(),
                    "optimizer_state_dict": self.optimizer.state_dict(),
                    "val_metrics": val_metrics,
                    "train_metrics": train_metrics,
                }, save_path)
                print(f"    ✓ Saved best checkpoint (val {val_key}={val_score:.4f})")

        print(f"\n  Training complete. Best {val_key}={best_val_metric:.4f}")
        print(f"  Checkpoint: {save_path}\n")
        return save_path


# ══════════════════════════════════════════════════════════════
#  Evaluation Reporter
# ══════════════════════════════════════════════════════════════

def print_bp_metrics(metrics: dict, split: str = "Test"):
    """BP 평가 결과를 BHS grade 기준으로 출력."""
    print(f"\n{'='*50}")
    print(f"  BP Estimation Results ({split})")
    print(f"{'='*50}")
    print(f"  {'':8s}  {'MAE':>8s}  {'RMSE':>8s}  {'≤5':>6s}  {'≤10':>6s}  {'≤15':>6s}")
    print(f"  {'-'*48}")

    for sig, key in [("SBP", "sbp"), ("DBP", "dbp")]:
        mae  = metrics.get(f"{key}_mae",  0)
        rmse = metrics.get(f"{key}_rmse", 0)
        bhs  = metrics.get(f"{key}_bhs",  {})
        le5  = bhs.get("le5",  0)
        le10 = bhs.get("le10", 0)
        le15 = bhs.get("le15", 0)
        print(f"  {sig:8s}  {mae:8.2f}  {rmse:8.2f}  {le5:5.1f}%  {le10:5.1f}%  {le15:5.1f}%")

    print(f"{'='*50}")
    print(f"  BHS Grade A: ≥60% ≤5, ≥85% ≤10, ≥95% ≤15 mmHg")
    print(f"  BHS Grade B: ≥50% ≤5, ≥75% ≤10, ≥90% ≤15 mmHg")
    print()
