"""
Scaled-up ECG Foundation Model Pre-training.

데이터: PTB-XL (~252K) + MIT-BIH (~2K) + MIMIC-IV-ECG (~9.6M, 12-lead split)
→ 총 ~10M 샘플로 스케일업

기존 pretrained.pt (PTB-XL+MIT-BIH)에서 이어서 학습하거나
새로 처음부터 학습 가능.

Usage:
  # 처음부터 학습 (전체 MIMIC-IV-ECG)
  conda run -n biosignal python pretrain_scaled.py \\
      --ptbxl_dir  ./datasets/ptb-xl/1.0.3 \\
      --mitbih_dir ./datasets/mitdb/1.0.0 \\
      --mimic_ecg_dir ./datasets/mimic-ecg \\
      --epochs 100

  # 기존 checkpoint에서 이어서 (continual pre-training)
  conda run -n biosignal python pretrain_scaled.py \\
      --mimic_ecg_dir ./datasets/mimic-ecg \\
      --resume ./checkpoints/pretrained.pt \\
      --epochs 50

  # 빠른 검증 (MIMIC 10만 records만)
  conda run -n biosignal python pretrain_scaled.py \\
      --mimic_ecg_dir ./datasets/mimic-ecg \\
      --max_mimic 100000 \\
      --epochs 10
"""
import os
import sys
import argparse
import time
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, PROJECT_ROOT)

from models.foundation_model import ECGFoundationModel
from data.real_datasets import RealDatasetBuilder
from tasks.pretraining import PreTrainer
from configs.config import FullConfig, PretrainConfig


def parse_args():
    parser = argparse.ArgumentParser(description="Scaled ECG FM Pre-training with MIMIC-IV-ECG")

    # Data paths
    parser.add_argument("--ptbxl_dir",    type=str, default=None)
    parser.add_argument("--mitbih_dir",   type=str, default=None)
    parser.add_argument("--mimic_ecg_dir", type=str, default=None,
                        help="MIMIC-IV-ECG 루트 디렉토리 (record_list.csv 포함)")

    # Data limits (None=전체)
    parser.add_argument("--max_ptbxl",  type=int, default=None)
    parser.add_argument("--max_mitbih", type=int, default=None)
    parser.add_argument("--max_mimic",  type=int, default=None,
                        help="MIMIC-IV-ECG 최대 레코드 수 (None=전체 800K)")

    # Model
    parser.add_argument("--embed_dim",  type=int, default=256)
    parser.add_argument("--n_layers",   type=int, default=6)
    parser.add_argument("--n_heads",    type=int, default=8)
    parser.add_argument("--patch_size", type=int, default=50)

    # Training
    parser.add_argument("--epochs",     type=int,   default=100)
    parser.add_argument("--batch_size", type=int,   default=256)
    parser.add_argument("--lr",         type=float, default=1.5e-4)
    parser.add_argument("--weight_decay", type=float, default=0.05)
    parser.add_argument("--warmup_epochs", type=int, default=10)
    parser.add_argument("--mask_ratio",   type=float, default=0.75)
    parser.add_argument("--accum_steps",  type=int, default=1,
                        help="Gradient accumulation steps")
    parser.add_argument("--num_workers",  type=int, default=8)

    # Checkpoint
    parser.add_argument("--resume",     type=str, default=None,
                        help="기존 checkpoint에서 이어서 학습 (continual pre-training)")
    parser.add_argument("--save_dir",   type=str, default="./checkpoints")
    parser.add_argument("--save_name",  type=str, default="pretrained_scaled.pt")

    # Misc
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--seed",   type=int, default=42)

    return parser.parse_args()


def set_seed(seed):
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def main():
    args = parse_args()
    set_seed(args.seed)

    # Device
    if args.device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    else:
        device = args.device

    print("\n" + "=" * 60)
    print("  Scaled ECG Foundation Model Pre-training")
    print("=" * 60)
    print(f"  Device: {device}")
    if "cuda" in device and torch.cuda.is_available():
        gpu_idx = torch.device(device).index or 0
        mem = torch.cuda.get_device_properties(gpu_idx).total_memory / 1e9
        print(f"  GPU: {torch.cuda.get_device_name(gpu_idx)} ({mem:.1f} GB)")

    # ── Data ──
    if not any([args.ptbxl_dir, args.mitbih_dir, args.mimic_ecg_dir]):
        print("\nError: 최소 하나의 데이터 경로를 지정하세요.")
        print("  --ptbxl_dir / --mitbih_dir / --mimic_ecg_dir")
        sys.exit(1)

    print("\n[1] Building dataset...")
    builder = RealDatasetBuilder(
        ptbxl_dir=args.ptbxl_dir,
        mitbih_dir=args.mitbih_dir,
        mimic_ecg_dir=args.mimic_ecg_dir,
        target_length=5000,
        target_rate=500,
    )
    builder.print_summary()

    dataset = builder.build_pretraining_dataset(
        max_ptbxl=args.max_ptbxl,
        max_mitbih=args.max_mitbih,
        max_mimic=args.max_mimic,
    )

    # MIMIC-IV-ECG가 포함된 경우 num_workers 확보 필수
    n_workers = args.num_workers
    if hasattr(builder, 'mimic_ecg_dir') and builder.mimic_ecg_dir:
        n_workers = max(n_workers, 4)

    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=n_workers,
        pin_memory=("cuda" in device),
        drop_last=True,
        persistent_workers=(n_workers > 0),
        prefetch_factor=4 if n_workers > 0 else None,
    )

    effective_batch = args.batch_size * args.accum_steps
    print(f"\n  Dataset size: {len(dataset):,} samples")
    print(f"  Batch: {args.batch_size} × {args.accum_steps} accum = {effective_batch} effective")
    print(f"  Workers: {n_workers}")
    print(f"  Steps/epoch: {len(loader):,}")

    # ── Model ──
    print("\n[2] Building model...")
    model = ECGFoundationModel(
        patch_size=args.patch_size,
        stride=args.patch_size,
        embed_dim=args.embed_dim,
        n_layers=args.n_layers,
        n_heads=args.n_heads,
        ffn_dim=args.embed_dim * 4,
        dropout=0.1,
        max_seq_len=512,
    )
    total_params = sum(p.numel() for p in model.parameters())
    print(f"  Parameters: {total_params:,} ({total_params/1e6:.1f}M)")
    print(f"  embed_dim={args.embed_dim}, layers={args.n_layers}, heads={args.n_heads}")

    # Continual pre-training: 기존 checkpoint 로드
    start_epoch = 0
    if args.resume and os.path.exists(args.resume):
        print(f"\n  Loading checkpoint for continual pre-training: {args.resume}")
        ckpt = torch.load(args.resume, map_location=device)
        state_dict = ckpt.get("model_state_dict", ckpt)
        missing, unexpected = model.load_state_dict(state_dict, strict=False)
        if missing:
            print(f"  Missing keys: {len(missing)} (new params will be initialized)")
        print(f"  Continual pre-training from existing checkpoint.")
    elif args.resume:
        print(f"  Warning: checkpoint not found at {args.resume}, starting from scratch.")

    model = model.to(device)

    # ── Pre-training Config ──
    pretrain_cfg = PretrainConfig(
        mask_ratio=args.mask_ratio,
        temperature=0.07,
        lambda_recon=1.0,
        lambda_contrast=0.5,
        learning_rate=args.lr,
        weight_decay=args.weight_decay,
        warmup_epochs=args.warmup_epochs,
        max_epochs=args.epochs,
        batch_size=args.batch_size,
        use_mixed_precision=("cuda" in device),
    )

    # ── Train ──
    print("\n[3] Starting pre-training...")
    os.makedirs(args.save_dir, exist_ok=True)

    trainer = PreTrainer(
        model=model,
        config=pretrain_cfg,
        device=device,
        accumulation_steps=args.accum_steps,
    )

    # Epoch-level training loop with periodic save
    best_loss = float("inf")
    save_path = os.path.join(args.save_dir, args.save_name)

    epoch_bar = tqdm(range(args.epochs), desc="Epoch", unit="epoch", dynamic_ncols=True)
    epoch_times = []

    for epoch in epoch_bar:
        t0 = time.time()
        lr = trainer.scheduler.step(epoch)
        losses = trainer.train_epoch(loader)
        elapsed = time.time() - t0

        trainer.train_losses.append(losses)
        epoch_times.append(elapsed)

        throughput = len(dataset) / elapsed
        mem_str = ""
        if "cuda" in device and torch.cuda.is_available():
            gpu_idx = torch.device(device).index or 0
            alloc = torch.cuda.memory_allocated(gpu_idx) / 1e9
            total_mem = torch.cuda.get_device_properties(gpu_idx).total_memory / 1e9
            mem_str = f" GPU:{alloc:.1f}/{total_mem:.1f}GB"

        avg_epoch_time = sum(epoch_times) / len(epoch_times)
        eta_sec = avg_epoch_time * (args.epochs - epoch - 1)
        eta_h = int(eta_sec // 3600)
        eta_m = int((eta_sec % 3600) // 60)

        epoch_bar.set_postfix(
            loss=f"{losses['total_loss']:.4f}",
            recon=f"{losses['recon_loss']:.4f}",
            cont=f"{losses['contrastive_loss']:.4f}",
            lr=f"{lr:.1e}",
            samp_s=f"{throughput:.0f}",
            epoch_t=f"{elapsed:.0f}s",
            ETA=f"{eta_h}h{eta_m:02d}m",
        )
        tqdm.write(
            f"  Epoch [{epoch+1:3d}/{args.epochs}] "
            f"loss={losses['total_loss']:.4f} "
            f"(recon={losses['recon_loss']:.4f} "
            f"cont={losses['contrastive_loss']:.4f}) "
            f"lr={lr:.2e} "
            f"{throughput:.0f} samp/s "
            f"({elapsed:.0f}s) "
            f"ETA {eta_h}h{eta_m:02d}m"
            f"{mem_str}"
        )

        # Save best checkpoint
        if losses["total_loss"] < best_loss:
            best_loss = losses["total_loss"]
            torch.save({
                "epoch": epoch + 1,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": trainer.optimizer.state_dict(),
                "train_losses": trainer.train_losses,
                "args": vars(args),
            }, save_path)
            print(f"    → Saved best checkpoint (loss={best_loss:.4f})")

        # Periodic save every 10 epochs
        if (epoch + 1) % 10 == 0:
            periodic_path = os.path.join(args.save_dir, f"pretrained_scaled_ep{epoch+1}.pt")
            torch.save({
                "epoch": epoch + 1,
                "model_state_dict": model.state_dict(),
                "train_losses": trainer.train_losses,
            }, periodic_path)

    print(f"\n  Pre-training complete.")
    print(f"  Best loss: {best_loss:.4f}")
    print(f"  Checkpoint: {save_path}")
    print(f"\n  To use this checkpoint for alignment:")
    print(f"  conda run -n biosignal python train_alignment.py \\")
    print(f"      --checkpoint_path {save_path} \\")
    print(f"      --phase both")


if __name__ == "__main__":
    main()
