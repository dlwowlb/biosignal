"""
ECG-PPG Alignment Training Script.

2-Phase 학습:
  Phase 1 — Alignment (기본 50 epoch)
    - ECG backbone: frozen (pretrained ECG FM)
    - PPG encoder: contrastive loss로 ECG representation에 정렬
    - Loss: InfoNCE(ecg_proj, ppg_proj)

  Phase 2 — BP Finetune (기본 50 epoch)
    - Phase 1 checkpoint 로드
    - Loss: λ_c * InfoNCE + λ_bp * MSE(SBP/DBP)
    - PPG encoder fine-tune + BPHead 학습

Usage:
  # Phase 1: Alignment
  conda run -n biosignal python train_alignment.py --phase alignment

  # Phase 2: BP Finetune (Phase 1 완료 후)
  conda run -n biosignal python train_alignment.py --phase bp_finetune \\
      --alignment_ckpt ./checkpoints/alignment/best_alignment.pt

  # 전체 자동 실행 (Phase 1 → 2)
  conda run -n biosignal python train_alignment.py --phase both
"""
import os
import sys
import argparse
import torch
import random
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from data.mimic_bp_dataset import build_mimic_bp_loaders
from models.alignment_module import build_alignment_model
from tasks.alignment import AlignmentTrainer, cosine_schedule_with_warmup, evaluate_bp, print_bp_metrics


# ══════════════════════════════════════════════════════════════
#  Config
# ══════════════════════════════════════════════════════════════

def get_args():
    parser = argparse.ArgumentParser(description="ECG-PPG Alignment Training")

    # Paths
    parser.add_argument("--data_dir", type=str,
                        default="./datasets/mimic_bp",
                        help="MIMIC-BP 데이터 디렉토리")
    parser.add_argument("--checkpoint_path", type=str,
                        default="./checkpoints/pretrained.pt",
                        help="Pre-trained ECG FM checkpoint")
    parser.add_argument("--save_dir", type=str,
                        default="./checkpoints/alignment",
                        help="Checkpoint 저장 디렉토리")
    parser.add_argument("--alignment_ckpt", type=str,
                        default=None,
                        help="Phase 2 시작 시 Phase 1 checkpoint 경로")

    # Phase
    parser.add_argument("--phase", type=str,
                        choices=["alignment", "bp_finetune", "both", "eval"],
                        default="both",
                        help="학습 단계")
    parser.add_argument("--scratch", action="store_true",
                        help="PPG scratch baseline: alignment 없이 BP finetune만 (비교용)")
    parser.add_argument("--unfreeze_ecg_layers", type=int, default=0,
                        help="ECG backbone 마지막 N개 레이어 unfreeze (0=완전 frozen, 권장: 2)")

    # ECG backbone (pretrained checkpoint 기준)
    parser.add_argument("--ecg_embed_dim", type=int, default=256)
    parser.add_argument("--ecg_n_layers",  type=int, default=6)
    parser.add_argument("--ecg_n_heads",   type=int, default=8)

    # PPG encoder
    parser.add_argument("--ppg_n_layers", type=int, default=4,
                        help="PPG encoder transformer layers")

    # Alignment hyperparams
    parser.add_argument("--temperature",    type=float, default=0.07)
    parser.add_argument("--lambda_contrast", type=float, default=1.0)
    parser.add_argument("--lambda_bp",      type=float, default=1.0)

    # Phase 1 training
    parser.add_argument("--align_epochs",  type=int, default=50)
    parser.add_argument("--align_lr",      type=float, default=1e-4)
    parser.add_argument("--align_wd",      type=float, default=0.01)
    parser.add_argument("--align_warmup",  type=int, default=5,
                        help="Warmup epochs for alignment")

    # Phase 2 training
    parser.add_argument("--bp_epochs",    type=int, default=50)
    parser.add_argument("--bp_lr",        type=float, default=5e-5)
    parser.add_argument("--bp_wd",        type=float, default=0.01)
    parser.add_argument("--bp_warmup",    type=int, default=3)

    # DataLoader
    parser.add_argument("--batch_size",  type=int, default=64)
    parser.add_argument("--num_workers", type=int, default=4)

    # Misc
    parser.add_argument("--seed",   type=int, default=42)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--no_amp", action="store_true",
                        help="AMP(mixed precision) 비활성화")

    return parser.parse_args()


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ══════════════════════════════════════════════════════════════
#  Main
# ══════════════════════════════════════════════════════════════

def main():
    args = get_args()
    set_seed(args.seed)

    # Device
    if args.device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    else:
        device = args.device
    print(f"\n  Device: {device}")
    if "cuda" in device:
        print(f"  GPU: {torch.cuda.get_device_name(0)}")

    # ── Data ──
    print("\n[1] Loading MIMIC-BP data...")
    train_loader, val_loader, test_loader = build_mimic_bp_loaders(
        data_dir=args.data_dir,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        pin_memory=("cuda" in device),
        augment_train=True,
    )

    # ── Model ──
    print("\n[2] Building Alignment Model...")
    model = build_alignment_model(
        checkpoint_path=args.checkpoint_path,
        ecg_embed_dim=args.ecg_embed_dim,
        ecg_n_layers=args.ecg_n_layers,
        ecg_n_heads=args.ecg_n_heads,
        ppg_n_layers=args.ppg_n_layers,
        temperature=args.temperature,
        with_bp_head=True,
        freeze_ecg=True,
        device=device,
    )

    os.makedirs(args.save_dir, exist_ok=True)

    # ════════════════════════════
    #  Phase 1: Alignment
    # ════════════════════════════
    align_ckpt_path = os.path.join(args.save_dir, "best_alignment.pt")

    if args.phase in ("alignment", "both"):
        print("\n[Phase 1] ECG-PPG Alignment (InfoNCE)")
        if args.unfreeze_ecg_layers > 0:
            model.unfreeze_ecg_last_layers(args.unfreeze_ecg_layers)
        print("  PPG encoder:  TRAINABLE")

        # 학습 대상: PPG encoder + contrastive_proj + bp_head
        trainable_params = [
            p for p in model.parameters() if p.requires_grad
        ]
        optimizer = torch.optim.AdamW(
            trainable_params,
            lr=args.align_lr,
            weight_decay=args.align_wd,
        )

        steps_per_epoch = len(train_loader)
        total_steps = args.align_epochs * steps_per_epoch
        warmup_steps = args.align_warmup * steps_per_epoch

        scheduler = cosine_schedule_with_warmup(optimizer, warmup_steps, total_steps)

        trainer = AlignmentTrainer(
            model=model,
            optimizer=optimizer,
            device=device,
            scheduler=scheduler,
            save_dir=args.save_dir,
            mixed_precision=not args.no_amp,
            lambda_contrast=args.lambda_contrast,
            lambda_bp=0.0,  # Phase 1: contrastive only
            log_interval=100,
        )

        align_ckpt_path = trainer.train(
            train_loader=train_loader,
            val_loader=val_loader,
            epochs=args.align_epochs,
            phase="alignment",
            save_name="best_alignment.pt",
        )

    # ════════════════════════════
    #  Phase 2: BP Finetune
    # ════════════════════════════
    if args.phase in ("bp_finetune", "both"):
        print("\n[Phase 2] Blood Pressure Finetune")

        # Phase 1 checkpoint 로드
        if args.scratch:
            print("  [Scratch mode] PPG encoder 랜덤 초기화 — alignment 없이 BP finetune")
        else:
            load_path = args.alignment_ckpt or align_ckpt_path
            if os.path.exists(load_path):
                ckpt = torch.load(load_path, map_location=device)
                model.load_state_dict(ckpt["model_state_dict"])
                print(f"  Loaded Phase 1 checkpoint: {load_path}")
            else:
                print(f"  Warning: Phase 1 checkpoint not found at {load_path}. "
                      f"Starting BP finetune from current model state.")

        # Phase 2: ECG backbone frozen, 선택적으로 마지막 N개 레이어 unfreeze
        model.freeze_ecg_backbone()
        if args.unfreeze_ecg_layers > 0:
            model.unfreeze_ecg_last_layers(args.unfreeze_ecg_layers)

        trainable_names = [n for n, p in model.named_parameters() if p.requires_grad]
        ecg_trainable = sum(1 for n in trainable_names if "ecg_backbone" in n)
        print(f"  ECG backbone: {'PARTIAL UNFREEZE (last ' + str(args.unfreeze_ecg_layers) + ' layers)' if args.unfreeze_ecg_layers > 0 else 'FROZEN'}")
        print("  PPG encoder:  TRAINABLE")
        print("  Cross-attn:  ", "TRAINABLE" if any("cross" in n for n in trainable_names) else "FROZEN")
        print("  BP head:      TRAINABLE")

        trainable_params = [p for p in model.parameters() if p.requires_grad]
        optimizer = torch.optim.AdamW(
            trainable_params,
            lr=args.bp_lr,
            weight_decay=args.bp_wd,
        )

        steps_per_epoch = len(train_loader)
        total_steps = args.bp_epochs * steps_per_epoch
        warmup_steps = args.bp_warmup * steps_per_epoch

        scheduler = cosine_schedule_with_warmup(optimizer, warmup_steps, total_steps)

        trainer = AlignmentTrainer(
            model=model,
            optimizer=optimizer,
            device=device,
            scheduler=scheduler,
            save_dir=args.save_dir,
            mixed_precision=not args.no_amp,
            lambda_contrast=args.lambda_contrast,
            lambda_bp=args.lambda_bp,
            log_interval=100,
        )

        bp_ckpt_path = trainer.train(
            train_loader=train_loader,
            val_loader=val_loader,
            epochs=args.bp_epochs,
            phase="bp_finetune",
            save_name="best_bp.pt",
        )

        # ── Final Test Evaluation ──
        print("\n[3] Test Set Evaluation")
        best_ckpt = torch.load(bp_ckpt_path, map_location=device)
        model.load_state_dict(best_ckpt["model_state_dict"])

        test_metrics = evaluate_bp(model, test_loader, device)
        print_bp_metrics(test_metrics, split="Test")

    # ════════════════════════════
    #  Eval Only
    # ════════════════════════════
    if args.phase == "eval":
        load_path = args.alignment_ckpt
        if not load_path or not os.path.exists(load_path):
            print(f"Error: --alignment_ckpt 경로가 필요합니다.")
            return

        ckpt = torch.load(load_path, map_location=device)
        model.load_state_dict(ckpt["model_state_dict"])
        print(f"  Loaded checkpoint: {load_path}")

        print("\n[Test Evaluation]")
        test_metrics = evaluate_bp(model, test_loader, device)
        print_bp_metrics(test_metrics, split="Test")


if __name__ == "__main__":
    main()
