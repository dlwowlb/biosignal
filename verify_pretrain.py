"""
Pre-training 검증 스크립트.
실제 데이터 일부로 전체 파이프라인이 정상 작동하는지 확인.

사용법:
  CUDA_VISIBLE_DEVICES=1 python verify_pretrain.py \
      --mitbih_dir ./datasets/mitdb/1.0.0 \
      --ptbxl_dir ./datasets/ptb-xl/1.0.3
"""
import sys
import os
import argparse
import numpy as np
import torch

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, PROJECT_ROOT)

from configs.config import FullConfig
from models.foundation_model import BioSignalFoundationModel
from data.real_datasets import RealDatasetBuilder
from data.signal_dataset import BioSignalDataset
from data.augmentation import SignalAugmentation, GPUAugmentation
from tasks.pretraining import PreTrainer


def verify():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mitbih_dir", type=str, default=None)
    parser.add_argument("--ptbxl_dir", type=str, default=None)
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")
    if device != "cpu":
        print(f"GPU: {torch.cuda.get_device_name()}")
        print(f"Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")

    config = FullConfig()
    np.random.seed(42)
    torch.manual_seed(42)

    # ═══════════════════════════════════════════
    print("\n" + "=" * 60)
    print("TEST 1: 데이터 로드")
    print("=" * 60)

    data_builder = RealDatasetBuilder(
        mitbih_dir=args.mitbih_dir,
        ptbxl_dir=args.ptbxl_dir,
        target_length=5000,
        target_rate=500,
    )

    # Pre-training 데이터 (소량)
    signals, signal_types = data_builder.build_pretraining_data(
        max_mitbih=100,
        max_ptbxl=100,
    )
    print(f"  ✅ Pre-training data: {signals.shape}")
    print(f"     Signal types: ECG={( signal_types == 0).sum()}")
    print(f"     Value range: [{signals.min():.3f}, {signals.max():.3f}]")
    print(f"     Mean: {signals.mean():.3f}, Std: {signals.std():.3f}")
    print(f"     NaN count: {np.isnan(signals).sum()}")
    print(f"     Inf count: {np.isinf(signals).sum()}")

    assert not np.isnan(signals).any(), "❌ NaN detected in signals!"
    assert not np.isinf(signals).any(), "❌ Inf detected in signals!"
    assert signals.shape[1] == 1, f"❌ Expected 1 channel, got {signals.shape[1]}"
    assert signals.shape[2] == 5000, f"❌ Expected 5000 length, got {signals.shape[2]}"

    # ═══════════════════════════════════════════
    print("\n" + "=" * 60)
    print("TEST 2: 모델 생성")
    print("=" * 60)

    model = BioSignalFoundationModel(
        n_channels=1, patch_size=50, stride=50,
        embed_dim=256, n_layers=6, n_heads=8,
        ffn_dim=1024, dropout=0.1, max_seq_len=512,
    )
    info = model.get_model_summary()
    print(f"  ✅ Model created: {info['total_parameters']:,} params")

    model = model.to(device)
    print(f"  ✅ Model moved to {device}")

    # ═══════════════════════════════════════════
    print("\n" + "=" * 60)
    print("TEST 3: Forward pass (pretrain mode)")
    print("=" * 60)

    x = torch.randn(4, 1, 5000).to(device)

    # MSM forward
    model.train()
    out = model.forward_pretrain(x, mask_ratio=0.75, signal_type=0)
    print(f"  ✅ MSM forward: recon_loss={out['recon_loss'].item():.4f}")
    print(f"     cls_projection shape: {out['cls_projection'].shape}")
    print(f"     predictions shape: {out['predictions'].shape}")
    print(f"     mask shape: {out['mask'].shape}")

    assert not torch.isnan(out['recon_loss']), "❌ recon_loss is NaN!"
    assert not torch.isinf(out['recon_loss']), "❌ recon_loss is Inf!"

    # ═══════════════════════════════════════════
    print("\n" + "=" * 60)
    print("TEST 4: GPU Augmentation")
    print("=" * 60)

    gpu_aug = GPUAugmentation()
    aug_x = gpu_aug(x)
    print(f"  ✅ GPU augmentation: input={x.shape}, output={aug_x.shape}")
    print(f"     Diff from original: {(x - aug_x).abs().mean().item():.4f}")

    v1, v2 = gpu_aug.generate_contrastive_pair(x)
    print(f"  ✅ Contrastive pair: v1={v1.shape}, v2={v2.shape}")
    print(f"     v1-v2 diff: {(v1 - v2).abs().mean().item():.4f}")

    # ═══════════════════════════════════════════
    print("\n" + "=" * 60)
    print("TEST 5: Backward pass (gradient flow)")
    print("=" * 60)

    model.zero_grad()
    out = model.forward_pretrain(x, mask_ratio=0.75, signal_type=0)
    loss = out['recon_loss']
    loss.backward()

    # Check gradients exist
    n_params_with_grad = 0
    n_params_zero_grad = 0
    n_params_nan_grad = 0
    for name, p in model.named_parameters():
        if p.grad is not None:
            if torch.isnan(p.grad).any():
                n_params_nan_grad += 1
                print(f"  ❌ NaN gradient in {name}")
            elif p.grad.abs().sum() == 0:
                n_params_zero_grad += 1
            else:
                n_params_with_grad += 1

    print(f"  Params with valid gradient: {n_params_with_grad}")
    print(f"  Params with zero gradient: {n_params_zero_grad}")
    print(f"  Params with NaN gradient: {n_params_nan_grad}")
    assert n_params_nan_grad == 0, "❌ NaN gradients detected!"
    assert n_params_with_grad > 0, "❌ No valid gradients!"
    print(f"  ✅ Backward pass OK")

    # ═══════════════════════════════════════════
    print("\n" + "=" * 60)
    print("TEST 6: DataLoader + Training loop (3 batches)")
    print("=" * 60)

    augmentation = SignalAugmentation(config.augmentation)
    dataset = BioSignalDataset(
        signals[:50], signal_types=signal_types[:50],
        augmentation=augmentation, mode="pretrain", sample_rate=500,
    )
    dataloader = torch.utils.data.DataLoader(
        dataset, batch_size=8, shuffle=True, drop_last=True,
    )
    print(f"  Dataset: {len(dataset)} samples, {len(dataloader)} batches")

    config.pretrain.learning_rate = 1e-4
    config.pretrain.warmup_epochs = 1
    config.pretrain.max_epochs = 3
    pretrainer = PreTrainer(model, config.pretrain, device=device, accumulation_steps=1)

    # Manual 3-batch training
    model.train()
    losses_history = []
    for batch_idx, batch in enumerate(dataloader):
        if batch_idx >= 3:
            break
        sig = batch["signal"].to(device, non_blocking=True)
        st = batch["signal_type"].to(device, non_blocking=True)

        pretrainer.optimizer.zero_grad()
        out = model.forward_pretrain(sig, mask_ratio=0.75, signal_type=st[0].item())

        # Contrastive
        from torch.nn import functional as F
        view2 = gpu_aug(sig)
        out2 = model.forward_pretrain(view2, mask_ratio=0.0, signal_type=st[0].item())
        z1 = F.normalize(out['cls_projection'], dim=-1)
        z2 = F.normalize(out2['cls_projection'], dim=-1)

        from tasks.pretraining import NTXentLoss
        contrastive_fn = NTXentLoss(temperature=0.07)
        c_loss = contrastive_fn(z1, z2)

        total_loss = out['recon_loss'] + 0.5 * c_loss
        total_loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        pretrainer.optimizer.step()

        losses_history.append({
            'total': total_loss.item(),
            'recon': out['recon_loss'].item(),
            'contrast': c_loss.item(),
        })
        print(f"  Batch {batch_idx}: total={total_loss.item():.4f} "
              f"recon={out['recon_loss'].item():.4f} contrast={c_loss.item():.4f}")

    assert len(losses_history) == 3, f"❌ Only {len(losses_history)} batches ran"
    assert all(not np.isnan(l['total']) for l in losses_history), "❌ NaN loss!"
    assert all(not np.isinf(l['total']) for l in losses_history), "❌ Inf loss!"
    print(f"  ✅ Training loop OK (3 batches)")

    # Check loss is not constant (model is actually learning something)
    loss_values = [l['total'] for l in losses_history]
    if loss_values[0] == loss_values[1] == loss_values[2]:
        print(f"  ⚠️  Warning: Loss is constant ({loss_values[0]:.4f}) - may not be learning")
    else:
        print(f"  ✅ Loss is changing: {[f'{l:.4f}' for l in loss_values]}")

    # ═══════════════════════════════════════════
    print("\n" + "=" * 60)
    print("TEST 7: Full epoch (PreTrainer)")
    print("=" * 60)

    losses = pretrainer.train_epoch(dataloader)
    print(f"  ✅ Full epoch: total={losses['total_loss']:.4f} "
          f"recon={losses['recon_loss']:.4f} contrast={losses['contrastive_loss']:.4f}")
    assert not np.isnan(losses['total_loss']), "❌ NaN epoch loss!"

    # ═══════════════════════════════════════════
    print("\n" + "=" * 60)
    print("TEST 8: Checkpoint save/load")
    print("=" * 60)

    ckpt_path = "/tmp/verify_pretrain.pt"
    pretrainer.save_checkpoint(ckpt_path)
    print(f"  ✅ Saved checkpoint: {ckpt_path}")

    # Create new model and load
    model2 = BioSignalFoundationModel(
        n_channels=1, patch_size=50, stride=50,
        embed_dim=256, n_layers=6, n_heads=8,
        ffn_dim=1024, dropout=0.1, max_seq_len=512,
    ).to(device)

    ckpt = torch.load(ckpt_path, map_location=device)
    model2.load_state_dict(ckpt["model_state_dict"])
    print(f"  ✅ Loaded checkpoint into new model")

    # Verify outputs match
    model.eval()
    model2.eval()
    with torch.no_grad():
        test_x = torch.randn(2, 1, 5000).to(device)
        out1 = model.forward_pretrain(test_x, mask_ratio=0.0)
        out2 = model2.forward_pretrain(test_x, mask_ratio=0.0)
        diff = (out1['cls_projection'] - out2['cls_projection']).abs().max().item()
        print(f"  CLS output diff: {diff:.8f}")
        assert diff < 1e-5, f"❌ Checkpoint mismatch: diff={diff}"
        print(f"  ✅ Checkpoint outputs match")

    os.remove(ckpt_path)

    # ═══════════════════════════════════════════
    print("\n" + "=" * 60)
    print("TEST 9: Fine-tuning 준비 (set_task + forward)")
    print("=" * 60)

    model.set_task("arrhythmia", n_classes=3)
    model = model.to(device)
    model.eval()
    with torch.no_grad():
        logits = model.forward_finetune(test_x, signal_type=0)
    print(f"  ✅ Fine-tune forward: logits shape={logits.shape}")
    assert logits.shape == (2, 3), f"❌ Expected (2, 3), got {logits.shape}"
    assert not torch.isnan(logits).any(), "❌ NaN in logits!"

    probs = torch.softmax(logits, dim=-1)
    print(f"     Probabilities: {probs[0].cpu().numpy()}")
    print(f"     Sum: {probs[0].sum().item():.4f} (should be 1.0)")

    # ═══════════════════════════════════════════
    print("\n" + "=" * 60)
    print("TEST 10: MIT-BIH Fine-tuning 데이터")
    print("=" * 60)

    if data_builder.mitbih:
        segments, labels, class_names = data_builder.build_mitbih_task()
        print(f"  ✅ MIT-BIH segments: {segments.shape}")
        print(f"     Classes: {class_names}")
        for i, name in enumerate(class_names):
            cnt = (labels == i).sum()
            print(f"     {name}: {cnt}")
            if cnt < 10:
                print(f"     ⚠️  Very few samples for {name}!")
    else:
        print("  ⏭️  MIT-BIH not provided, skipping")

    # ═══════════════════════════════════════════
    print("\n" + "=" * 60)
    print("TEST 11: PTB-XL Fine-tuning 데이터")
    print("=" * 60)

    if data_builder.ptbxl:
        splits = data_builder.build_ptbxl_task(n_leads=1, label_mode="single")
        for split_name, (sigs, labs) in splits.items():
            print(f"  {split_name}: {sigs.shape}, labels={len(labs)}")
            if len(labs) > 0:
                for c, name in enumerate(data_builder.ptbxl.SUPERCLASS_NAMES):
                    cnt = (labs == c).sum()
                    print(f"    {name}: {cnt}")
            else:
                print(f"    ❌ Empty split!")

        total = sum(len(labs) for _, (_, labs) in splits.items())
        print(f"  ✅ PTB-XL total: {total} records")
        if total < 1000:
            print(f"  ❌ Too few records! Quality check may be rejecting too many.")
    else:
        print("  ⏭️  PTB-XL not provided, skipping")

    # ═══════════════════════════════════════════
    print("\n" + "=" * 60)
    print("TEST 12: GPU 메모리")
    print("=" * 60)

    if device != "cpu":
        alloc = torch.cuda.memory_allocated() / 1e9
        reserved = torch.cuda.memory_reserved() / 1e9
        total = torch.cuda.get_device_properties(0).total_memory / 1e9
        print(f"  Allocated: {alloc:.2f} GB")
        print(f"  Reserved:  {reserved:.2f} GB")
        print(f"  Total:     {total:.2f} GB")
        print(f"  Free:      {total - reserved:.2f} GB")
    else:
        print("  CPU mode, skipping GPU memory check")

    # ═══════════════════════════════════════════
    print("\n" + "=" * 60)
    print("🏁 ALL TESTS PASSED")
    print("=" * 60)
    print(f"""
Ready to train:
  CUDA_VISIBLE_DEVICES=1 python main_real.py \\
      --pretrain_epochs 250 \\
      --mitbih_dir {args.mitbih_dir or './datasets/mitdb/1.0.0'} \\
      --ptbxl_dir {args.ptbxl_dir or './datasets/ptb-xl/1.0.3'} \\
      --finetune_epochs 50
    """)


if __name__ == "__main__":
    verify()