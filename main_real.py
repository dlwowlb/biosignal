"""
BioSignal Foundation Model - Real Dataset Pipeline

MIT-BIH Arrhythmia Database + PTB-XL 기반 전체 파이프라인.

사전 준비:
  pip install torch numpy scipy wfdb pandas anthropic

데이터 다운로드:
  # MIT-BIH
  wget -r -N -c -np https://physionet.org/files/mitdb/1.0.0/

  # PTB-XL
  wget -r -N -c -np https://physionet.org/files/ptb-xl/1.0.3/

사용법:
  python main_real.py \\
      --mitbih_dir ./physionet.org/files/mitdb/1.0.0/ \\
      --ptbxl_dir  ./physionet.org/files/ptb-xl/1.0.3/ \\
      --pretrain_epochs 50 \\
      --finetune_epochs 30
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
from data.signal_dataset import BioSignalDataset, create_dataloaders
from data.augmentation import SignalAugmentation
from tasks.pretraining import PreTrainer
from tasks.finetuning import FineTuner
from tasks.evaluation import ModelEvaluator
from llm.clinical_interpreter import ClinicalInterpreter


def set_seed(seed: int):
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def parse_args():
    parser = argparse.ArgumentParser(description="BioSignal Foundation Model - Real Data Pipeline")

    # Data paths
    parser.add_argument("--mitbih_dir", type=str, default=None,
                        help="Path to MIT-BIH directory (containing .dat/.hea/.atr files)")
    parser.add_argument("--ptbxl_dir", type=str, default=None,
                        help="Path to PTB-XL root directory (containing ptbxl_database.csv)")

    # Model config
    parser.add_argument("--embed_dim", type=int, default=256,
                        help="Transformer embedding dimension (256 for faster training, 768 for full)")
    parser.add_argument("--n_layers", type=int, default=6,
                        help="Number of transformer layers (6 for faster, 12 for full)")
    parser.add_argument("--n_heads", type=int, default=8,
                        help="Number of attention heads")
    parser.add_argument("--patch_size", type=int, default=50,
                        help="Patch size for signal tokenization")

    # Training config
    parser.add_argument("--pretrain_epochs", type=int, default=50,
                        help="Number of pre-training epochs")
    parser.add_argument("--finetune_epochs", type=int, default=30,
                        help="Number of fine-tuning epochs")
    parser.add_argument("--batch_size", type=int, default=64,
                        help="Batch size")
    parser.add_argument("--lr", type=float, default=1e-4,
                        help="Learning rate")
    parser.add_argument("--device", type=str, default="auto",
                        help="Device: 'cuda', 'cpu', or 'auto'")

    # Data config
    parser.add_argument("--target_length", type=int, default=5000,
                        help="Signal length in samples (5000 = 10sec @ 500Hz)")
    parser.add_argument("--max_pretrain", type=int, default=None,
                        help="Max pre-training samples (None = all)")

    # Task config
    parser.add_argument("--task", type=str, default="all",
                        choices=["segment", "beat", "ptbxl", "all"],
                        help="Fine-tuning task: segment(MIT-BIH 3-class), beat(MIT-BIH 5-class SOTA), ptbxl, all")

    # Output
    parser.add_argument("--output_dir", type=str, default="./checkpoints",
                        help="Directory to save checkpoints")
    parser.add_argument("--skip_pretrain", action="store_true",
                        help="Skip pre-training (use random init or load checkpoint)")
    parser.add_argument("--pretrain_ckpt", type=str, default=None,
                        help="Path to pre-trained checkpoint to load")

    # Training optimization
    parser.add_argument("--accumulation_steps", type=int, default=1,
                        help="Gradient accumulation steps (effective_batch = batch_size × steps)")
    parser.add_argument("--linear_probe", action="store_true",
                        help="Linear probing: freeze backbone entirely, train head only")
    parser.add_argument("--label_ratio", type=float, default=1.0,
                        help="Label efficiency: fraction of training labels to use (0.1, 0.2, 0.5, 1.0)")

    return parser.parse_args()


def build_model(args):
    """Build ECG Foundation Model."""
    from models.foundation_model import ECGFoundationModel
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
    info = model.get_model_summary()
    print(f"\nModel: {info['total_parameters']:,} parameters")
    print(f"  embed_dim={args.embed_dim}, layers={args.n_layers}, "
          f"heads={args.n_heads}, patch_size={args.patch_size}")
    return model


def run_pretraining(model, data_builder, args, config):
    """Step 1: Self-supervised pre-training on combined ECG data."""
    print("\n" + "=" * 60)
    print("PHASE 1: Self-Supervised Pre-training")
    print("=" * 60)

    device = args.device

    # Load pre-training data (labels not needed)
    signals, _ = data_builder.build_pretraining_data(
        max_mitbih=args.max_pretrain,
        max_ptbxl=args.max_pretrain,
    )

    # Dataset + DataLoader
    augmentation = SignalAugmentation(config.augmentation)
    dataset = BioSignalDataset(
        signals,
        augmentation=augmentation,
        mode="pretrain",
        sample_rate=500,
    )

    # num_workers 자동 설정
    n_cpu = os.cpu_count() or 4
    is_cuda = (args.device != "cpu")
    num_workers = min(n_cpu // 2, 8) if is_cuda else 0

    dataloader = torch.utils.data.DataLoader(
        dataset, batch_size=args.batch_size,
        shuffle=True, num_workers=num_workers,
        pin_memory=is_cuda, drop_last=True,
        persistent_workers=(num_workers > 0),
        prefetch_factor=3 if num_workers > 0 else None,
    )

    effective_batch = args.batch_size * args.accumulation_steps
    print(f"  Pre-training samples: {len(dataset)}")
    print(f"  Batch size: {args.batch_size}")
    if args.accumulation_steps > 1:
        print(f"  Gradient accumulation: {args.accumulation_steps}x")
        print(f"  Effective batch size: {effective_batch}")
    print(f"  Mixed precision (AMP): {is_cuda}")
    print(f"  Epochs: {args.pretrain_epochs}")

    # Pre-train
    config.pretrain.learning_rate = args.lr
    config.pretrain.batch_size = args.batch_size
    pretrainer = PreTrainer(
        model, config.pretrain, device=device,
        accumulation_steps=args.accumulation_steps,
    )
    losses = pretrainer.train(dataloader, n_epochs=args.pretrain_epochs)

    # Save checkpoint
    os.makedirs(args.output_dir, exist_ok=True)
    ckpt_path = os.path.join(args.output_dir, "pretrained.pt")
    pretrainer.save_checkpoint(ckpt_path)
    print(f"  Saved pre-trained model: {ckpt_path}")

    return model


def run_mitbih_finetuning(model, data_builder, args, config):
    """Fine-tune on MIT-BIH segment-level arrhythmia classification."""
    print("\n" + "=" * 60)
    print("PHASE 2a: Fine-tune on MIT-BIH Arrhythmia (Segment-level)")
    print("=" * 60)

    device = args.device

    # Segment-level: pre-training과 동일한 (1, 5000) 형태, N/S/V 3-class
    segments, labels, class_names = data_builder.build_mitbih_task(
        label_strategy="ratio_threshold",
        max_per_class=3000,
    )

    n_classes = len(class_names)
    print(f"  Classes ({n_classes}): {class_names}")

    if len(labels) == 0:
        print("  ❌ No labeled segments. Skipping MIT-BIH fine-tuning.")
        return model, {"task_name": "MIT-BIH Arrhythmia", "overall_accuracy": 0.0,
                        "classification_report": "No data", "confusion_matrix": "No data",
                        "class_names": class_names, "n_classes": n_classes, "n_samples": 0,
                        "confidence_analysis": {}, "per_class_analysis": {},
                        "sample_misclassifications": [], "feature_statistics": {},
                        "model_info": model.get_model_summary()}

    for c in range(n_classes):
        cnt = (labels == c).sum()
        if cnt < 10:
            print(f"  ⚠️  Warning: {class_names[c]} has only {cnt} samples")

    # Adjust batch size
    effective_batch = min(args.batch_size, len(labels) // 2)
    effective_batch = max(effective_batch, 4)

    # Create dataloaders (no class balancing — plain shuffle)
    train_loader, val_loader, test_loader = create_dataloaders(
        segments, labels,
        augmentation_config=config.augmentation,
        batch_size=effective_batch,
        val_ratio=0.15,
        test_ratio=0.15,
        num_workers=0,
        balanced_sampling=False,
        label_ratio=args.label_ratio,
    )

    # Fine-tune
    config.finetune.learning_rate = args.lr
    config.finetune.batch_size = args.batch_size
    finetuner = FineTuner(
        model, "arrhythmia", n_classes, config.finetune,
        device=device,
    )
    history = finetuner.train(train_loader, val_loader, n_epochs=args.finetune_epochs)

    # Save
    ckpt_path = os.path.join(args.output_dir, "mitbih_arrhythmia.pt")
    finetuner.save_checkpoint(ckpt_path)
    print(f"  Saved: {ckpt_path}")

    # Evaluate on test set
    print("\n  Evaluating on test set...")
    test_metrics = finetuner.evaluate(test_loader)

    print(f"\n  Test Results:")
    print(f"    Accuracy: {test_metrics['accuracy']:.4f}")
    print(f"    Macro F1: {test_metrics['macro_f1']:.4f}")
    print(f"    AUROC:    {test_metrics['auroc']:.4f}")
    print(f"    AP:       {test_metrics['ap']:.4f}")

    # Also get full summary for LLM report
    evaluator = ModelEvaluator(model, device=device)
    results = evaluator.predict(test_loader)
    summary = evaluator.generate_evaluation_summary(results, class_names, "MIT-BIH Arrhythmia")
    summary["auroc"] = test_metrics["auroc"]
    summary["ap"] = test_metrics["ap"]
    summary["macro_f1"] = test_metrics["macro_f1"]

    print(f"\n{summary['classification_report']}")
    print(f"\nConfusion Matrix:\n{summary['confusion_matrix']}")

    return model, summary


def run_ptbxl_finetuning(model, data_builder, args, config):
    """Fine-tune on PTB-XL diagnostic classification."""
    print("\n" + "=" * 60)
    print("PHASE 2b: Fine-tune on PTB-XL Diagnostic (Record-level)")
    print("=" * 60)

    device = args.device

    # PTB-XL has its own official split
    splits = data_builder.build_ptbxl_task(
        n_leads=1,
        label_mode="single",
    )

    class_names = data_builder.ptbxl.SUPERCLASS_NAMES  # NORM, MI, STTC, CD, HYP
    n_classes = len(class_names)
    print(f"  Classes ({n_classes}): {class_names}")

    train_signals, train_labels = splits["train"]
    val_signals, val_labels = splits["val"]
    test_signals, test_labels = splits["test"]

    print(f"  Train: {len(train_labels)}, Val: {len(val_labels)}, Test: {len(test_labels)}")

    # Safety check
    if len(train_labels) == 0:
        print("  ❌ No training data loaded. Skipping PTB-XL fine-tuning.")
        return model, {"task_name": "PTB-XL Diagnostic", "overall_accuracy": 0.0,
                        "classification_report": "No data", "confusion_matrix": "No data",
                        "class_names": class_names, "n_classes": n_classes, "n_samples": 0,
                        "confidence_analysis": {}, "per_class_analysis": {},
                        "sample_misclassifications": [], "feature_statistics": {},
                        "model_info": model.get_model_summary()}

    # Adjust batch size if needed
    effective_batch = min(args.batch_size, len(train_labels))

    # Create datasets
    augmentation = SignalAugmentation(config.augmentation)
    train_dataset = BioSignalDataset(
        train_signals, train_labels,
        augmentation=augmentation, mode="supervised",
    )
    val_dataset = BioSignalDataset(
        val_signals, val_labels,
        augmentation=None, mode="supervised",
    )
    test_dataset = BioSignalDataset(
        test_signals, test_labels,
        augmentation=None, mode="supervised",
    )

    # Plain DataLoaders (no class balancing)
    from torch.utils.data import DataLoader
    val_batch = min(effective_batch, max(len(val_labels), 1))
    test_batch = min(effective_batch, max(len(test_labels), 1))

    train_loader = DataLoader(
        train_dataset, batch_size=effective_batch,
        shuffle=True, num_workers=0, drop_last=(len(train_labels) > effective_batch),
    )
    val_loader = DataLoader(val_dataset, batch_size=val_batch, shuffle=False, num_workers=0) if len(val_labels) > 0 else train_loader
    test_loader = DataLoader(test_dataset, batch_size=test_batch, shuffle=False, num_workers=0) if len(test_labels) > 0 else train_loader

    # Fine-tune
    config.finetune.learning_rate = args.lr
    finetuner = FineTuner(
        model, "ptbxl_diagnostic", n_classes, config.finetune,
        device=device,
    )
    history = finetuner.train(train_loader, val_loader, n_epochs=args.finetune_epochs)

    # Save
    ckpt_path = os.path.join(args.output_dir, "ptbxl_diagnostic.pt")
    finetuner.save_checkpoint(ckpt_path)
    print(f"  Saved: {ckpt_path}")

    # Evaluate
    print("\n  Evaluating on test set (fold 10)...")
    test_metrics = finetuner.evaluate(test_loader)

    print(f"\n  Test Results:")
    print(f"    Accuracy: {test_metrics['accuracy']:.4f}")
    print(f"    Macro F1: {test_metrics['macro_f1']:.4f}")
    print(f"    AUROC:    {test_metrics['auroc']:.4f}")
    print(f"    AP:       {test_metrics['ap']:.4f}")

    evaluator = ModelEvaluator(model, device=device)
    results = evaluator.predict(test_loader)
    summary = evaluator.generate_evaluation_summary(results, class_names, "PTB-XL Diagnostic")
    summary["auroc"] = test_metrics["auroc"]
    summary["ap"] = test_metrics["ap"]
    summary["macro_f1"] = test_metrics["macro_f1"]

    print(f"\n{summary['classification_report']}")
    print(f"\nConfusion Matrix:\n{summary['confusion_matrix']}")

    return model, summary


def run_mitbih_beat_finetuning(model, data_builder, args, config):
    """Fine-tune on MIT-BIH beat-level 5-class (AAMI) — SOTA 비교용."""
    print("\n" + "=" * 60)
    print("PHASE 2c: Fine-tune on MIT-BIH Beat-level 5-class (AAMI SOTA)")
    print("=" * 60)

    device = args.device

    # Beat-level: (1, 500) → 10 patches, 5-class AAMI
    beats, labels, class_names = data_builder.build_mitbih_beat_task(
        beat_length=500,        # patch_size=50 → 10 patches
        max_per_class=5000,
    )

    n_classes = len(class_names)
    print(f"  Classes ({n_classes}): {class_names}")
    print(f"  Beat shape: {beats.shape} (10 patches per beat)")

    if len(labels) == 0:
        print("  ❌ No data. Skipping.")
        return model, {"task_name": "MIT-BIH Beat 5-class", "overall_accuracy": 0.0,
                        "classification_report": "No data", "confusion_matrix": "No data",
                        "class_names": class_names, "n_classes": n_classes, "n_samples": 0,
                        "confidence_analysis": {}, "per_class_analysis": {},
                        "sample_misclassifications": [], "feature_statistics": {},
                        "model_info": model.get_model_summary()}

    effective_batch = min(args.batch_size, len(labels) // 2)
    effective_batch = max(effective_batch, 4)

    train_loader, val_loader, test_loader = create_dataloaders(
        beats, labels,
        augmentation_config=config.augmentation,
        batch_size=effective_batch,
        val_ratio=0.15,
        test_ratio=0.15,
        num_workers=0,
        balanced_sampling=False,
        label_ratio=args.label_ratio,
    )

    config.finetune.learning_rate = args.lr
    finetuner = FineTuner(
        model, "beat_arrhythmia_5class", n_classes, config.finetune,
        device=device,
    )
    history = finetuner.train(train_loader, val_loader, n_epochs=args.finetune_epochs)

    ckpt_path = os.path.join(args.output_dir, "mitbih_beat_5class.pt")
    finetuner.save_checkpoint(ckpt_path)
    print(f"  Saved: {ckpt_path}")

    print("\n  Evaluating on test set...")
    test_metrics = finetuner.evaluate(test_loader)

    print(f"\n  Test Results:")
    print(f"    Accuracy: {test_metrics['accuracy']:.4f}")
    print(f"    Macro F1: {test_metrics['macro_f1']:.4f}")
    print(f"    AUROC:    {test_metrics['auroc']:.4f}")
    print(f"    AP:       {test_metrics['ap']:.4f}")

    evaluator = ModelEvaluator(model, device=device)
    results = evaluator.predict(test_loader)
    summary = evaluator.generate_evaluation_summary(results, class_names, "MIT-BIH Beat 5-class")
    summary["auroc"] = test_metrics["auroc"]
    summary["ap"] = test_metrics["ap"]
    summary["macro_f1"] = test_metrics["macro_f1"]

    print(f"\n{summary['classification_report']}")
    print(f"\nConfusion Matrix:\n{summary['confusion_matrix']}")

    return model, summary


def run_llm_interpretation(summaries: list, config: FullConfig):
    """Generate LLM clinical reports for all task results."""
    print("\n" + "=" * 60)
    print("PHASE 3: LLM Clinical Interpretation")
    print("=" * 60)

    interpreter = ClinicalInterpreter(config.llm)

    for summary in summaries:
        task = summary["task_name"]
        print(f"\n{'─'*40}")
        print(f"  Report for: {task}")
        print(f"{'─'*40}")

        # Local report
        local_report = interpreter.generate_report_local(summary)
        print(local_report)

        # Save API payload
        payload = interpreter.generate_report_prompt(summary)
        import json
        payload_path = f"llm_payload_{task.replace(' ', '_').lower()}.json"
        with open(payload_path, "w") as f:
            json.dump(
                interpreter.generate_report_prompt(summary),
                f, indent=2, ensure_ascii=False,
            )
        print(f"\n  API payload saved: {payload_path}")

    # Print API usage code
    print("\n" + "─" * 40)
    print("To generate LLM-powered clinical reports:")
    print("─" * 40)
    print(interpreter.generate_api_call_code(summaries[0]))


def main():
    print("""
╔══════════════════════════════════════════════════════════════════╗
║    🫀 BioSignal Foundation Model - Real Dataset Pipeline 🫀    ║
║                                                                  ║
║    MIT-BIH Arrhythmia Database + PTB-XL ECG Database             ║
║    Pre-training → Fine-tuning → Evaluation → LLM Report         ║
╚══════════════════════════════════════════════════════════════════╝
    """)

    args = parse_args()
    config = FullConfig()
    set_seed(config.seed)

    # Device
    if args.device == "auto":
        args.device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {args.device}")
    print(f"PyTorch: {torch.__version__}")
    if args.device != "cpu" and torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name()} "
              f"({torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB)")

    # ── Validate Data Paths ──
    if args.mitbih_dir is None and args.ptbxl_dir is None:
        print("\nERROR: 최소 하나의 데이터셋 경로를 지정해야 합니다.")
        print("\n사용법:")
        print("  python main_real.py \\")
        print("      --mitbih_dir /path/to/mitdb/ \\")
        print("      --ptbxl_dir  /path/to/ptb-xl/")
        print("\n데이터 다운로드:")
        print("  # MIT-BIH Arrhythmia Database")
        print("  wget -r -N -c -np https://physionet.org/files/mitdb/1.0.0/")
        print("  # PTB-XL")
        print("  wget -r -N -c -np https://physionet.org/files/ptb-xl/1.0.3/")
        sys.exit(1)

    # ── Build Data ──
    data_builder = RealDatasetBuilder(
        mitbih_dir=args.mitbih_dir,
        ptbxl_dir=args.ptbxl_dir,
        target_length=args.target_length,
        target_rate=500,
    )
    data_builder.print_summary()

    # ── Build Model ──
    model = build_model(args)

    # ── Phase 1: Pre-training ──
    if args.pretrain_ckpt:
        print(f"\n  Loading pre-trained checkpoint: {args.pretrain_ckpt}")
        ckpt = torch.load(args.pretrain_ckpt, map_location=args.device)
        missing, unexpected = model.load_state_dict(ckpt["model_state_dict"], strict=False)
        if missing:
            print(f"  ⚠️  Missing keys (new model): {len(missing)}")
        if unexpected:
            print(f"  ⚠️  Unexpected keys (old ckpt): {len(unexpected)}")
        model = model.to(args.device)
    elif not args.skip_pretrain:
        model = run_pretraining(model, data_builder, args, config)
    else:
        print("\n  Skipping pre-training (random initialization)")

    # ── Phase 2: Fine-tuning ──
    # Linear probe: freeze backbone for all epochs
    if args.linear_probe:
        config.finetune.freeze_backbone_epochs = args.finetune_epochs + 1
        print(f"\n  🔒 Linear probe mode: backbone frozen for all epochs")

    if args.label_ratio < 1.0:
        print(f"\n  📊 Label efficiency mode: using {args.label_ratio:.0%} of training labels")

    summaries = []

    # Task A: MIT-BIH segment-level 3-class (cross-dataset transfer)
    if args.task in ["segment", "all"] and data_builder.mitbih is not None:
        import copy
        model_seg = copy.deepcopy(model).to(args.device)
        model_seg, seg_summary = run_mitbih_finetuning(
            model_seg, data_builder, args, config,
        )
        summaries.append(seg_summary)

    # Task B: MIT-BIH beat-level 5-class (SOTA comparison)
    if args.task in ["beat", "all"] and data_builder.mitbih is not None:
        import copy
        model_beat = copy.deepcopy(model).to(args.device)
        model_beat, beat_summary = run_mitbih_beat_finetuning(
            model_beat, data_builder, args, config,
        )
        summaries.append(beat_summary)

    # Task C: PTB-XL 5-class diagnostic (supplementary)
    if args.task in ["ptbxl", "all"] and data_builder.ptbxl is not None:
        import copy
        model_ptbxl = copy.deepcopy(model).to(args.device)
        model_ptbxl, ptbxl_summary = run_ptbxl_finetuning(
            model_ptbxl, data_builder, args, config,
        )
        summaries.append(ptbxl_summary)

    # ── Phase 3: LLM Interpretation ──
    if summaries:
        run_llm_interpretation(summaries, config)

    # ── Final Summary ──
    print("\n" + "=" * 60)
    print("🏁 PIPELINE COMPLETE")
    print("=" * 60)
    for s in summaries:
        auroc = s.get('auroc', 0)
        ap = s.get('ap', 0)
        f1 = s.get('macro_f1', 0)
        print(f"  ✅ {s['task_name']}: Acc={s['overall_accuracy']:.1%} "
              f"F1={f1:.4f} AUROC={auroc:.4f} AP={ap:.4f}")
    print(f"\n  Checkpoints saved to: {args.output_dir}/")


if __name__ == "__main__":
    main()