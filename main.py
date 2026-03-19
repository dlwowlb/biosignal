"""
BioSignal Foundation Model - End-to-End Pipeline

Complete workflow:
1. Generate synthetic data (or load real datasets)
2. Self-supervised pre-training with MSM + Contrastive Learning
3. Fine-tuning for disease prediction tasks
4. Evaluation with comprehensive metrics
5. LLM-powered clinical interpretation

Usage:
    python main.py
"""
import sys
import os
import numpy as np
import torch
import json

# Add project root to path
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, PROJECT_ROOT)

from configs.config import FullConfig
from models.foundation_model import BioSignalFoundationModel
from data.synthetic_data import SyntheticDatasetGenerator
from data.signal_dataset import BioSignalDataset, create_dataloaders
from data.augmentation import SignalAugmentation
from tasks.pretraining import PreTrainer
from tasks.finetuning import FineTuner
from tasks.evaluation import ModelEvaluator
from llm.clinical_interpreter import ClinicalInterpreter


def set_seed(seed: int):
    """Set random seeds for reproducibility."""
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def print_banner():
    print("""
╔══════════════════════════════════════════════════════════════════╗
║         🫀 BioSignal Foundation Model Pipeline 🫀              ║
║                                                                  ║
║  Transformer-based Foundation Model for ECG/PPG Analysis         ║
║  • Self-Supervised Pre-training (MSM + Contrastive)              ║
║  • Disease Prediction Fine-tuning                                ║
║  • LLM Clinical Interpretation                                   ║
╚══════════════════════════════════════════════════════════════════╝
    """)


def step1_generate_data(config: FullConfig):
    """Step 1: Generate synthetic training data."""
    print("\n" + "=" * 60)
    print("STEP 1: Generating Synthetic Data")
    print("=" * 60)

    generator = SyntheticDatasetGenerator()

    # Pre-training data (mixed ECG + PPG)
    print("  Generating pre-training data (ECG + PPG)...")
    pretrain_signals, pretrain_types = generator.generate_pretraining_dataset(
        n_ecg=500, n_ppg=200,
    )
    print(f"  → Pre-training: {pretrain_signals.shape[0]} signals, shape: {pretrain_signals.shape}")

    # Arrhythmia dataset
    print("  Generating arrhythmia dataset...")
    arr_signals, arr_labels = generator.generate_arrhythmia_dataset(n_samples_per_class=100)
    print(f"  → Arrhythmia: {arr_signals.shape[0]} signals, {len(np.unique(arr_labels))} classes")

    # Sleep apnea dataset
    print("  Generating sleep apnea dataset...")
    apnea_signals, apnea_labels = generator.generate_apnea_dataset(n_samples_per_class=100)
    print(f"  → Sleep Apnea: {apnea_signals.shape[0]} signals, {len(np.unique(apnea_labels))} classes")

    return {
        "pretrain": (pretrain_signals, pretrain_types),
        "arrhythmia": (arr_signals, arr_labels),
        "sleep_apnea": (apnea_signals, apnea_labels),
    }


def step2_pretrain(model, data, config: FullConfig, n_epochs: int = 5):
    """Step 2: Self-supervised pre-training."""
    print("\n" + "=" * 60)
    print("STEP 2: Self-Supervised Pre-training")
    print("=" * 60)

    signals, signal_types = data
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # Create pre-training dataset
    augmentation = SignalAugmentation(config.augmentation)
    dataset = BioSignalDataset(
        signals, signal_types=signal_types,
        augmentation=augmentation,
        mode="pretrain",
        sample_rate=config.signal.ecg_sample_rate,
    )
    dataloader = torch.utils.data.DataLoader(
        dataset, batch_size=config.pretrain.batch_size,
        shuffle=True, num_workers=0, drop_last=True,
    )

    print(f"  Device: {device}")
    print(f"  Dataset size: {len(dataset)}")
    print(f"  Batch size: {config.pretrain.batch_size}")
    print(f"  Model parameters: {sum(p.numel() for p in model.parameters()):,}")

    # Pre-train
    pretrainer = PreTrainer(model, config.pretrain, device=device)
    losses = pretrainer.train(dataloader, n_epochs=n_epochs)

    return model, losses


def step3_finetune(model, data, task_name, class_names, config: FullConfig, n_epochs: int = 10):
    """Step 3: Fine-tune for disease prediction."""
    print("\n" + "=" * 60)
    print(f"STEP 3: Fine-tuning for {task_name}")
    print("=" * 60)

    signals, labels = data
    device = "cuda" if torch.cuda.is_available() else "cpu"
    n_classes = len(class_names)

    # Create dataloaders with augmentation
    train_loader, val_loader, test_loader = create_dataloaders(
        signals, labels,
        augmentation_config=config.augmentation,
        batch_size=config.finetune.batch_size,
        val_ratio=0.15,
        test_ratio=0.15,
        num_workers=0,
        balanced_sampling=True,
    )

    print(f"  Train: {len(train_loader.dataset)}, Val: {len(val_loader.dataset)}, Test: {len(test_loader.dataset)}")

    # Compute class weights
    _, counts = np.unique(labels, return_counts=True)
    class_weights = torch.FloatTensor(1.0 / counts)
    class_weights = class_weights / class_weights.sum()

    # Fine-tune
    finetuner = FineTuner(
        model, task_name, n_classes, config.finetune,
        device=device, class_weights=class_weights,
    )
    history = finetuner.train(train_loader, val_loader, n_epochs=n_epochs)

    return model, test_loader, history


def step4_evaluate(model, test_loader, class_names, task_name, config: FullConfig):
    """Step 4: Evaluate and generate comprehensive metrics."""
    print("\n" + "=" * 60)
    print(f"STEP 4: Evaluation - {task_name}")
    print("=" * 60)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    evaluator = ModelEvaluator(model, device=device)

    # Run predictions
    results = evaluator.predict(test_loader)

    # Generate evaluation summary
    summary = evaluator.generate_evaluation_summary(results, class_names, task_name)

    # Print report
    print(f"\n{summary['classification_report']}")
    print(f"\nConfusion Matrix:")
    print(summary['confusion_matrix'])
    print(f"\nAUROC: {results.get('auroc', 'N/A')}")

    return summary


def step5_llm_interpretation(summary, config: FullConfig):
    """Step 5: Generate LLM-powered clinical interpretation."""
    print("\n" + "=" * 60)
    print("STEP 5: LLM Clinical Interpretation")
    print("=" * 60)

    interpreter = ClinicalInterpreter(config.llm)

    # Generate local (rule-based) report
    print("\n📝 Local Clinical Report:")
    local_report = interpreter.generate_report_local(summary)
    print(local_report)

    # Generate API call code for LLM-based report
    print("\n📡 LLM API Integration:")
    print("-" * 40)
    api_payload = interpreter.generate_report_prompt(summary)
    print(f"  Model: {api_payload['model']}")
    print(f"  Prompt length: {len(api_payload['messages'][0]['content'])} chars")

    # Generate code snippet for API call
    api_code = interpreter.generate_api_call_code(summary)
    print("\n  To generate LLM-powered clinical report, run the following code")
    print("  (requires ANTHROPIC_API_KEY):")
    print("-" * 40)
    print(api_code)

    # Save API payload for later use
    with open("llm_api_payload.json", "w") as f:
        json.dump(api_payload, f, indent=2)
    print("  API payload saved to: llm_api_payload.json")

    return local_report, api_payload


def main():
    """Run the complete pipeline."""
    print_banner()

    # Configuration
    config = FullConfig()
    config.device = "cuda" if torch.cuda.is_available() else "cpu"
    set_seed(config.seed)

    print(f"Device: {config.device}")
    print(f"PyTorch version: {torch.__version__}")

    # ── Step 1: Data Generation ──
    datasets = step1_generate_data(config)

    # ── Step 2: Build & Pre-train Foundation Model ──
    model = BioSignalFoundationModel(
        n_channels=1,
        patch_size=config.patch.patch_size,
        stride=config.patch.stride,
        embed_dim=config.transformer.embed_dim,
        n_layers=config.transformer.n_layers,
        n_heads=config.transformer.n_heads,
        ffn_dim=config.transformer.ffn_dim,
        dropout=config.transformer.dropout,
        max_seq_len=config.transformer.max_seq_len,
    )

    summary_info = model.get_model_summary()
    print(f"\nModel Summary:")
    for k, v in summary_info.items():
        print(f"  {k}: {v:,}" if isinstance(v, int) else f"  {k}: {v}")

    # Pre-train (few epochs for demo)
    model, pretrain_losses = step2_pretrain(
        model, datasets["pretrain"], config, n_epochs=3,
    )

    # ── Step 3: Fine-tune for Arrhythmia Detection ──
    model, arr_test_loader, arr_history = step3_finetune(
        model,
        datasets["arrhythmia"],
        task_name="arrhythmia",
        class_names=config.task.arrhythmia_classes,
        config=config,
        n_epochs=5,
    )

    # ── Step 4: Evaluate ──
    arr_summary = step4_evaluate(
        model, arr_test_loader, config.task.arrhythmia_classes, "arrhythmia", config,
    )

    # ── Step 5: LLM Clinical Interpretation ──
    report, api_payload = step5_llm_interpretation(arr_summary, config)

    # ── Also demonstrate Sleep Apnea task ──
    print("\n\n" + "🔄" * 30)
    print("Running Sleep Apnea Detection (PPG-based)...")
    print("🔄" * 30)

    # Reset model for new task
    model_apnea = BioSignalFoundationModel(
        n_channels=1,
        patch_size=config.patch.patch_size,
        stride=config.patch.stride,
        embed_dim=config.transformer.embed_dim,
        n_layers=config.transformer.n_layers,
        n_heads=config.transformer.n_heads,
        ffn_dim=config.transformer.ffn_dim,
        dropout=config.transformer.dropout,
        max_seq_len=config.transformer.max_seq_len,
    )

    model_apnea, apnea_test_loader, apnea_history = step3_finetune(
        model_apnea,
        datasets["sleep_apnea"],
        task_name="sleep_apnea",
        class_names=config.task.apnea_classes,
        config=config,
        n_epochs=5,
    )

    apnea_summary = step4_evaluate(
        model_apnea, apnea_test_loader, config.task.apnea_classes, "sleep_apnea", config,
    )
    step5_llm_interpretation(apnea_summary, config)

    # ── Final Summary ──
    print("\n\n" + "=" * 60)
    print("🏁 PIPELINE COMPLETE")
    print("=" * 60)
    print(f"""
Summary:
  ✅ Pre-training: MSM + Contrastive Learning on {len(datasets['pretrain'][0])} signals
  ✅ Arrhythmia Detection: {arr_summary['overall_accuracy']:.1%} accuracy (5 classes)
  ✅ Sleep Apnea Detection: {apnea_summary['overall_accuracy']:.1%} accuracy (3 classes)
  ✅ LLM Clinical Reports: Generated (local + API payload)

Output Files:
  📄 best_pretrain.pt       - Pre-trained model weights
  📄 best_arrhythmia.pt     - Arrhythmia detection model
  📄 best_sleep_apnea.pt    - Sleep apnea detection model
  📄 llm_api_payload.json   - LLM API request payload

To generate LLM clinical reports:
  1. Set ANTHROPIC_API_KEY environment variable
  2. pip install anthropic
  3. Run the generated API call code
    """)


if __name__ == "__main__":
    main()
