"""
BioSignal Foundation Model - Configuration
All hyperparameters and settings in one place.
"""
from dataclasses import dataclass, field
from typing import List, Optional


@dataclass
class SignalConfig:
    """Signal processing configuration."""
    ecg_sample_rate: int = 500        # Hz
    ppg_sample_rate: int = 125        # Hz
    signal_length: int = 5000         # samples (10 sec @ 500Hz for ECG)
    ppg_signal_length: int = 1250     # samples (10 sec @ 125Hz for PPG)
    n_leads: int = 12                 # 12-lead ECG (1 for single-lead / PPG)
    normalize: bool = True


@dataclass
class PatchConfig:
    """Patch embedding configuration."""
    patch_size: int = 50              # samples per patch
    stride: int = 50                  # non-overlapping by default
    embed_dim: int = 768              # patch embedding dimension
    use_cls_token: bool = True


@dataclass
class TransformerConfig:
    """Transformer encoder configuration."""
    n_layers: int = 12
    n_heads: int = 12
    embed_dim: int = 768
    ffn_dim: int = 3072               # 4x embed_dim
    dropout: float = 0.1
    attn_dropout: float = 0.1
    activation: str = "gelu"
    layer_norm_eps: float = 1e-6
    max_seq_len: int = 512            # max number of patches


@dataclass
class PretrainConfig:
    """Self-supervised pre-training configuration."""
    mask_ratio: float = 0.75          # 75% masking (MAE-style)
    temperature: float = 0.07         # contrastive learning temperature
    lambda_recon: float = 1.0         # reconstruction loss weight
    lambda_contrast: float = 0.5      # contrastive loss weight
    learning_rate: float = 1.5e-4
    weight_decay: float = 0.05
    warmup_epochs: int = 10
    max_epochs: int = 200
    batch_size: int = 256
    use_mixed_precision: bool = True


@dataclass
class FinetuneConfig:
    """Fine-tuning configuration."""
    learning_rate: float = 1e-4
    weight_decay: float = 0.01
    max_epochs: int = 50
    batch_size: int = 128
    freeze_backbone_epochs: int = 5   # freeze backbone for first N epochs
    label_smoothing: float = 0.1
    early_stopping_patience: int = 10


@dataclass
class AugmentationConfig:
    """Data augmentation configuration (ECG-safe 3가지만)."""
    p_noise: float = 0.5              # Gaussian noise probability
    p_scale: float = 0.5              # Amplitude scaling probability
    noise_std: float = 0.05           # Gaussian noise standard deviation
    scale_range: tuple = (0.8, 1.2)   # Amplitude scaling range


@dataclass
class TaskConfig:
    """Task-specific configuration."""
    # Arrhythmia detection
    arrhythmia_classes: List[str] = field(
        default_factory=lambda: ["Normal", "AFib", "AV_Block", "LBBB", "RBBB"]
    )
    # Atrial fibrillation
    af_classes: List[str] = field(
        default_factory=lambda: ["Normal", "AFib"]
    )
    # Heart failure
    hf_classes: List[str] = field(
        default_factory=lambda: ["Normal", "HFrEF", "HFpEF"]
    )
    # Sleep apnea
    apnea_classes: List[str] = field(
        default_factory=lambda: ["Normal", "Obstructive", "Central"]
    )
    # HRV regression targets
    hrv_targets: List[str] = field(
        default_factory=lambda: ["SDNN", "RMSSD", "pNN50", "LF_HF_ratio"]
    )


@dataclass
class LLMConfig:
    """LLM integration configuration."""
    model: str = "claude-sonnet-4-20250514"
    max_tokens: int = 2048
    temperature: float = 0.3
    system_prompt: str = (
        "You are a clinical cardiology AI assistant. Given biosignal analysis results "
        "including model predictions, confidence scores, and extracted features, "
        "provide a comprehensive clinical interpretation. Include: "
        "1) Summary of findings, 2) Clinical significance, "
        "3) Recommended follow-up actions, 4) Risk assessment. "
        "Use medical terminology appropriately and note any limitations."
    )


@dataclass
class FullConfig:
    """Complete configuration."""
    signal: SignalConfig = field(default_factory=SignalConfig)
    patch: PatchConfig = field(default_factory=PatchConfig)
    transformer: TransformerConfig = field(default_factory=TransformerConfig)
    pretrain: PretrainConfig = field(default_factory=PretrainConfig)
    finetune: FinetuneConfig = field(default_factory=FinetuneConfig)
    augmentation: AugmentationConfig = field(default_factory=AugmentationConfig)
    task: TaskConfig = field(default_factory=TaskConfig)
    llm: LLMConfig = field(default_factory=LLMConfig)
    seed: int = 42
    device: str = "cuda"               # "cuda" or "cpu"
    num_workers: int = 4

    def __post_init__(self):
        # Ensure consistency
        self.patch.embed_dim = self.transformer.embed_dim