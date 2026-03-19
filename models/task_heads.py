"""
Task-specific heads for disease prediction.
Each head takes the foundation model's output and produces task-specific predictions.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional


class ClassificationHead(nn.Module):
    """Generic classification head with optional MLP layers."""

    def __init__(
        self,
        embed_dim: int = 768,
        n_classes: int = 5,
        hidden_dim: int = 256,
        dropout: float = 0.3,
        use_pooling: str = "cls",  # "cls", "mean", "attention"
    ):
        super().__init__()
        self.use_pooling = use_pooling

        if use_pooling == "attention":
            self.attn_pool = nn.Sequential(
                nn.Linear(embed_dim, 1),
                nn.Softmax(dim=1),
            )

        self.head = nn.Sequential(
            nn.LayerNorm(embed_dim),
            nn.Linear(embed_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, n_classes),
        )

    def forward(self, hidden_states: torch.Tensor, cls_output: Optional[torch.Tensor] = None) -> torch.Tensor:
        if self.use_pooling == "cls" and cls_output is not None:
            pooled = cls_output
        elif self.use_pooling == "mean":
            pooled = hidden_states.mean(dim=1)
        elif self.use_pooling == "attention":
            weights = self.attn_pool(hidden_states)  # (B, N, 1)
            pooled = (hidden_states * weights).sum(dim=1)  # (B, D)
        else:
            pooled = cls_output if cls_output is not None else hidden_states[:, 0]

        return self.head(pooled)


class RegressionHead(nn.Module):
    """Regression head for continuous targets (e.g., HRV metrics)."""

    def __init__(self, embed_dim: int = 768, n_targets: int = 4, hidden_dim: int = 256, dropout: float = 0.3):
        super().__init__()
        self.head = nn.Sequential(
            nn.LayerNorm(embed_dim),
            nn.Linear(embed_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, n_targets),
        )

    def forward(self, cls_output: torch.Tensor) -> torch.Tensor:
        return self.head(cls_output)


class ArrhythmiaHead(ClassificationHead):
    """5-class arrhythmia detection: Normal, AFib, AV Block, LBBB, RBBB."""
    def __init__(self, embed_dim: int = 768):
        super().__init__(embed_dim=embed_dim, n_classes=5, hidden_dim=256, use_pooling="attention")


class AFibHead(ClassificationHead):
    """Binary AF detection: Normal vs AFib."""
    def __init__(self, embed_dim: int = 768):
        super().__init__(embed_dim=embed_dim, n_classes=2, hidden_dim=128, use_pooling="cls")


class HeartFailureHead(ClassificationHead):
    """3-class heart failure: Normal, HFrEF, HFpEF."""
    def __init__(self, embed_dim: int = 768):
        super().__init__(embed_dim=embed_dim, n_classes=3, hidden_dim=256, use_pooling="attention")


class SleepApneaHead(ClassificationHead):
    """3-class sleep apnea from PPG: Normal, Obstructive, Central."""
    def __init__(self, embed_dim: int = 768):
        super().__init__(embed_dim=embed_dim, n_classes=3, hidden_dim=256, use_pooling="attention")


class HRVHead(RegressionHead):
    """HRV metric regression: SDNN, RMSSD, pNN50, LF/HF ratio."""
    def __init__(self, embed_dim: int = 768):
        super().__init__(embed_dim=embed_dim, n_targets=4, hidden_dim=256)


class MultiTaskHead(nn.Module):
    """
    Multi-task head that can perform multiple predictions simultaneously.
    Useful for joint training on multiple related tasks.
    """

    def __init__(self, embed_dim: int = 768, task_configs: dict = None):
        super().__init__()
        if task_configs is None:
            task_configs = {
                "arrhythmia": {"type": "classification", "n_classes": 5},
                "af": {"type": "classification", "n_classes": 2},
                "hrv": {"type": "regression", "n_targets": 4},
            }

        self.heads = nn.ModuleDict()
        for task_name, config in task_configs.items():
            if config["type"] == "classification":
                self.heads[task_name] = ClassificationHead(
                    embed_dim=embed_dim,
                    n_classes=config["n_classes"],
                    use_pooling="attention",
                )
            elif config["type"] == "regression":
                self.heads[task_name] = RegressionHead(
                    embed_dim=embed_dim,
                    n_targets=config["n_targets"],
                )

    def forward(self, hidden_states: torch.Tensor, cls_output: torch.Tensor) -> dict:
        outputs = {}
        for task_name, head in self.heads.items():
            if isinstance(head, ClassificationHead):
                outputs[task_name] = head(hidden_states, cls_output)
            else:
                outputs[task_name] = head(cls_output)
        return outputs
