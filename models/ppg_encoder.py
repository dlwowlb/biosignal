"""
PPG Encoder — ECG Foundation Model과 동일한 1D Patch Transformer 구조.

ECG backbone (frozen) 과 같은 embed_dim을 사용해야
Contrastive projection space에서 직접 비교 가능.

입력: (B, 1, 3750)  — 30초 @ 125Hz PPG
패치: patch_size=50, stride=50 → 75 patches
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models.patch_embedding import PatchEmbedding
from models.transformer_encoder import TransformerEncoder


class PPGEncoder(nn.Module):
    """
    PPG Encoder — ECG Foundation Model과 동일한 아키텍처.

    ECG backbone과 같은 embed_dim/n_heads를 사용해야
    Contrastive alignment이 자연스럽게 동작함.

    Args:
        patch_size:  패치 크기 (ECG와 동일하게 50)
        stride:      stride (non-overlapping)
        embed_dim:   ECG backbone과 동일해야 함 (default 256)
        n_layers:    transformer 레이어 수 (lightweight: 4)
        n_heads:     attention heads (ECG backbone과 동일)
        proj_dim:    contrastive projection 차원 (ECG backbone의 contrastive_proj와 동일: 256)
        max_seq_len: 최대 패치 수 (3750/50=75 < 512)
    """

    def __init__(
        self,
        patch_size: int = 50,
        stride: int = 50,
        embed_dim: int = 256,
        n_layers: int = 4,
        n_heads: int = 8,
        ffn_dim: int = 1024,
        dropout: float = 0.1,
        attn_dropout: float = 0.1,
        proj_dim: int = 256,
        max_seq_len: int = 512,
    ):
        super().__init__()
        self.embed_dim = embed_dim
        self.patch_size = patch_size
        self.proj_dim = proj_dim

        self.patch_embed = PatchEmbedding(
            n_channels=1,
            patch_size=patch_size,
            stride=stride,
            embed_dim=embed_dim,
            use_cls_token=True,
            max_seq_len=max_seq_len,
        )

        self.encoder = TransformerEncoder(
            n_layers=n_layers,
            n_heads=n_heads,
            embed_dim=embed_dim,
            ffn_dim=ffn_dim,
            dropout=dropout,
            attn_dropout=attn_dropout,
        )

        # Contrastive projection head — same dimension as ECG backbone's contrastive_proj
        self.contrastive_proj = nn.Sequential(
            nn.Linear(embed_dim, embed_dim),
            nn.GELU(),
            nn.Linear(embed_dim, proj_dim),
        )

        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            nn.init.trunc_normal_(m.weight, std=0.02)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.LayerNorm):
            nn.init.ones_(m.weight)
            nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor) -> dict:
        """
        Args:
            x: (B, 1, L) PPG signal

        Returns:
            dict with:
              'cls_features':     (B, embed_dim)  — raw CLS token
              'patch_features':   (B, N, embed_dim) — patch tokens
              'projection':       (B, proj_dim)   — L2-normalized contrastive embedding
        """
        embeddings = self.patch_embed(x)           # (B, N+1, D)
        enc_out = self.encoder(embeddings)

        cls = enc_out["cls_output"]                # (B, D)
        patches = enc_out["last_hidden"][:, 1:]    # (B, N, D)

        proj = self.contrastive_proj(cls)          # (B, proj_dim)
        proj = F.normalize(proj, dim=-1)

        return {
            "cls_features":   cls,
            "patch_features": patches,
            "projection":     proj,
        }

    def get_model_summary(self):
        total = sum(p.numel() for p in self.parameters())
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        return {
            "total_parameters": total,
            "trainable_parameters": trainable,
            "embed_dim": self.embed_dim,
            "n_layers": self.encoder.n_layers,
        }
