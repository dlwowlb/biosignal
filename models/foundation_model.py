"""
ECG Foundation Model — 1D Patch Transformer.
가변 길이 지원: 10초 segment(100 patches)와 1초 beat(10 patches) 모두 동작.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Dict, Tuple

import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models.patch_embedding import PatchEmbedding
from models.transformer_encoder import TransformerEncoder
from models.task_heads import ClassificationHead


class MaskedSignalDecoder(nn.Module):
    def __init__(self, embed_dim: int = 768, patch_size: int = 50, n_channels: int = 1):
        super().__init__()
        self.decoder = nn.Sequential(
            nn.LayerNorm(embed_dim),
            nn.Linear(embed_dim, embed_dim // 2),
            nn.GELU(),
            nn.Linear(embed_dim // 2, patch_size * n_channels),
        )
        self.patch_size = patch_size

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.decoder(x)


class ECGFoundationModel(nn.Module):
    """
    ECG Foundation Model — 1D Patch Transformer.

    가변 길이:
      Pre-training:         (B, 1, 5000) → 100 patches
      Segment fine-tuning:  (B, 1, 5000) → 100 patches
      Beat fine-tuning:     (B, 1, 500)  → 10 patches
      같은 backbone이 모든 길이에서 동작.
    """

    def __init__(
        self,
        patch_size: int = 50,
        stride: int = 50,
        embed_dim: int = 768,
        n_layers: int = 12,
        n_heads: int = 12,
        ffn_dim: int = 3072,
        dropout: float = 0.1,
        attn_dropout: float = 0.1,
        max_seq_len: int = 512,
    ):
        super().__init__()
        self.embed_dim = embed_dim
        self.patch_size = patch_size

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

        # Pre-training components
        self.mask_token = nn.Parameter(torch.randn(1, 1, embed_dim) * 0.02)
        self.decoder = MaskedSignalDecoder(embed_dim, patch_size, 1)
        self.contrastive_proj = nn.Sequential(
            nn.Linear(embed_dim, embed_dim),
            nn.GELU(),
            nn.Linear(embed_dim, 256),
        )

        # Task head (set during fine-tuning)
        self.task_head = None
        self.current_task = None

        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            nn.init.trunc_normal_(m.weight, std=0.02)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.LayerNorm):
            nn.init.ones_(m.weight)
            nn.init.zeros_(m.bias)

    # ── Pre-training ──
    def create_mask(self, n_patches, mask_ratio=0.75, device="cpu"):
        n_mask = int(n_patches * mask_ratio)
        noise = torch.rand(n_patches, device=device)
        ids_shuffle = torch.argsort(noise)
        ids_restore = torch.argsort(ids_shuffle)
        mask = torch.ones(n_patches, device=device)
        mask[:n_mask] = 0
        mask = mask[ids_restore]
        return mask.bool(), ids_restore

    def forward_pretrain(self, x: torch.Tensor, mask_ratio: float = 0.75):
        B = x.size(0)
        embeddings = self.patch_embed(x)
        cls_token = embeddings[:, :1]
        patch_tokens = embeddings[:, 1:]
        N = patch_tokens.size(1)

        masks = []
        for b in range(B):
            mask, _ = self.create_mask(N, mask_ratio, x.device)
            masks.append(mask)
        mask = torch.stack(masks)

        mask_expanded = mask.unsqueeze(-1).expand_as(patch_tokens)
        masked_tokens = torch.where(
            mask_expanded, patch_tokens, self.mask_token.expand_as(patch_tokens)
        )

        encoder_input = torch.cat([cls_token, masked_tokens], dim=1)
        enc_output = self.encoder(encoder_input)
        hidden = enc_output["last_hidden"][:, 1:]

        pred_patches = self.decoder(hidden)
        target_patches = x.unfold(dimension=2, size=self.patch_size, step=self.patch_size)
        target_patches = target_patches.permute(0, 2, 1, 3).reshape(B, N, -1)

        mask_inv = ~mask
        recon_loss = F.mse_loss(
            pred_patches[mask_inv.unsqueeze(-1).expand_as(pred_patches)],
            target_patches[mask_inv.unsqueeze(-1).expand_as(target_patches)],
        )

        cls_proj = self.contrastive_proj(enc_output["cls_output"])
        cls_proj = F.normalize(cls_proj, dim=-1)

        return {
            "recon_loss": recon_loss,
            "cls_projection": cls_proj,
            "mask": mask,
        }

    # ── Fine-tuning ──
    def set_task(self, task_name: str, n_classes: int = None):
        if n_classes is None:
            raise ValueError("n_classes must be specified")
        self.task_head = ClassificationHead(
            embed_dim=self.embed_dim, n_classes=n_classes, use_pooling="attention",
        )
        self.current_task = task_name

    def freeze_backbone(self):
        for param in self.patch_embed.parameters():
            param.requires_grad = False
        for param in self.encoder.parameters():
            param.requires_grad = False

    def unfreeze_backbone(self):
        for param in self.patch_embed.parameters():
            param.requires_grad = True
        for param in self.encoder.parameters():
            param.requires_grad = True

    def forward_finetune(self, x: torch.Tensor) -> torch.Tensor:
        assert self.task_head is not None, "Call set_task() first"
        embeddings = self.patch_embed(x)
        enc_output = self.encoder(embeddings)
        return self.task_head(enc_output["last_hidden"], enc_output["cls_output"])

    # ── Feature Extraction ──
    def extract_features(self, x: torch.Tensor, return_attention: bool = False):
        embeddings = self.patch_embed(x)
        enc_output = self.encoder(embeddings, return_all_attn=return_attention, return_all_hidden=True)

        features = {
            "cls_features": enc_output["cls_output"],
            "patch_features": enc_output["last_hidden"][:, 1:],
        }
        if return_attention:
            features["attention_maps"] = enc_output.get("all_attn", [])
        if self.task_head is not None:
            logits = self.task_head(enc_output["last_hidden"], enc_output["cls_output"])
            features["prediction"] = logits
            features["probabilities"] = F.softmax(logits, dim=-1)
        return features

    def forward(self, x, mode="finetune", **kwargs):
        if mode == "pretrain":
            return self.forward_pretrain(x, **kwargs)
        elif mode == "finetune":
            return self.forward_finetune(x)
        elif mode == "extract":
            return self.extract_features(x, **kwargs)
        raise ValueError(f"Unknown mode: {mode}")

    def get_model_summary(self):
        total = sum(p.numel() for p in self.parameters())
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        return {
            "total_parameters": total,
            "trainable_parameters": trainable,
            "frozen_parameters": total - trainable,
            "embed_dim": self.embed_dim,
            "n_layers": self.encoder.n_layers,
            "current_task": self.current_task,
        }


# Backward compatibility
BioSignalFoundationModel = ECGFoundationModel