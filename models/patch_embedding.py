"""
Patch Embedding for 1D Biosignals
Converts raw ECG/PPG signals into sequences of patch embeddings.
Supports multi-lead ECG and single-channel PPG.
"""
import math
import torch
import torch.nn as nn


class SinusoidalPositionalEncoding(nn.Module):
    """Fixed sinusoidal positional encoding."""

    def __init__(self, d_model: int, max_len: int = 512):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model)
        )
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe.unsqueeze(0))  # (1, max_len, d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.pe[:, : x.size(1)]


class PatchEmbedding(nn.Module):
    """
    1D Signal Patch Embedding.

    Takes a raw signal of shape (B, C, L) where:
    - B = batch size
    - C = number of channels (leads)
    - L = signal length in samples

    Outputs patch embeddings of shape (B, N, D) where:
    - N = number of patches
    - D = embedding dimension
    """

    def __init__(
        self,
        n_channels: int = 1,
        patch_size: int = 50,
        stride: int = 50,
        embed_dim: int = 768,
        use_cls_token: bool = True,
        max_seq_len: int = 512,
    ):
        super().__init__()
        self.patch_size = patch_size
        self.stride = stride
        self.embed_dim = embed_dim
        self.use_cls_token = use_cls_token
        self.n_channels = n_channels

        # Patch projection: Conv1d for efficient patch extraction + linear projection
        self.patch_proj = nn.Conv1d(
            in_channels=n_channels,
            out_channels=embed_dim,
            kernel_size=patch_size,
            stride=stride,
            bias=False,
        )
        self.norm = nn.LayerNorm(embed_dim)

        # CLS token
        if use_cls_token:
            self.cls_token = nn.Parameter(torch.randn(1, 1, embed_dim) * 0.02)

        # Hybrid positional encoding: learnable + sinusoidal
        self.learnable_pos = nn.Parameter(
            torch.randn(1, max_seq_len + 1, embed_dim) * 0.02
        )
        self.sinusoidal_pos = SinusoidalPositionalEncoding(embed_dim, max_seq_len + 1)
        self.pos_mix = nn.Parameter(torch.tensor(0.5))

    def compute_n_patches(self, signal_length: int) -> int:
        return (signal_length - self.patch_size) // self.stride + 1

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (B, C, L) raw ECG signal (가변 길이 지원)
        Returns:
            embeddings: (B, N+1, D) with CLS token
        """
        B = x.size(0)

        # Patch projection
        patches = self.patch_proj(x)        # (B, D, N)
        patches = patches.transpose(1, 2)   # (B, N, D)
        patches = self.norm(patches)

        # Prepend CLS token
        if self.use_cls_token:
            cls_tokens = self.cls_token.expand(B, -1, -1)
            patches = torch.cat([cls_tokens, patches], dim=1)  # (B, N+1, D)

        # Hybrid positional encoding (가변 길이: N에 맞춰 슬라이싱)
        N = patches.size(1)
        alpha = torch.sigmoid(self.pos_mix)
        pos_encoding = (
            alpha * self.learnable_pos[:, :N]
            + (1 - alpha) * self.sinusoidal_pos.pe[:, :N]
        )
        patches = patches + pos_encoding

        return patches


class MultiLeadPatchEmbedding(nn.Module):
    """
    Multi-lead ECG patch embedding.
    Processes each lead independently then fuses with cross-lead attention.
    """

    def __init__(
        self,
        n_leads: int = 12,
        patch_size: int = 50,
        stride: int = 50,
        embed_dim: int = 768,
        max_seq_len: int = 512,
    ):
        super().__init__()
        self.n_leads = n_leads
        self.embed_dim = embed_dim

        # Per-lead patch embedding
        self.lead_embeddings = nn.ModuleList([
            PatchEmbedding(
                n_channels=1,
                patch_size=patch_size,
                stride=stride,
                embed_dim=embed_dim,
                use_cls_token=False,
                max_seq_len=max_seq_len,
            )
            for _ in range(n_leads)
        ])

        # Cross-lead fusion
        self.cross_lead_attn = nn.MultiheadAttention(
            embed_dim=embed_dim,
            num_heads=8,
            dropout=0.1,
            batch_first=True,
        )
        self.fusion_norm = nn.LayerNorm(embed_dim)
        self.cls_token = nn.Parameter(torch.randn(1, 1, embed_dim) * 0.02)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (B, n_leads, L) multi-lead ECG
        Returns:
            fused: (B, N+1, D) fused multi-lead embeddings with CLS token
        """
        B = x.size(0)
        lead_outputs = []

        for i in range(self.n_leads):
            lead_signal = x[:, i:i+1, :]   # (B, 1, L)
            lead_embed = self.lead_embeddings[i](
                lead_signal, signal_type=0, channel_idx=i
            )  # (B, N, D)
            lead_outputs.append(lead_embed)

        # Stack and average across leads as initial fusion
        stacked = torch.stack(lead_outputs, dim=2)  # (B, N, n_leads, D)
        fused = stacked.mean(dim=2)                  # (B, N, D)

        # Cross-lead attention refinement
        all_leads = torch.cat(lead_outputs, dim=1)   # (B, N*n_leads, D)
        attended, _ = self.cross_lead_attn(fused, all_leads, all_leads)
        fused = self.fusion_norm(fused + attended)

        # Prepend CLS token
        cls_tokens = self.cls_token.expand(B, -1, -1)
        fused = torch.cat([cls_tokens, fused], dim=1)

        return fused