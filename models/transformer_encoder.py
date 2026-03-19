"""
Transformer Encoder for Biosignal Foundation Model.
Includes pre-norm architecture, rotary position encoding option,
and attention map extraction for interpretability.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Tuple


class FeedForward(nn.Module):
    """FFN with GELU activation and optional gating (SwiGLU-style)."""

    def __init__(self, embed_dim: int, ffn_dim: int, dropout: float = 0.1, use_gating: bool = False):
        super().__init__()
        self.use_gating = use_gating
        if use_gating:
            self.w1 = nn.Linear(embed_dim, ffn_dim, bias=False)
            self.w2 = nn.Linear(ffn_dim, embed_dim, bias=False)
            self.w3 = nn.Linear(embed_dim, ffn_dim, bias=False)
        else:
            self.fc1 = nn.Linear(embed_dim, ffn_dim)
            self.fc2 = nn.Linear(ffn_dim, embed_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.use_gating:
            return self.dropout(self.w2(F.silu(self.w1(x)) * self.w3(x)))
        else:
            return self.dropout(self.fc2(F.gelu(self.fc1(x))))


class MultiHeadSelfAttention(nn.Module):
    """Multi-head self attention with optional attention map return."""

    def __init__(self, embed_dim: int, n_heads: int, attn_dropout: float = 0.1):
        super().__init__()
        assert embed_dim % n_heads == 0
        self.n_heads = n_heads
        self.head_dim = embed_dim // n_heads
        self.scale = self.head_dim ** -0.5

        self.qkv = nn.Linear(embed_dim, 3 * embed_dim, bias=False)
        self.proj = nn.Linear(embed_dim, embed_dim)
        self.attn_dropout = nn.Dropout(attn_dropout)

    def forward(
        self,
        x: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
        return_attn: bool = False,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        B, N, D = x.shape
        qkv = self.qkv(x).reshape(B, N, 3, self.n_heads, self.head_dim)
        qkv = qkv.permute(2, 0, 3, 1, 4)  # (3, B, H, N, head_dim)
        q, k, v = qkv.unbind(0)

        attn = (q @ k.transpose(-2, -1)) * self.scale  # (B, H, N, N)

        if mask is not None:
            attn = attn.masked_fill(mask.unsqueeze(1).unsqueeze(2), float("-inf"))

        attn_weights = F.softmax(attn, dim=-1)
        attn_weights = self.attn_dropout(attn_weights)

        out = (attn_weights @ v).transpose(1, 2).reshape(B, N, D)
        out = self.proj(out)

        if return_attn:
            return out, attn_weights
        return out, None


class TransformerBlock(nn.Module):
    """Pre-norm Transformer block."""

    def __init__(
        self,
        embed_dim: int = 768,
        n_heads: int = 12,
        ffn_dim: int = 3072,
        dropout: float = 0.1,
        attn_dropout: float = 0.1,
        use_gating: bool = False,
        layer_scale_init: float = 1e-4,
    ):
        super().__init__()
        self.norm1 = nn.LayerNorm(embed_dim)
        self.attn = MultiHeadSelfAttention(embed_dim, n_heads, attn_dropout)
        self.norm2 = nn.LayerNorm(embed_dim)
        self.ffn = FeedForward(embed_dim, ffn_dim, dropout, use_gating)
        self.dropout = nn.Dropout(dropout)

        # Layer scale (from CaiT/DeiT-III)
        self.layer_scale_1 = nn.Parameter(
            layer_scale_init * torch.ones(embed_dim)
        )
        self.layer_scale_2 = nn.Parameter(
            layer_scale_init * torch.ones(embed_dim)
        )

    def forward(
        self,
        x: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
        return_attn: bool = False,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        # Self-attention with pre-norm + layer scale + residual
        normed = self.norm1(x)
        attn_out, attn_weights = self.attn(normed, mask, return_attn)
        x = x + self.dropout(self.layer_scale_1 * attn_out)

        # FFN with pre-norm + layer scale + residual
        x = x + self.dropout(self.layer_scale_2 * self.ffn(self.norm2(x)))

        return x, attn_weights


class TransformerEncoder(nn.Module):
    """
    Full Transformer Encoder stack.

    Features:
    - Pre-norm architecture for stable training
    - Layer scale for better gradient flow
    - Optional SwiGLU gating in FFN
    - Attention map extraction for interpretability
    - Stochastic depth (drop path) for regularization
    """

    def __init__(
        self,
        n_layers: int = 12,
        n_heads: int = 12,
        embed_dim: int = 768,
        ffn_dim: int = 3072,
        dropout: float = 0.1,
        attn_dropout: float = 0.1,
        use_gating: bool = False,
        stochastic_depth_rate: float = 0.1,
    ):
        super().__init__()
        self.n_layers = n_layers

        # Stochastic depth rates (linearly increasing)
        dpr = [x.item() for x in torch.linspace(0, stochastic_depth_rate, n_layers)]

        self.layers = nn.ModuleList([
            TransformerBlock(
                embed_dim=embed_dim,
                n_heads=n_heads,
                ffn_dim=ffn_dim,
                dropout=dropout + dpr[i],  # progressive dropout
                attn_dropout=attn_dropout,
                use_gating=use_gating,
            )
            for i in range(n_layers)
        ])

        self.final_norm = nn.LayerNorm(embed_dim)

    def forward(
        self,
        x: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
        return_all_attn: bool = False,
        return_all_hidden: bool = False,
    ) -> dict:
        """
        Args:
            x: (B, N, D) patch embeddings
            mask: (B, N) boolean mask (True = masked position)
            return_all_attn: return attention maps from all layers
            return_all_hidden: return hidden states from all layers

        Returns:
            dict with keys:
            - 'last_hidden': (B, N, D) final hidden states
            - 'cls_output': (B, D) CLS token output (if present)
            - 'all_hidden': list of (B, N, D) per layer (if requested)
            - 'all_attn': list of (B, H, N, N) per layer (if requested)
        """
        all_hidden = []
        all_attn = []

        for layer in self.layers:
            x, attn_weights = layer(x, mask, return_attn=return_all_attn)
            if return_all_hidden:
                all_hidden.append(x)
            if return_all_attn and attn_weights is not None:
                all_attn.append(attn_weights)

        x = self.final_norm(x)

        output = {
            "last_hidden": x,
            "cls_output": x[:, 0],  # CLS token
        }
        if return_all_hidden:
            output["all_hidden"] = all_hidden
        if return_all_attn:
            output["all_attn"] = all_attn

        return output
