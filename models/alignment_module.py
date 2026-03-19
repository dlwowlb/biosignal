"""
ECG-PPG Alignment Module.

핵심 논문 주장:
  "ECG FM의 심장 표현을 동시 기록 데이터로 PPG encoder에 정렬하면,
   PPG downstream에서도 ECG FM의 지식이 전이된다"

구조:
  1. ECG backbone (frozen pretrained ECGFoundationModel)
     → contrastive_proj → L2-normalized ECG embedding
  2. PPG encoder (trainable PPGEncoder)
     → contrastive_proj → L2-normalized PPG embedding
  3. InfoNCE contrastive loss: 같은 (patient, segment)의 ECG-PPG 쌍을 가깝게

선택적 downstream head:
  - BPHead: PPG CLS token → [SBP, DBP] regression
    (BP label이 있을 때 contrastive loss와 함께 jointly 학습)
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Tuple

import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models.foundation_model import ECGFoundationModel
from models.ppg_encoder import PPGEncoder


# ══════════════════════════════════════════════════════════════
#  Blood Pressure Regression Head
# ══════════════════════════════════════════════════════════════

class BPHead(nn.Module):
    """
    PPG feature → [SBP, DBP] regression.

    입력: PPG encoder CLS token (embed_dim)
    출력: (B, 2) — [SBP, DBP] in mmHg
    """

    def __init__(self, embed_dim: int = 256, dropout: float = 0.1):
        super().__init__()
        self.head = nn.Sequential(
            nn.LayerNorm(embed_dim),
            nn.Linear(embed_dim, embed_dim // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(embed_dim // 2, 2),   # [SBP, DBP]
        )
        # 출력 bias를 평균 BP값으로 초기화 → 초기 MSE 폭발 방지
        nn.init.zeros_(self.head[-1].weight)
        self.head[-1].bias.data.fill_(0.0)
        self.head[-1].bias.data[0] = 120.0  # SBP 평균
        self.head[-1].bias.data[1] = 80.0   # DBP 평균

    def forward(self, cls_features: torch.Tensor) -> torch.Tensor:
        return self.head(cls_features)  # (B, 2)


# ══════════════════════════════════════════════════════════════
#  InfoNCE Contrastive Loss
# ══════════════════════════════════════════════════════════════

def info_nce_loss(
    ecg_emb: torch.Tensor,
    ppg_emb: torch.Tensor,
    temperature: float = 0.07,
) -> torch.Tensor:
    """
    Symmetric InfoNCE loss (CLIP-style).

    Args:
        ecg_emb: (B, D) L2-normalized ECG embeddings
        ppg_emb: (B, D) L2-normalized PPG embeddings
        temperature: softmax temperature

    Returns:
        scalar loss — average of ECG→PPG and PPG→ECG cross-entropy
    """
    B = ecg_emb.size(0)

    # Similarity matrix (B, B) — diagonal = positive pairs
    logits = torch.matmul(ecg_emb, ppg_emb.T) / temperature  # (B, B)

    # Symmetric loss
    labels = torch.arange(B, device=ecg_emb.device)
    loss_ecg2ppg = F.cross_entropy(logits,   labels)
    loss_ppg2ecg = F.cross_entropy(logits.T, labels)

    return (loss_ecg2ppg + loss_ppg2ecg) / 2


# ══════════════════════════════════════════════════════════════
#  ABP Waveform Decoder
# ══════════════════════════════════════════════════════════════

class ABPDecoder(nn.Module):
    """
    PPG patch features → ABP 파형 재구성.

    PPG encoder가 혈압 waveform을 직접 예측하도록 학습.
    입력: (B, N, embed_dim) patch features
    출력: (B, 1, N * patch_size) 재구성된 ABP 파형
    """

    def __init__(self, embed_dim: int = 256, patch_size: int = 50):
        super().__init__()
        self.patch_size = patch_size
        self.decoder = nn.Sequential(
            nn.LayerNorm(embed_dim),
            nn.Linear(embed_dim, embed_dim // 2),
            nn.GELU(),
            nn.Linear(embed_dim // 2, patch_size),
        )

    def forward(self, patch_features: torch.Tensor) -> torch.Tensor:
        # patch_features: (B, N, D)
        patches = self.decoder(patch_features)          # (B, N, patch_size)
        B, N, P = patches.shape
        return patches.reshape(B, 1, N * P)             # (B, 1, 3750)


# ══════════════════════════════════════════════════════════════
#  Cross-Attention Alignment Module
# ══════════════════════════════════════════════════════════════

class CrossModalAttention(nn.Module):
    """
    PPG patches가 ECG patches를 cross-attend.

    Q = PPG patch features (B, N_ppg, D)
    K, V = ECG patch features (B, N_ecg, D)
    출력: ECG 정보가 녹아든 enhanced PPG (B, N_ppg, D)
    """

    def __init__(self, embed_dim: int = 256, n_heads: int = 8, dropout: float = 0.1):
        super().__init__()
        self.attn = nn.MultiheadAttention(
            embed_dim=embed_dim,
            num_heads=n_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.norm = nn.LayerNorm(embed_dim)
        self.proj = nn.Sequential(
            nn.Linear(embed_dim, embed_dim),
            nn.GELU(),
            nn.Linear(embed_dim, embed_dim),
        )

    def forward(self, ppg_patches: torch.Tensor, ecg_patches: torch.Tensor) -> torch.Tensor:
        # Q=PPG, K/V=ECG
        attended, _ = self.attn(ppg_patches, ecg_patches, ecg_patches)
        out = self.norm(ppg_patches + attended)   # residual
        return out + self.proj(out)               # FFN residual


# ══════════════════════════════════════════════════════════════
#  Main Alignment Model
# ══════════════════════════════════════════════════════════════

class ECGPPGAlignmentModel(nn.Module):
    """
    ECG-PPG Alignment 모델.

    학습 단계:
      Phase 1 — Alignment: ECG backbone frozen, PPG encoder와 projection만 학습
                           Loss = InfoNCE(ecg_proj, ppg_proj)

      Phase 2 — BP Finetune: PPG encoder + BPHead jointly
                             Loss = α * InfoNCE + β * MSE(bp_pred, bp_label)
                             (선택적: ECG backbone unfreeze)
    """

    def __init__(
        self,
        ecg_backbone: ECGFoundationModel,
        ppg_encoder: PPGEncoder,
        temperature: float = 0.07,
        with_bp_head: bool = True,
        bp_dropout: float = 0.1,
    ):
        super().__init__()
        self.ecg_backbone = ecg_backbone
        self.ppg_encoder = ppg_encoder
        self.temperature = temperature

        embed_dim = ppg_encoder.embed_dim

        # ABP decoder — PPG patch features → ABP 파형 재구성 (Phase 1 핵심)
        self.abp_decoder = ABPDecoder(embed_dim=embed_dim, patch_size=50)

        # Cross-attention: PPG patches → attend ECG patches (ECG context 활용)
        self.cross_attn = nn.ModuleList([
            CrossModalAttention(embed_dim=embed_dim, n_heads=8, dropout=0.1),
        ])
        # Cross-attended PPG → contrastive projection
        self.cross_proj = nn.Sequential(
            nn.LayerNorm(embed_dim),
            nn.Linear(embed_dim, embed_dim),
            nn.GELU(),
            nn.Linear(embed_dim, 256),
        )

        if with_bp_head:
            self.bp_head = BPHead(
                embed_dim=embed_dim,
                dropout=bp_dropout,
            )
        else:
            self.bp_head = None

    # ── ECG backbone 제어 ──

    def freeze_ecg_backbone(self):
        """ECG backbone 완전 동결 (Alignment phase)."""
        for p in self.ecg_backbone.parameters():
            p.requires_grad = False
        print("  [Alignment] ECG backbone frozen.")

    def unfreeze_ecg_backbone(self):
        """ECG backbone 동결 해제 (optional finetune)."""
        for p in self.ecg_backbone.parameters():
            p.requires_grad = True
        print("  [Alignment] ECG backbone unfrozen.")

    def unfreeze_ecg_last_layers(self, n_layers: int = 2):
        """ECG backbone 마지막 n개 레이어 + contrastive_proj만 unfreeze.
        나머지는 frozen 유지 — MIMIC 도메인 적응용.
        """
        for p in self.ecg_backbone.parameters():
            p.requires_grad = False

        layers = self.ecg_backbone.encoder.layers
        for layer in layers[-n_layers:]:
            for p in layer.parameters():
                p.requires_grad = True

        for p in self.ecg_backbone.contrastive_proj.parameters():
            p.requires_grad = True

        trainable = sum(p.numel() for p in self.ecg_backbone.parameters() if p.requires_grad)
        print(f"  [Alignment] ECG backbone: last {n_layers} layers + contrastive_proj unfrozen "
              f"({trainable:,} params trainable)")

    # ── Forward ──

    def forward(
        self,
        ecg: torch.Tensor,
        ppg: torch.Tensor,
        bp_label: Optional[torch.Tensor] = None,
        lambda_contrast: float = 1.0,
        lambda_bp: float = 1.0,
        abp: Optional[torch.Tensor] = None,
    ) -> dict:
        """
        Args:
            ecg:          (B, 1, L_ecg) ECG signal
            ppg:          (B, 1, L_ppg) PPG signal
            bp_label:     (B, 2) [SBP, DBP] or None
            lambda_contrast: weight for contrastive loss
            lambda_bp:    weight for BP regression loss

        Returns:
            dict with keys:
              'loss':          total loss (scalar)
              'loss_contrast': InfoNCE loss
              'loss_bp':       BP MSE loss (0 if no bp_label)
              'ecg_proj':      (B, D) ECG contrastive embedding
              'ppg_proj':      (B, D) PPG contrastive embedding
              'bp_pred':       (B, 2) predicted [SBP, DBP] or None
        """
        # ECG embedding
        ecg_features = self.ecg_backbone.extract_features(ecg)
        ecg_cls = ecg_features["cls_features"]                      # (B, D)
        ecg_patches = ecg_features["patch_features"]                # (B, N_ecg, D)
        ecg_proj = self.ecg_backbone.contrastive_proj(ecg_cls)      # (B, 256)
        ecg_proj = F.normalize(ecg_proj, dim=-1)

        # PPG embedding
        ppg_out = self.ppg_encoder(ppg)
        ppg_patches = ppg_out["patch_features"]                     # (B, N_ppg, D)

        # Cross-attention: PPG attends ECG (ECG context 활용)
        enhanced_ppg = ppg_patches
        for cross_layer in self.cross_attn:
            enhanced_ppg = cross_layer(enhanced_ppg, ecg_patches)   # (B, N_ppg, D)
        cross_pooled = enhanced_ppg.mean(dim=1)                     # (B, D)
        ppg_proj = F.normalize(self.cross_proj(cross_pooled), dim=-1)

        # ECG-PPG contrastive loss
        loss_contrast = info_nce_loss(ecg_proj, ppg_proj, self.temperature)

        # ABP reconstruction loss (Phase 1 핵심)
        loss_recon = torch.tensor(0.0, device=ecg.device)
        if abp is not None:
            abp_pred = self.abp_decoder(ppg_patches)                # (B, 1, 3750)
            loss_recon = F.mse_loss(abp_pred, abp)
            # Phase 1: reconstruction + ECG alignment
            loss_contrast = 0.5 * loss_contrast + 0.5 * loss_recon

        # BP regression
        loss_bp = torch.tensor(0.0, device=ecg.device)
        bp_pred = None
        if self.bp_head is not None:
            bp_pred = self.bp_head(ppg_out["cls_features"])   # (B, 2)
            if bp_label is not None:
                # mmHg 스케일(50~250)을 100으로 나눠 MSE 스케일 안정화
                loss_bp = F.mse_loss(bp_pred / 100.0, bp_label / 100.0)

        total_loss = lambda_contrast * loss_contrast + lambda_bp * loss_bp

        return {
            "loss":           total_loss,
            "loss_contrast":  loss_contrast,
            "loss_bp":        loss_bp,
            "ecg_proj":       ecg_proj,
            "ppg_proj":       ppg_proj,
            "bp_pred":        bp_pred,
        }

    def extract_ppg_features(self, ppg: torch.Tensor) -> dict:
        """추론 시 PPG feature만 추출 (ECG 없이도 사용 가능)."""
        with torch.no_grad():
            out = self.ppg_encoder(ppg)
            bp_pred = self.bp_head(out["cls_features"]) if self.bp_head else None
        return {
            "cls_features": out["cls_features"],
            "projection":   out["projection"],
            "bp_pred":      bp_pred,
        }

    def get_model_summary(self):
        ecg_total = sum(p.numel() for p in self.ecg_backbone.parameters())
        ecg_trainable = sum(p.numel() for p in self.ecg_backbone.parameters() if p.requires_grad)
        ppg_total = sum(p.numel() for p in self.ppg_encoder.parameters())
        abp_dec_total = sum(p.numel() for p in self.abp_decoder.parameters())
        cross_total = sum(p.numel() for layer in self.cross_attn for p in layer.parameters()) + \
                      sum(p.numel() for p in self.cross_proj.parameters())
        bp_total = sum(p.numel() for p in self.bp_head.parameters()) if self.bp_head else 0
        return {
            "ecg_backbone_total":     ecg_total,
            "ecg_backbone_trainable": ecg_trainable,
            "ppg_encoder_total":      ppg_total,
            "abp_decoder_total":      abp_dec_total,
            "cross_attn_total":       cross_total,
            "bp_head_total":          bp_total,
            "total_trainable":        ecg_trainable + ppg_total + abp_dec_total + cross_total + bp_total,
        }


# ══════════════════════════════════════════════════════════════
#  Factory
# ══════════════════════════════════════════════════════════════

def build_alignment_model(
    checkpoint_path: str,
    ecg_embed_dim: int = 256,
    ecg_n_layers: int = 6,
    ecg_n_heads: int = 8,
    ppg_n_layers: int = 4,
    temperature: float = 0.07,
    with_bp_head: bool = True,
    freeze_ecg: bool = True,
    device: str = "cpu",
) -> ECGPPGAlignmentModel:
    """
    Pretrained ECG backbone을 로드하고 Alignment 모델 생성.

    Args:
        checkpoint_path: pretrained ECG FM checkpoint (.pt)
        ecg_embed_dim:   ECG backbone embed_dim (checkpoint 기준)
        ecg_n_layers:    ECG backbone n_layers
        ecg_n_heads:     ECG backbone n_heads
        ppg_n_layers:    PPG encoder n_layers (lighter than ECG)
        temperature:     InfoNCE temperature
        with_bp_head:    BP regression head 포함 여부
        freeze_ecg:      ECG backbone 동결 여부 (Alignment phase)
        device:          'cuda' or 'cpu'

    Returns:
        ECGPPGAlignmentModel
    """
    # ECG backbone
    ecg_backbone = ECGFoundationModel(
        patch_size=50,
        stride=50,
        embed_dim=ecg_embed_dim,
        n_layers=ecg_n_layers,
        n_heads=ecg_n_heads,
        ffn_dim=ecg_embed_dim * 4,
    )

    # Load pretrained weights
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    # checkpoint 형식 처리 (dict with 'model_state_dict' or direct state_dict)
    if isinstance(ckpt, dict) and "model_state_dict" in ckpt:
        state_dict = ckpt["model_state_dict"]
    elif isinstance(ckpt, dict) and "state_dict" in ckpt:
        state_dict = ckpt["state_dict"]
    else:
        state_dict = ckpt

    missing, unexpected = ecg_backbone.load_state_dict(state_dict, strict=False)
    if missing:
        print(f"  [ECG backbone] Missing keys: {missing[:5]}{'...' if len(missing)>5 else ''}")
    if unexpected:
        print(f"  [ECG backbone] Unexpected keys: {unexpected[:5]}{'...' if len(unexpected)>5 else ''}")
    print(f"  [ECG backbone] Loaded checkpoint: {checkpoint_path}")

    ecg_backbone = ecg_backbone.to(device)

    # PPG encoder (same embed_dim as ECG backbone for alignment)
    ppg_encoder = PPGEncoder(
        patch_size=50,
        stride=50,
        embed_dim=ecg_embed_dim,
        n_layers=ppg_n_layers,
        n_heads=ecg_n_heads,
        ffn_dim=ecg_embed_dim * 4,
        proj_dim=256,
    ).to(device)

    # Alignment model
    model = ECGPPGAlignmentModel(
        ecg_backbone=ecg_backbone,
        ppg_encoder=ppg_encoder,
        temperature=temperature,
        with_bp_head=with_bp_head,
    ).to(device)

    if freeze_ecg:
        model.freeze_ecg_backbone()

    # Print summary
    summary = model.get_model_summary()
    print(f"\n  [Alignment Model Summary]")
    print(f"    ECG backbone:  {summary['ecg_backbone_total']:,} params "
          f"({'frozen' if freeze_ecg else 'trainable'})")
    print(f"    PPG encoder:   {summary['ppg_encoder_total']:,} params (trainable)")
    print(f"    BP head:       {summary['bp_head_total']:,} params")
    print(f"    Total trainable: {summary['total_trainable']:,} params\n")

    return model
