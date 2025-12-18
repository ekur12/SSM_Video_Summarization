import torch
import torch.nn as nn
from nmtpytorch.layers.attention.hierarchical import HierarchicalAttention
from mamba_ssm import Mamba

"""
MAST-Style Extractive Video Summarization Model

This module implements a MAST-inspired extractive video summarization model
with interchangeable temporal encoders. The architecture predicts frame-level
importance scores from pre-extracted video features and is designed to support
controlled comparisons between attention-based and state-space-based temporal
modeling.

Supported variants:
    1. Transformer-based encoder:
        - Linear input projection
        - Multi-layer TransformerEncoder for temporal modeling
        - HierarchicalAttention fusion module (as used in MAST)

    2. State Space Model (SSM) encoder:
        - Linear input projection
        - Stacked Mamba SSM blocks for temporal modeling
        - No attention mechanism (pure recurrent state evolution)

The model outputs a scalar importance score for each video frame, suitable
for extractive video summarization tasks such as MR.HiSum and MAST-style
pipelines.

Input:
    frames (torch.Tensor): Video frame features of shape (B, T, D),
        where B is batch size, T is the number of frames, and D is the
        feature dimensionality (default: 1024).

Output:
    scores (torch.Tensor): Frame-level importance scores of shape (B, T).

Dependencies:
    - torch
    - nmtpytorch (HierarchicalAttention)
    - mamba-ssm

Design Notes:
    - The Transformer variant mirrors the original MAST temporal encoder
      and fusion strategy.
    - The SSM variant replaces attention with lightweight Mamba blocks to
      introduce an explicit temporal inductive bias while reducing model
      complexity.
    - Residual connections are applied explicitly in the SSM variant for
      stability during training.
"""


class VideoSummarizationMAST(nn.Module):
    """
    MAST-style extractive video summarization model.

    Variants:
      - transformer:
          Linear projection
          TransformerEncoder (temporal modeling)
          HierarchicalAttention (MAST fusion)

      - ssm:
          Linear projection
          Stacked Mamba blocks (temporal modeling)
          No attention

    Input:
      frames: (B, T, 1024)

    Output:
      scores: (B, T)
    """

    def __init__(
        self,
        model_type: str = "transformer",
        feat_dim: int = 1024,
        hidden_dim: int = 256,
        mid_dim: int = 128,
        n_heads: int = 8,
        n_layers: int = 4,
    ):
        super().__init__()

        assert model_type in ["transformer", "ssm"]
        self.model_type = model_type

        # --------------------------------------------------
        # Shared input projection
        # --------------------------------------------------
        self.input_proj = nn.Linear(feat_dim, hidden_dim)

        # --------------------------------------------------
        # Transformer variant
        # --------------------------------------------------
        if model_type == "transformer":
            encoder_layer = nn.TransformerEncoderLayer(
                d_model=hidden_dim,
                nhead=n_heads,
                batch_first=True,
                norm_first=True,   # improves stability
            )
            self.encoder = nn.TransformerEncoder(
                encoder_layer,
                num_layers=n_layers,
            )

            # MAST hierarchical attention
            self.attention = HierarchicalAttention(
                ctx_dims=[hidden_dim],
                hid_dim=hidden_dim,
                mid_dim=mid_dim,
            )

        # --------------------------------------------------
        # SSM (Mamba) variant
        # --------------------------------------------------
        else:
            # Each block: LN → Mamba → residual
            self.encoder = nn.ModuleList([
                nn.Sequential(
                    nn.LayerNorm(hidden_dim),
                    Mamba(
                        d_model=hidden_dim,
                        d_state=16,   # small = lightweight
                        d_conv=4,
                        expand=2,
                    )
                )
                for _ in range(n_layers)
            ])

        # --------------------------------------------------
        # Shared frame-importance head
        # --------------------------------------------------
        self.head = nn.Linear(hidden_dim, 1)

    def forward(self, frames: torch.Tensor) -> torch.Tensor:
        """
        Args:
            frames: (B, T, 1024)

        Returns:
            scores: (B, T)
        """

        # Input projection
        x = self.input_proj(frames)  # (B, T, D)

        # Temporal modeling
        if self.model_type == "transformer":
            x = self.encoder(x)
            _, x = self.attention(
                contexts=[x],
                hid=x,
            )
        else:
            # Explicit residual loop for stability
            for block in self.encoder:
                x = x + block(x)

        # Frame-level importance
        scores = self.head(x).squeeze(-1)  # (B, T)

        return scores
