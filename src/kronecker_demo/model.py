"""Tiny transformer body with exact reverse Kronecker embedding."""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional


class TinyByteLM(nn.Module):
    """
    Transformer body that operates directly in the embedding space.

    There is NO learnable embedding layer and NO output head.
    The input must be pre-computed embeddings from the Kronecker codes.
    The output is a hidden state in the same rank-dimensional space.
    """

    def __init__(
        self,
        rank: int,
        n_layers: int = 2,
        n_heads: int = 4,
        dim_feedforward: int | None = None,
        dropout: float = 0.1,
        max_seq_len: int = 128,
    ):
        super().__init__()
        self.rank = rank
        self.d_model = rank
        self.max_seq_len = max_seq_len

        if dim_feedforward is None:
            dim_feedforward = 4 * rank

        # Ensure head divisibility
        if rank % n_heads != 0:
            raise ValueError(
                f"d_model ({rank}) must be divisible by n_heads ({n_heads})"
            )

        # No positional encoding layer by default; we register a learned PE buffer
        self.pos_emb = nn.Embedding(max_seq_len, rank)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=rank,
            nhead=n_heads,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,  # Pre-norm for training stability
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=n_layers, enable_nested_tensor=False)

        self._init_weights()

    def _init_weights(self):
        """Initialise with small weights suitable for MSE regression."""
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p, gain=0.01)
            else:
                nn.init.zeros_(p)

    def forward(
        self,
        embeddings: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Args:
            embeddings: (B, T, rank) — precomputed Kronecker embeddings.
            attention_mask: (B, T) bool or float. True/1 means attend, False/0 means mask.

        Returns:
            hidden: (B, T, rank) — predicted embeddings for next-token prediction.
        """
        B, T, _ = embeddings.shape

        # Add learned positional embeddings
        positions = torch.arange(T, device=embeddings.device).unsqueeze(0).expand(B, T)
        x = embeddings + self.pos_emb(positions)

        # For autoregressive LM, we need causal mask
        causal_mask = nn.Transformer.generate_square_subsequent_mask(T, device=x.device)

        # NOTE: We intentionally do NOT pass src_key_padding_mask.
        # Token 0 in GPT-2 is "!" (a real token), and using it as a padding
        # mask combined with causal masking can create sequences where every
        # position is masked → NaN in softmax.  The loss is still masked
        # outside the model, so padding positions do not contribute to gradients.
        #
        # We also pass is_causal=False explicitly.  Without this, recent PyTorch
        # (≥2.0) auto-detects that `mask` is a causal mask and may re-apply
        # optimised causal attention on top of our explicit mask, which can
        # produce NaN on some CUDA kernels.
        hidden = self.transformer(
            x,
            mask=causal_mask,
            is_causal=False,
        )
        return hidden
