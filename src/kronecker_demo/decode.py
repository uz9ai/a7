"""Decode hidden states back to tokens."""

import numpy as np
import torch
from typing import Dict, Tuple

from .kronecker_code import code_to_bytes


def decode_nearest_neighbour(
    hidden: torch.Tensor, embeddings: torch.Tensor
) -> torch.Tensor:
    """
    Decode hidden states to token IDs via nearest-neighbour in embedding space.

    This is the robust, parameter-free decoding strategy.

    Args:
        hidden: (B, T, rank) or (B, T) — predicted embeddings.
        embeddings: (V, rank) — precomputed embeddings for all tokens.

    Returns:
        token_ids: (B, T) LongTensor of nearest token IDs.
    """
    # Compute squared distances: ||h - e_i||^2 = ||h||^2 + ||e_i||^2 - 2 h·e_i
    h_norm = (hidden ** 2).sum(dim=-1, keepdims=True)            # (B, T, 1)
    e_norm = (embeddings ** 2).sum(dim=-1, keepdims=True)        # (V, 1)
    dots = hidden @ embeddings.T                                 # (B, T, V)
    distances = h_norm + e_norm.T - 2 * dots                     # (B, T, V)
    return distances.argmin(dim=-1).long()


def decode_from_code(
    hidden: torch.Tensor,
    W: torch.Tensor,
    bytes_to_token: Dict[Tuple[int, ...], int],
    unk_id: int = 0,
    threshold: float = 0.1,
) -> torch.Tensor:
    """
    Decode hidden states by reconstructing the Kronecker code grid,
    reading off bytes, and mapping back to token IDs.

    Args:
        hidden: (B, T, rank)
        W: (rank, 8192) frozen projection matrix.
        bytes_to_token: bytes tuple → token_id mapping.
        unk_id: ID to use when bytes do not map to a known token.
        threshold: Column max threshold to determine token length.

    Returns:
        token_ids: (B, T) LongTensor.
    """
    batch_size, seq_len, _ = hidden.shape
    pred_code = hidden @ W                                     # (B, T, 8192)
    grid = pred_code.reshape(batch_size, seq_len, 32, 256)

    col_abs_max = grid.abs().max(dim=-1).values               # (B, T, 32)
    active = col_abs_max > threshold
    lengths = active.sum(dim=-1)                              # (B, T)

    bytes_pred = grid.abs().argmax(dim=-1)                    # (B, T, 32)

    token_ids = []
    for b in range(batch_size):
        for t in range(seq_len):
            L = int(lengths[b, t].item())
            byte_seq = tuple(int(bytes_pred[b, t, p].item()) for p in range(L))
            tid = bytes_to_token.get(byte_seq, unk_id)
            token_ids.append(tid)

    return torch.tensor(token_ids, dtype=torch.long).reshape(batch_size, seq_len)
