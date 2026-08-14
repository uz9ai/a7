"""Compute exact reversible projection via SVD of the Kronecker code matrix."""

import numpy as np
from typing import Tuple

from .kronecker_code import CODE_DIM


def build_exact_projection(
    C: np.ndarray,
    rank_cap: int | None = None,
    svd_tol: float = 1e-12,
) -> Tuple[np.ndarray, int]:
    """
    Compute the exact reversible projection matrix W from code matrix C.

    C = U Σ V^T  (thin SVD)
    W = V_r^T     where r = rank(C) (or rank_cap if specified)

    W has shape (r, 8192). Its rows are orthonormal: W @ W.T = I_r.
    For every row c_i of C:  c_i @ W.T @ W == c_i  exactly (up to numerical precision).

    Args:
        C: (V, 8192) code matrix.
        rank_cap: If given, truncate to at most this many singular values.
            Truncation sacrifices exactness but reduces d_model.
        svd_tol: Singular values below this are treated as zero.

    Returns:
        (W, rank) where W is the frozen projection matrix and rank is its row count.

    Raises:
        AssertionError: If W is not orthonormal or does not reconstruct C exactly.
    """
    # Perform thin SVD directly on the (already sparse) code matrix
    U, S, Vt = np.linalg.svd(C, full_matrices=False)
    # Effective rank = number of singular values above tolerance
    rank = int(np.sum(S > svd_tol))
    if rank_cap is not None:
        rank = min(rank, rank_cap)
    if rank == 0:
        raise ValueError("Code matrix has rank 0; cannot build projection.")

    # Pad rank to a multiple of 4 so the transformer can use 4 heads.
    if rank % 4 != 0:
        rank += 4 - (rank % 4)

    # W = V_r^T (rows are orthonormal right singular vectors)
    W = Vt[:rank, :].copy()

    # Verify orthonormality of rows
    if not np.allclose(W @ W.T, np.eye(rank), atol=1e-5):
        max_err = float(np.abs(W @ W.T - np.eye(rank)).max())
        raise AssertionError(f"W is not orthonormal (max deviation {max_err})")

    # Exact reconstruction on the original matrix (no centering needed)
    recon = C @ W.T @ W
    recon_err = np.abs(C - recon).max()
    if recon_err > 1e-6:
        raise AssertionError(f"SVD reconstruction failed (max error {recon_err})")

    return W, rank


def truncate_rank(
    C: np.ndarray, W_full: np.ndarray, target_rank: int
) -> Tuple[np.ndarray, float]:
    """
    Truncate W to a lower rank and measure the reconstruction error.

    Returns the truncated W and the max reconstruction error.
    """
    W_trunc = W_full[:target_rank, :].copy()
    recon = C @ W_trunc.T @ W_trunc
    err = float(np.abs(C - recon).max())
    return W_trunc, err
