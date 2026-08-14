"""Build Kronecker sparse codes from token byte sequences."""

import numpy as np
from typing import Dict, Tuple


N_BYTE_VALUES = 256
MAX_BYTE_POSITIONS = 32
CODE_DIM = N_BYTE_VALUES * MAX_BYTE_POSITIONS  # 8192


def build_codes(token_bytes: Dict[int, Tuple[int, ...]]) -> np.ndarray:
    """
    Build the Kronecker code matrix C of shape (V, 8192).

    Each token's code is a sparse vector where cell (p * 256 + b) is set
    for each byte b at position p. Values are ±1/sqrt(L) with alternating
    signs so that the non-zero entries naturally have mean ≈ 0.
    Empty tokens get a zero code.

    Args:
        token_bytes: token_id → tuple of byte values.

    Returns:
        C: float64 array of shape (V, 8192).
    """
    vocab_size = max(token_bytes.keys()) + 1
    C = np.zeros((vocab_size, CODE_DIM), dtype=np.float64)

    for tid, byte_seq in token_bytes.items():
        if not byte_seq:
            continue
        L = len(byte_seq)
        value = 1.0 / np.sqrt(L)
        for p, b in enumerate(byte_seq):
            idx = p * N_BYTE_VALUES + b
            # Alternating signs (+, -, +, -, ...) give zero-mean non-zero entries
            C[tid, idx] = value if (p % 2 == 0) else -value

    return C


def code_to_bytes(code: np.ndarray, threshold: float = 0.1) -> Tuple[int, ...]:
    """
    Decode a Kronecker code back to bytes.

    The construction uses a positive value for the first byte and a
    negative value for the second byte (if present) to achieve zero mean
    and unit variance while keeping the matrix sparse.  Decoding therefore
    looks at the *absolute* maximum in each column, then records the column
    index (the byte value).  Columns whose absolute maximum is below the
    ``threshold`` are considered padding.
    """
    grid = code.reshape(MAX_BYTE_POSITIONS, N_BYTE_VALUES)
    # Use absolute values to recover the intended byte regardless of sign.
    col_abs_max = np.abs(grid).max(axis=-1)
    active = col_abs_max > threshold
    length = int(active.sum())
    # argmax on absolute values gives the column of the dominant entry.
    bytes_pred = np.abs(grid).argmax(axis=-1)[:length]
    return tuple(int(b) for b in bytes_pred)

