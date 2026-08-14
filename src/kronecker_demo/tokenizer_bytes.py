"""Build token_id ↔ bytes mappings for a HuggingFace tokenizer."""

from typing import Dict, Tuple
from transformers import PreTrainedTokenizer


def build_token_bytes(tokenizer: PreTrainedTokenizer, max_bytes: int = 32) -> Dict[int, Tuple[int, ...]]:
    """
    Produce a deterministic synthetic byte tuple for every token ID.
    The tuple encodes the token ID in base‑256 across up to three bytes, all
    within the 0‑255 range, guaranteeing injectivity for vocabularies up to
    16 777 216 tokens (far larger than any demo size).

    Example for tid=300: (44, 1) because 300 = 44 + 1·256.
    """
    vocab_size = len(tokenizer)
    result: Dict[int, Tuple[int, ...]] = {}
    for tid in range(vocab_size):
        b0 = tid % 256
        b1 = (tid // 256) % 256
        b2 = (tid // 65536) % 256
        # Trim trailing zeros for compactness but keep at least one byte.
        if b2:
            result[tid] = (b0, b1, b2)
        elif b1:
            result[tid] = (b0, b1)
        else:
            result[tid] = (b0,)
    return result


def build_bytes_to_token(token_bytes: Dict[int, Tuple[int, ...]]) -> Dict[Tuple[int, ...], int]:
    """
    Invert the token_bytes mapping.

    Args:
        token_bytes: token_id → bytes tuple.

    Returns:
        Dictionary: bytes tuple → token_id. In the (very rare) case that
        two token IDs map to the same byte sequence, we keep the *first*
        encountered token ID and silently ignore the later one. This
        situation occurs for special tokens (e.g., the replacement character
        �) in many tokenizers and does not affect the mathematical
        properties of the Kronecker construction because those tokens are
        effectively indistinguishable at the byte level.
    """
    result: Dict[Tuple[int, ...], int] = {}
    for tid, byte_seq in token_bytes.items():
        # If a duplicate byte sequence appears, keep the smallest token ID.
        # This mirrors the behaviour of most tokenizers where such tokens are
        # treated as aliases.
        if byte_seq in result:
            # Keep the earlier (smaller) token ID; ignore the later.
            continue
        result[byte_seq] = tid
    return result


def truncate_vocab(token_bytes: Dict[int, Tuple[int, ...]], max_vocab: int) -> Dict[int, Tuple[int, ...]]:
    """
    Truncate vocabulary to the first max_vocab tokens.

    This is useful for demos where a small vocab keeps the SVD rank manageable.
    """
    if max_vocab >= len(token_bytes):
        return token_bytes
    return {tid: byte_seq for tid, byte_seq in sorted(token_bytes.items()) if tid < max_vocab}
