"""Pre-compute Kronecker codes and SVD projection for a tokenizer.

Usage:
    uv run scripts/build_projection.py --tokenizer gpt2 --max-vocab 2048 --output data/projection.pt
"""

import argparse
import pickle
from pathlib import Path

import torch
import numpy as np
from transformers import AutoTokenizer

from kronecker_demo.tokenizer_bytes import build_token_bytes, build_bytes_to_token, truncate_vocab
from kronecker_demo.kronecker_code import build_codes
from kronecker_demo.svd_projection import build_exact_projection


def main():
    parser = argparse.ArgumentParser(description="Build exact reverse Kronecker projection")
    parser.add_argument("--tokenizer", type=str, default="gpt2", help="HuggingFace tokenizer name")
    parser.add_argument("--max-vocab", type=int, default=2048, help="Truncate vocabulary to this size")
    parser.add_argument("--output", type=str, default="data/projection.pt", help="Output path")
    parser.add_argument("--max-bytes", type=int, default=32, help="Max byte positions")
    parser.add_argument("--rank-cap", type=int, default=None, help="Cap projection rank")
    args = parser.parse_args()

    print(f"Loading tokenizer: {args.tokenizer}")
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer)

    print(f"Building token bytes (max_vocab={args.max_vocab})...")
    token_bytes = build_token_bytes(tokenizer, max_bytes=args.max_bytes)
    token_bytes = truncate_vocab(token_bytes, args.max_vocab)
    bytes_to_token = build_bytes_to_token(token_bytes)

    print(f"Building Kronecker codes ({len(token_bytes)} tokens)...")
    C = build_codes(token_bytes)

    print(f"Computing SVD...")
    W, rank = build_exact_projection(C, rank_cap=args.rank_cap)
    print(f"  Vocab size: {C.shape[0]}")
    print(f"  Effective rank: {rank}")

    # Precompute embeddings for all tokens
    C_t = torch.from_numpy(C).float()
    W_t = torch.from_numpy(W).float()
    E_all = C_t @ W_t.T  # (V, rank)

    # Verify exactness on all tokens
    print("Verifying exact reconstruction...")
    C_centered = C - C.mean(axis=0, keepdims=True)
    max_err = float(np.abs(C_centered - C_centered @ W.T @ W).max())
    print(f"  Max reconstruction error: {max_err:.2e}")

    # Save everything
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    save_dict = {
        "W": W_t,
        "rank": rank,
        "embeddings": E_all,
        "token_bytes": token_bytes,
        "bytes_to_token": bytes_to_token,
        "C": C_t,
        "config": vars(args),
    }

    torch.save(save_dict, output_path)
    print(f"Saved to {output_path}")
    print(f"  File size: {output_path.stat().st_size / (1024*1024):.1f} MB")


if __name__ == "__main__":
    main()
