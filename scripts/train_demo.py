"""Train the tiny transformer with exact reverse Kronecker embeddings.

Usage:
    uv run scripts/train_demo.py --projection data/projection.pt --epochs 10 --batch-size 32
"""

import argparse
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from transformers import AutoTokenizer

from kronecker_demo.model import TinyByteLM
from kronecker_demo.train import Trainer
from kronecker_demo.data_utils import (
    prepare_wikitext_data,
    prepare_tinystories_data,
    TokenByteDataset,
)


def main():
    parser = argparse.ArgumentParser(description="Train exact reverse Kronecker model")
    parser.add_argument("--projection", type=str, default="data/projection.pt", help="Path to projection file")
    parser.add_argument("--data", type=str, default="wikitext", choices=["wikitext", "tinystories"])
    parser.add_argument("--tokenizer", type=str, default="gpt2")
    parser.add_argument("--seq-len", type=int, default=128)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--n-layers", type=int, default=2)
    parser.add_argument("--n-heads", type=int, default=4)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--save-dir", type=str, default="checkpoints")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    print(f"Loading projection from {args.projection}...")
    proj = torch.load(args.projection, map_location="cpu")

    rank = proj["rank"]
    embeddings = proj["embeddings"]
    max_vocab = proj["config"]["max_vocab"]
    print(f"  Rank (d_model): {rank}")
    print(f"  Vocab subset: {max_vocab}")

    # Setup tokenizer for data
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer)

    # Prepare data
    print(f"Preparing {args.data} data...")
    if args.data == "wikitext":
        train_seqs = prepare_wikitext_data(tokenizer, max_vocab, args.seq_len, split="train")
        val_seqs = prepare_wikitext_data(tokenizer, max_vocab, args.seq_len, split="validation")
    else:
        train_seqs = prepare_tinystories_data(tokenizer, max_vocab, args.seq_len, split="train")
        val_seqs = prepare_tinystories_data(tokenizer, max_vocab, args.seq_len, split="validation")

    train_ds = TokenByteDataset(train_seqs, embeddings, seq_len=args.seq_len)
    val_ds = TokenByteDataset(val_seqs, embeddings, seq_len=args.seq_len)

    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=0,
        collate_fn=train_ds.collate_fn,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0,
        collate_fn=val_ds.collate_fn,
    )

    # Build model
    # Choose a number of attention heads that cleanly divides the rank (d_model).
    n_heads = args.n_heads
    if rank % n_heads != 0:
        # Find the largest divisor of rank that does not exceed the requested heads.
        possible = [d for d in range(1, n_heads + 1) if rank % d == 0]
        if possible:
            n_heads = max(possible)
        else:
            n_heads = 1
        print(f"[INFO] Adjusted n_heads to {n_heads} to divide rank ({rank}) exactly.")

    model = TinyByteLM(
        rank=rank,
        n_layers=args.n_layers,
        n_heads=n_heads,
        dropout=args.dropout,
        max_seq_len=args.seq_len,
    )
    param_count = sum(p.numel() for p in model.parameters())
    print(f"Model parameters: {param_count:,}")
    print(f"Device: {args.device}")

    # Train
    trainer = Trainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        lr=args.lr,
        device=args.device,
        save_dir=args.save_dir,
    )

    history = trainer.fit(epochs=args.epochs)

    # Save final
    trainer.save_checkpoint("final.pt")
    print(f"Training complete. Checkpoints saved to {args.save_dir}/")


if __name__ == "__main__":
    main()
