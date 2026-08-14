"""Evaluate trained model.

Usage:
    uv run scripts/evaluate_demo.py --checkpoint checkpoints/final.pt --projection data/projection.pt
"""

import argparse
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from transformers import AutoTokenizer
from tqdm import tqdm

from kronecker_demo.model import TinyByteLM
from kronecker_demo.decode import decode_nearest_neighbour, decode_from_code
from kronecker_demo.data_utils import prepare_wikitext_data, TokenByteDataset


@torch.no_grad()
def evaluate(
    model: TinyByteLM,
    loader: DataLoader,
    embeddings: torch.Tensor,
    W: torch.Tensor,
    bytes_to_token: dict,
    device: str,
) -> dict:
    model.eval()

    total_mse = 0.0
    mse_batches = 0
    correct_nn = 0
    correct_grid = 0
    total_tokens = 0

    for batch in tqdm(loader, desc="Evaluating"):
        # Load tensors and move to device
        input_emb = batch["input_emb"].to(device)
        target_emb = batch["target_emb"].to(device)
        target_ids = batch["target_ids"].to(device)   # aligned with target_emb
        attn_mask = batch["attention_mask"].to(device)

        # Model predicts embedding for each input position directly (no shift needed)
        pred_emb = model(input_emb, attention_mask=attn_mask)

        # NaN/Inf detection in predictions
        if not torch.isfinite(pred_emb).all():
            tqdm.write("[WARNING] NaN/Inf in model predictions — skipping batch")
            continue

        mask = attn_mask.unsqueeze(-1)  # shape (B, T, 1)

        # Compute MSE only on valid (non‑pad) positions
        per_pos_sq_err = (pred_emb - target_emb) ** 2 * mask
        mse = per_pos_sq_err.sum() / (mask.sum() * pred_emb.shape[-1] + 1e-8)

        # Only accumulate if MSE is finite
        if torch.isfinite(mse):
            total_mse += mse.item()
            mse_batches += 1
        else:
            tqdm.write(f"[WARNING] Non-finite MSE ({mse.item()}) — skipping batch")

        # Flatten only the valid positions for decoding
        pred_flat = pred_emb.reshape(-1, pred_emb.shape[-1])
        target_flat = target_ids.reshape(-1)
        valid = attn_mask.reshape(-1).bool()
        pred_flat = pred_flat[valid]
        target_flat = target_flat[valid]

        # Nearest‑neighbour decoding
        nn_ids = decode_nearest_neighbour(pred_flat, embeddings)
        correct_nn += (nn_ids == target_flat).sum().item()

        # Grid‑based decoding
        grid_ids = decode_from_code(pred_flat.unsqueeze(1), W, bytes_to_token).squeeze(1)
        # Ensure both tensors are on the same device for comparison
        grid_ids = grid_ids.to(device)
        correct_grid += (grid_ids == target_flat).sum().item()

        total_tokens += target_flat.numel()

    return {
        "mse": total_mse / max(mse_batches, 1),
        "nn_accuracy": correct_nn / max(total_tokens, 1),
        "grid_accuracy": correct_grid / max(total_tokens, 1),
        "total_tokens": total_tokens,
    }


def main():
    parser = argparse.ArgumentParser(description="Evaluate exact reverse Kronecker model")
    parser.add_argument("--checkpoint", type=str, required=True, help="Model checkpoint path")
    parser.add_argument("--projection", type=str, default="data/projection.pt", help="Projection path")
    parser.add_argument("--tokenizer", type=str, default="gpt2")
    parser.add_argument("--data", type=str, default="wikitext")
    parser.add_argument("--seq-len", type=int, default=128)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    # Load projection
    proj = torch.load(args.projection, map_location="cpu")
    rank = proj["rank"]
    embeddings = proj["embeddings"].to(args.device)
    W = proj["W"].to(args.device)
    bytes_to_token = proj["bytes_to_token"]
    max_vocab = proj["config"]["max_vocab"]

    # Load model
    ckpt = torch.load(args.checkpoint, map_location=args.device)
    # Choose a number of heads that cleanly divides the rank for evaluation
    n_heads = 4
    if rank % n_heads != 0:
        possible = [d for d in range(1, n_heads + 1) if rank % d == 0]
        n_heads = max(possible) if possible else 1
        print(f"[INFO] Adjusted n_heads to {n_heads} for evaluation (rank={rank})")
    model = TinyByteLM(rank=rank, n_heads=n_heads).to(args.device)
    model.load_state_dict(ckpt["model_state_dict"])

    # Quick sanity check: probe the model with a zero-batch to catch NaN weights
    with torch.no_grad():
        probe = torch.zeros(1, 2, rank, device=args.device)
        probe_out = model(probe)
        if not torch.isfinite(probe_out).all():
            raise RuntimeError(
                "Model produces NaN/Inf even on a dummy input. "
                "The checkpoint weights are likely corrupted. "
                "Please retrain from scratch."
            )

    # Load data
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer)
    if args.data == "wikitext":
        seqs = prepare_wikitext_data(tokenizer, max_vocab, args.seq_len, split="validation")
    else:
        from kronecker_demo.data_utils import prepare_tinystories_data
        seqs = prepare_tinystories_data(tokenizer, max_vocab, args.seq_len, split="validation")

    ds = TokenByteDataset(seqs, embeddings, seq_len=args.seq_len)
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False, collate_fn=ds.collate_fn)

    results = evaluate(model, loader, embeddings, W, bytes_to_token, args.device)

    print("\nEvaluation Results:")
    print(json.dumps(results, indent=2))

    # Save results
    out_path = Path(args.checkpoint).parent / "eval_results.json"
    out_path.write_text(json.dumps(results, indent=2))
    print(f"Saved to {out_path}")


if __name__ == "__main__":
    main()
