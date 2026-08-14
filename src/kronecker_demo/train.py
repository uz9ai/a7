"""Training loop for exact reverse Kronecker model."""

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from tqdm import tqdm
import os
from pathlib import Path


class Trainer:
    """Simple trainer for MSE-based embedding prediction."""

    def __init__(
        self,
        model: torch.nn.Module,
        train_loader: DataLoader,
        val_loader: DataLoader | None = None,
        lr: float = 1e-3,
        weight_decay: float = 0.01,
        device: str = "cuda" if torch.cuda.is_available() else "cpu",
        save_dir: str | None = None,
    ):
        self.model = model.to(device)
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.device = device
        self.save_dir = Path(save_dir) if save_dir else None

        self.optimizer = AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
        total_steps = len(train_loader)
        self.scheduler = CosineAnnealingLR(self.optimizer, T_max=total_steps)

        self.global_step = 0
        self.best_val_loss = float("inf")

    def train_epoch(self) -> dict:
        self.model.train()
        total_loss = 0.0
        num_batches = 0
        nan_batches = 0

        for batch in tqdm(self.train_loader, desc="Training"):
            input_emb = batch["input_emb"].to(self.device)
            target_emb = batch["target_emb"].to(self.device)
            attn_mask = batch["attention_mask"].to(self.device)

            pred_emb = self.model(input_emb, attention_mask=attn_mask)

            # NaN/Inf detection in predictions
            if not torch.isfinite(pred_emb).all():
                nan_batches += 1
                tqdm.write(f"[WARNING] Batch {num_batches}: NaN/Inf in predictions — skipping")
                # Detect which layer produced it
                has_nan = pred_emb.isnan().any().item()
                has_inf = pred_emb.isinf().any().item()
                tqdm.write(f"          has_nan={has_nan}, has_inf={has_inf}")
                continue

            # MSE loss; optionally mask padding positions
            loss = F.mse_loss(pred_emb, target_emb, reduction="none")
            loss = (loss * attn_mask.unsqueeze(-1)).sum() / (attn_mask.sum() * pred_emb.shape[-1] + 1e-8)

            # NaN/Inf detection in loss
            if not torch.isfinite(loss):
                nan_batches += 1
                tqdm.write(f"[WARNING] Batch {num_batches}: loss is {loss.item()} — skipping")
                continue

            self.optimizer.zero_grad()
            loss.backward()

            # NaN/Inf detection in gradients
            has_bad_grad = any(
                not torch.isfinite(p.grad).all()
                for p in self.model.parameters()
                if p.grad is not None
            )
            if has_bad_grad:
                nan_batches += 1
                tqdm.write(f"[WARNING] Batch {num_batches}: NaN/Inf in gradients — skipping step")
                self.optimizer.zero_grad()
                continue

            torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
            self.optimizer.step()
            self.scheduler.step()

            total_loss += loss.item()
            num_batches += 1
            self.global_step += 1

        avg_loss = total_loss / max(num_batches, 1)
        if nan_batches > 0:
            tqdm.write(f"[INFO] Skipped {nan_batches}/{nan_batches + num_batches} batches due to NaN/Inf")
        return {"train_loss": avg_loss}

    @torch.no_grad()
    def validate(self) -> dict:
        if self.val_loader is None:
            return {}

        self.model.eval()
        total_loss = 0.0
        num_batches = 0
        nan_batches = 0

        for batch in tqdm(self.val_loader, desc="Validating"):
            input_emb = batch["input_emb"].to(self.device)
            target_emb = batch["target_emb"].to(self.device)
            attn_mask = batch["attention_mask"].to(self.device)

            pred_emb = self.model(input_emb, attention_mask=attn_mask)

            if not torch.isfinite(pred_emb).all():
                nan_batches += 1
                tqdm.write("[WARNING] Val batch: NaN/Inf in predictions — skipping")
                continue

            loss = F.mse_loss(pred_emb, target_emb, reduction="none")
            loss = (loss * attn_mask.unsqueeze(-1)).sum() / (attn_mask.sum() * pred_emb.shape[-1] + 1e-8)

            if not torch.isfinite(loss):
                nan_batches += 1
                tqdm.write(f"[WARNING] Val batch: loss is {loss.item()} — skipping")
                continue

            total_loss += loss.item()
            num_batches += 1

        if nan_batches > 0:
            tqdm.write(f"[WARNING] Validation skipped {nan_batches} bad batches")

        val_loss = total_loss / max(num_batches, 1)

        if val_loss < self.best_val_loss and self.save_dir:
            self.best_val_loss = val_loss
            self.save_checkpoint("best.pt")

        return {"val_loss": val_loss}

    def save_checkpoint(self, filename: str):
        if self.save_dir is None:
            return
        self.save_dir.mkdir(parents=True, exist_ok=True)
        path = self.save_dir / filename
        torch.save(
            {
                "model_state_dict": self.model.state_dict(),
                "optimizer_state_dict": self.optimizer.state_dict(),
                "global_step": self.global_step,
                "best_val_loss": self.best_val_loss,
            },
            path,
        )

    def fit(self, epochs: int) -> list[dict]:
        history = []
        for epoch in range(epochs):
            train_metrics = self.train_epoch()
            val_metrics = self.validate()
            metrics = {**train_metrics, **val_metrics}
            tqdm.write(
                f"Epoch {epoch+1}/{epochs} | "
                f"train_loss={metrics.get('train_loss', 0):.6f} | "
                f"val_loss={metrics.get('val_loss', float('nan')):.6f}"
            )
            history.append(metrics)
        return history
