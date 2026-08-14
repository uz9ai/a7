"""Dataset and dataloader utilities."""

import torch
from torch.utils.data import Dataset, DataLoader
from datasets import load_dataset
from transformers import PreTrainedTokenizer
from tqdm import tqdm
import numpy as np


class TokenByteDataset(Dataset):
    """
    Dataset for exact reverse Kronecker training.

    Each sample is a sequence of token IDs. During training, the
    input sequence is shifted by one and the target is the
    precomputed embedding of the next token.
    """

    def __init__(
        self,
        data: list[list[int]],
        embeddings: torch.Tensor,
        seq_len: int = 128,
    ):
        super().__init__()
        self.data = data
        self.embeddings = embeddings  # (V, rank) on CPU
        self.seq_len = seq_len

        # Pre-filter sequences that are too short
        self.samples = []
        for tokens in data:
            if len(tokens) < 2:
                continue
            # Chunk into seq_len+1 pieces so we have input + target
            for start in range(0, len(tokens) - 1, seq_len):
                end = min(start + seq_len + 1, len(tokens))
                chunk = tokens[start:end]
                if len(chunk) >= 2:
                    self.samples.append(chunk)

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        chunk = self.samples[idx]
        # Pad to seq_len + 1
        chunk = chunk + [0] * (self.seq_len + 1 - len(chunk))
        chunk = chunk[: self.seq_len + 1]

        input_ids = torch.tensor(chunk[:-1], dtype=torch.long)
        target_ids = torch.tensor(chunk[1:], dtype=torch.long)

        return input_ids, target_ids

    def collate_fn(self, batch):
        """Batch collation; embeddings looked up here."""
        input_ids_list = []
        target_ids_list = []
        for inp, tgt in batch:
            input_ids_list.append(inp)
            target_ids_list.append(tgt)

        input_ids = torch.stack(input_ids_list)       # (B, T)
        target_ids = torch.stack(target_ids_list)     # (B, T)

        # Lookup embeddings: (B, T, rank) directly
        input_emb = self.embeddings[input_ids]
        target_emb = self.embeddings[target_ids]

        # Build attention mask (non-padding tokens)
        # Token 0 is assumed to be padding for our vocab subset
        attn_mask = input_ids != 0

        return {
            "input_ids": input_ids,
            "target_ids": target_ids,
            "input_emb": input_emb,
            "target_emb": target_emb,
            "attention_mask": attn_mask,
        }


def prepare_wikitext_data(
    tokenizer: PreTrainedTokenizer,
    max_vocab: int,
    seq_len: int = 128,
    split: str = "train",
    text_limit: int | None = None,
) -> list[list[int]]:
    """
    Load WikiText-2, truncate to max_vocab tokens, and return token sequences.
    """
    ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split=split)
    sequences = []

    # Build vocabulary filter: map any token >= max_vocab to 0 (pad/unk)
    for item in tqdm(ds, desc=f"Tokenising {split}"):
        text = item["text"].strip()
        if not text:
            continue
        tokens = tokenizer.encode(text, add_special_tokens=False)
        # Clamp to max_vocab range
        tokens = [min(t, max_vocab) for t in tokens]
        # For truncation demo: remap >= max_vocab to 0 (pad)
        # This loses info but keeps the vocab bounded
        tokens = [t if t < max_vocab else 0 for t in tokens]
        if all(t == 0 for t in tokens):
            continue
        sequences.append(tokens)

    if text_limit:
        sequences = sequences[:text_limit]

    return sequences


def prepare_tinystories_data(
    tokenizer: PreTrainedTokenizer,
    max_vocab: int,
    seq_len: int = 128,
    split: str = "train",
    text_limit: int | None = None,
) -> list[list[int]]:
    """
    Load TinyStories, truncate to max_vocab tokens, and return token sequences.
    """
    ds = load_dataset("roneneldan/TinyStories", split=split)
    sequences = []

    for item in tqdm(ds, desc=f"Tokenising {split}"):
        text = item["text"].strip()
        if not text:
            continue
        tokens = tokenizer.encode(text, add_special_tokens=False)
        tokens = [t if t < max_vocab else 0 for t in tokens]
        if all(t == 0 for t in tokens):
            continue
        sequences.append(tokens)

    if text_limit:
        sequences = sequences[:text_limit]

    return sequences
