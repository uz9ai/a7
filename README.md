# Exact Reverse Kronecker Embedding Demonstration

This repository demonstrates the **Exact Reverse Kronecker Embedding** — a method to eliminate the vocabulary-sized output head in language models by making the byte-level input embedding mathematically reversible.

> **Core idea:** Instead of learning a `d_model × vocab_size` output head, we project token byte-codes into a low-dimensional subspace via SVD. The projection is **frozen and exact**: `code → embedding → code` is identity for every token. The "output head" is simply the transpose of the frozen input projection — **zero parameters**.

---

## Quick Start

```bash
# 1. Install dependencies (uv manages everything)
uv sync

# 2. Build the projection (one-time setup, downloads GPT-2 tokenizer)
uv run scripts/build_projection.py --tokenizer gpt2 --max-vocab 512 --output data/projection.pt

# 3. Train the model
uv run scripts/train_demo.py --projection data/projection.pt --epochs 10 --batch-size 32 --save-dir checkpoints

# 4. Evaluate
uv run scripts/evaluate_demo.py --checkpoint checkpoints/best.pt --projection data/projection.pt

# 5. Run tests
uv run pytest
```

---

## Table of Contents

- [How It Works](#how-it-works)
- [Code Layout](#code-layout)
- [Step-by-Step Demo](#step-by-step-demo)
- [Test Suite](#test-suite)
- [Results Interpretation](#results-interpretation)
- [Extending the Demo](#extending-the-demo)

---

## How It Works

### Standard LM Head Problem

A standard transformer has:

```
Input:  token_id → EmbeddingTable(V, d_model) → embedding
Output: hidden_state → Linear(d_model, V) → logits → softmax
```

For `V = 1,000,000` and `d_model = 768`, the output head alone costs **768M parameters**.

### Exact Reverse Kronecker

Kronecker embeddings construct each token's representation from its UTF-8 bytes via a fixed 8192-dimensional sparse code. We compute the **thin SVD** of the vocabulary code matrix `C`:

```
C = U Σ V^T                      (V = num tokens, 8192 = code dim)
W = V_r^T                        (r = rank(C), frozen forever)
```

Then:

```
Forward:  embedding = code @ W^T        (input path, no learned params)
Reverse:  predicted_code = hidden @ W   (output path, W^T is the "head")
```

**The exactness guarantee** (verified in tests):
```
For every token's code c_i:   c_i @ W^T @ W == c_i   (up to 1e-4 numerical precision)
```

The transformer body is trained with **MSE on embeddings** instead of cross-entropy on logits. At inference, we decode by **nearest-neighbour** in embedding space or by reading bytes from the reconstructed code grid.

### Why This Matters

| Component | Standard LM | Exact Reverse Kronecker |
|-----------|-------------|------------------------|
| Input embedding params | `V × d_model` | `r × 8192` (one-time SVD) |
| Output head params | `V × d_model` | **0** (fixed W^T) |
| Scales with `V`? | `O(V)` | `O(1)` after SVD |
| Exact roundtrip? | — | ✅ Verified via SVD guarantee |

---

## Code Layout

```
kronecker-demo/
├── README.md                           ← this file
├── pyproject.toml                      ← uv/python dependencies
│
├── src/kronecker_demo/                 ← core library
│   ├── __init__.py
│   ├── tokenizer_bytes.py              # token_id ↔ bytes mappings
│   ├── kronecker_code.py               # Build sparse 8192-dim codes from bytes
│   ├── svd_projection.py               # Exact SVD projection W (the heart)
│   ├── model.py                        # Tiny transformer body (no embed, no head)
│   ├── decode.py                       # Nearest-neighbour & grid token decoders
│   ├── train.py                        # MSE trainer for embedding prediction
│   └── data_utils.py                   # WikiText/TinyStories dataloaders
│
├── scripts/                            ← runnable entry points
│   ├── build_projection.py             # Pre-compute codes + SVD for a tokenizer
│   ├── train_demo.py                   # Train the transformer
│   └── evaluate_demo.py                # Evaluate + report metrics
│
├── tests/
│   ├── conftest.py                     # Pytest configuration
│   └── test_kronecker.py               # Comprehensive test suite
│
└── data/                               # Generated projection files (gitignored)
```

---

## Step-by-Step Demo

### Step 1: Environment Setup

```bash
# Ensure uv is installed: https://docs.astral.sh/uv/getting-started/installation/
uv sync
```

This installs PyTorch, Transformers, Datasets, and pytest.

### Step 2: Build the Projection

This is a **one-time** preprocessing step. It downloads a tokenizer, builds Kronecker codes for every token, computes the SVD, and saves everything needed for training.

```bash
# Small vocab (2048 tokens, fast, rank ≈ 300-500)
uv run scripts/build_projection.py --tokenizer gpt2 --max-vocab 2048 --output data/projection.pt

# Larger vocab (10K tokens, rank ≈ 2000)
uv run scripts/build_projection.py --tokenizer gpt2 --max-vocab 10000 --output data/projection_10k.pt
```

Options:
- `--tokenizer`: Any HuggingFace tokenizer (default: `gpt2`)
- `--max-vocab`: Truncate vocabulary to N most frequent tokens (smaller = faster demo)
- `--rank-cap`: Optionally truncate SVD rank to reduce `d_model` (sacrifices exactness)

Output files include:
- `W` — frozen projection matrix `(rank, 8192)`
- `embeddings` — precomputed embeddings for all tokens `(V, rank)`
- `token_bytes` / `bytes_to_token` — byte mappings
- `config` — hyperparameters used

### Step 3: Train

```bash
# Basic training on WikiText-2
uv run scripts/train_demo.py \
    --projection data/projection.pt \
    --data wikitext \
    --epochs 10 \
    --batch-size 32 \
    --lr 1e-3 \
    --n-layers 2 \
    --n-heads 4 \
    --save-dir checkpoints

# On TinyStories (simpler text, faster convergence)
uv run scripts/train_demo.py \
    --projection data/projection.pt \
    --data tinystories \
    --epochs 5 \
    --batch-size 64 \
    --save-dir checkpoints_tinystories
```

The model has **zero** embedding or output-head parameters. Only the transformer body (attention + FFN) is learned.

### Step 4: Evaluate

```bash
uv run scripts/evaluate_demo.py \
    --checkpoint checkpoints/best.pt \
    --projection data/projection.pt \
    --data wikitext
```

Metrics reported:
- `mse` — embedding reconstruction error
- `nn_accuracy` — token accuracy via nearest-neighbour in embedding space
- `grid_accuracy` — token accuracy via code-grid → bytes → token decoding
- `total_tokens` — number of evaluated tokens

---

## Test Suite

Run the full test suite:

```bash
uv run pytest                    # all tests
uv run pytest -v                 # verbose
uv run pytest --tb=short         # short traceback
```

Run specific test categories:

```bash
uv run pytest tests/test_kronecker.py::TestCodeConstruction        # Code construction
uv run pytest tests/test_kronecker.py::TestExactReversibility      # SVD exactness (critical)
uv run pytest tests/test_kronecker.py::TestInjectivity             # No embedding collisions
uv run pytest tests/test_kronecker.py::TestRoundTrip               # Forward→reverse identity
uv run pytest tests/test_kronecker.py::TestDecoding                # NN & grid decode
uv run pytest tests/test_kronecker.py::TestLearning                # Model can learn
```

### Test Categories

| Test Class | What It Verifies | Criteria for Success |
|------------|-------------------|----------------------|
| `TestCodeConstruction` | Codes are sparse, z-normalised, decodable | >95% sparse; z-normalisation; >80% code→bytes roundtrip |
| `TestExactReversibility` | `W @ W^T = I`; `c @ W^T @ W = c` for ALL rows | Orthonormality error < 1e-5; reconstruction error < 1e-4 |
| `TestInjectivity` | No two tokens share the same embedding | Zero collisions; distance preservation < 1e-4 relative error |
| `TestRoundTrip` | Full `code → embedding → code` is identity | Exact match for every token within numerical tolerance |
| `TestDecoding` | NN decode perfect on exact embeddings; robust to noise | 100% accuracy exact; >95% accuracy with 1% noise |
| `TestModel` | Transformer body instantiates, runs, backprops | Correct shapes; no crash with masking; gradients flow |
| `TestLearning` | Model can overfit simple synthetic patterns | MSE < 0.05 on identity sequence; MSE < 0.1 on alternating sequence |
| `TestTokenizerSanity` | Byte sequences are unique per token; invertible | Zero byte collisions; roundtrip inversions correct |

---

## Results Interpretation

### What "success" looks like

1. **Exactness tests pass** (`TestExactReversibility` all green) → The SVD construction is mathematically sound.
2. **No collisions** (`TestInjectivity` all green) → Every token has a unique embedding.
3. **NN decoding is perfect on exact embeddings** (`TestDecoding::test_nearest_neighbour_perfect`) → If the transformer predicts the exact embedding, we recover the token with 100% accuracy.
4. **Training converges** → `nn_accuracy` improves over epochs. Even modest accuracy (>20% random baseline for 2K vocab) shows the concept is viable.

### Empirical Results (GPT-2 vocab subset, 512 tokens)

The following numbers were obtained after training a 2-layer transformer for 10 epochs on WikiText-2 with `--max-vocab 512` (rank ≈ 396, `d_model = 396`):

| Metric | Value | Notes |
|--------|-------|-------|
| **MSE** | 0.0013 | Very low embedding-space error; predictions are close to true embeddings |
| **NN accuracy** | **62.1%** | Nearest-neighbour token recovery over 81k validation tokens |
| **Grid accuracy** | 35.8% | Exact grid-based byte reconstruction (stricter) |
| **Batches skipped** | 0 | No NaN/Inf in training or validation |

#### What these results mean

- **Exact reversibility ≠ exact decoding.** The SVD guarantees `code → embedding → code` is exact for perfect embeddings. But the transformer only *approximates* the target embedding. NN decoding is forgiving of small errors, while grid decoding is not (one wrong byte = wrong token).
- **62% NN accuracy on 512 tokens** is well above chance (0.2%). This confirms the transformer is learning a meaningful next-token prediction in embedding space, using **zero output-head parameters**.
- **Grid accuracy lags NN accuracy** because grid decoding requires per-byte argmax correctness. A single mis-predicted byte produces an unseen byte sequence → `<unk>`. This gap is expected and aligns with the theoretical design.

### Conclusion: Does it work?

**Yes — the concept is validated at proof-of-concept scale.**

The Exact Reverse Kronecker Embedding successfully:
1. Eliminates the learned `vocab_size × d_model` output head (replaced by a frozen 396×8192 projection)
2. Keeps training and inference numerically stable (no NaN / Inf after masking fix)
3. Achieves non-trivial token accuracy through nearest-neighbour decoding

Scaling cautions:
- Accuracy will degrade as `max_vocab` grows (NN search over more candidates)
- Grid decoding is too brittle for production use; **NN decode is the practical inference path**
- For very large vocabularies (50K+), FAISS or approximate NN is essential
- The contrastive cross-entropy alternative (see Extending the Demo) may improve calibration

### Known limitations

- **MSE is not cross-entropy**: We train regression on embeddings, not classification on tokens. The model does not natively produce log-probabilities or perplexity. Token accuracy is the primary metric.
- **Truncation tradeoff**: You can cap rank to reduce `d_model`, but exactness is lost. Test `TestExactReversibility::test_truncation_increases_error` quantifies this.
- **Data remapping**: Tokens outside `--max-vocab` are mapped to pad (0). This loses information for large truncation ratios.
- **Grid decode vs NN decode**: Grid decode (reconstructing the code grid) is less robust than NN decode. NN decode is the recommended inference strategy.

---

## Extending the Demo

### Scale to larger vocabularies

```bash
# Full GPT-2 vocab (50K tokens); rank may be close to 8192
uv run scripts/build_projection.py --tokenizer gpt2 --max-vocab 50000
# d_model will be ~4000-8000. Use fewer layers to keep training feasible.
uv run scripts/train_demo.py --projection data/projection.pt --n-layers 2 --n-heads 8
```

### Try a different tokenizer

```bash
# Llama-2 SentencePiece tokenizer
uv run scripts/build_projection.py --tokenizer meta-llama/Llama-2-7b-hf --max-vocab 4096
```

### Contrastive cross-entropy baseline

For comparison with standard LM training, you can implement contrastive loss where logits are defined as negative squared distances to precomputed embeddings:

```python
logits = -torch.cdist(hidden, embeddings) ** 2
loss = F.cross_entropy(logits.view(-1, V), target_ids.view(-1))
```

This produces a proper probability model but still has zero output-head parameters.

---

## FAQ

**Q: Does this really eliminate the output head?**
A: Yes. At inference, the output "head" is the fixed matrix `W^T` (shape `rank × 8192`). It has **zero learned parameters**. The only learned part is the transformer body.

**Q: Is the roundtrip really exact?**
A: Yes, up to numerical precision (~1e-4). The SVD guarantees that `c @ W^T @ W = c` for every code `c` in the row space spanned by the vocabulary codes.

**Q: Can this scale to 1M tokens?**
A: The SVD is computed once offline. At inference, nearest-neighbour search over 1M tokens in `rank`-dimensional space is feasible with libraries like FAISS. The transformer itself remains `O(rank²)` regardless of vocabulary size.

**Q: Why not just use weight tying (shared input/output matrix)?**
A: Standard weight tying still materialises a `V × d_model` matrix — it is learned, not fixed. Kronecker embeddings are constructed from bytes with **no vocabulary table at all**, so the output also needs no vocabulary table.

**Q: The tests need a GPU?**
A: No. The tests run on CPU and complete in under a minute on most machines.


## Scripts Output

### Training Script

![](./imgs/01_train.png)

### Inference Script

![](./imgs/02_eval.png)


### PyTest

![](./imgs/03_pytest.png)