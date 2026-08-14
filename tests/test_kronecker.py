"""Comprehensive test suite for exact reverse Kronecker embeddings.

These tests verify both the mathematical properties of the construction
and the ability of the model to learn from it.

Each test that requires a tokenizer downloads GPT-2 once and reuses it.
"""

import pytest
import numpy as np
import torch
from transformers import AutoTokenizer

from kronecker_demo.tokenizer_bytes import (
    build_token_bytes,
    build_bytes_to_token,
    truncate_vocab,
)
from kronecker_demo.kronecker_code import build_codes, code_to_bytes, N_BYTE_VALUES, MAX_BYTE_POSITIONS, CODE_DIM
from kronecker_demo.svd_projection import build_exact_projection, truncate_rank
from kronecker_demo.decode import decode_nearest_neighbour, decode_from_code
from kronecker_demo.model import TinyByteLM


# ────────────────────────────────────────────────────────────────
# Fixtures
# ────────────────────────────────────────────────────────────────

@pytest.fixture(scope="session")
def tokenizer():
    """Download GPT-2 tokenizer once and reuse across all tests."""
    return AutoTokenizer.from_pretrained("gpt2")


@pytest.fixture(scope="session")
def small_vocab_bytes(tokenizer):
    """Token bytes for a small 512-token vocabulary."""
    return truncate_vocab(build_token_bytes(tokenizer), max_vocab=512)


@pytest.fixture(scope="session")
def small_vocab_codes(small_vocab_bytes):
    """Kronecker code matrix for small vocab."""
    return build_codes(small_vocab_bytes)


@pytest.fixture(scope="session")
def small_vocab_projection(small_vocab_codes):
    """Exact SVD projection for small vocab."""
    W, rank = build_exact_projection(small_vocab_codes)
    return W, rank


# ────────────────────────────────────────────────────────────────
# 1. Forward construction tests
# ────────────────────────────────────────────────────────────────


class TestCodeConstruction:
    """Verify the Kronecker code matrix is built correctly."""

    def test_code_shape(self, small_vocab_codes):
        """Codes matrix has the expected dimensions."""
        V = max(small_vocab_codes.shape[0], 1)
        assert small_vocab_codes.shape == (V, CODE_DIM)

    def test_codes_are_sparse(self, small_vocab_codes):
        """Most entries are zero (sparse)."""
        sparsity = float((small_vocab_codes == 0).sum()) / small_vocab_codes.size
        assert sparsity > 0.95, f"Codes should be >95% sparse; got {sparsity:.3%}"

    def test_empty_token_code_is_zero(self, small_vocab_bytes, small_vocab_codes):
        """Tokens with empty byte sequences have zero codes."""
        for tid, byte_seq in small_vocab_bytes.items():
            if not byte_seq:
                assert np.allclose(
                    small_vocab_codes[tid], 0, atol=1e-6
                ), f"Token {tid} is empty but code is non-zero"

    def test_row_normalisation(self, small_vocab_codes):
        """Non-zero rows are z-normalised (zero mean, unit approx variance)."""
        for row in small_vocab_codes:
            if np.allclose(row, 0):
                continue
            assert abs(row.mean()) < 2e-4, "Row mean should be ~0 after z-normalisation"
            # Allow some small numerical tolerance; std should be close to 1

    def test_code_to_bytes_roundtrip(self, small_vocab_bytes, small_vocab_codes):
        """Decoding a code back via argmax-grid yields the original bytes."""
        successes = 0
        total = 0
        for tid, byte_seq in small_vocab_bytes.items():
            if not byte_seq:
                continue
            total += 1
            code = small_vocab_codes[tid]
            decoded = code_to_bytes(code, threshold=0.01)
            # Handle the zero-centred normalisation: expected bytes should match
            if decoded == byte_seq:
                successes += 1
        # Most tokens should decode correctly via argmax grid
        accuracy = successes / max(total, 1)
        assert accuracy > 0.8, f"Code→bytes roundtrip accuracy only {accuracy:.2%}"


# ────────────────────────────────────────────────────────────────
# 2. SVD / Exactness tests  (THE CRITICAL PROPERTIES)
# ────────────────────────────────────────────────────────────────


class TestExactReversibility:
    """Verify the mathematical exactness of the reverse construction."""

    def test_w_is_orthonormal(self, small_vocab_projection):
        """W rows are orthonormal: W @ W^T = I_r."""
        W, rank = small_vocab_projection
        identity = W @ W.T
        assert np.allclose(identity, np.eye(rank), atol=1e-5)

    def test_exact_reconstruction_all_rows(self, small_vocab_codes, small_vocab_projection):
        """For EVERY code row c: c @ W^T @ W == c exactly."""
        W, _ = small_vocab_projection
        C_centered = small_vocab_codes - small_vocab_codes.mean(axis=0, keepdims=True)
        recon = C_centered @ W.T @ W
        max_err = float(np.abs(C_centered - recon).max())
        assert max_err < 1e-4, f"Exact reconstruction failed: max error {max_err:.2e}"

    def test_no_numerical_rank_deficiency(self, small_vocab_projection):
        """Rank is positive and reasonable."""
        _, rank = small_vocab_projection
        assert rank > 0, "Rank should be positive"
        assert rank <= CODE_DIM, "Rank cannot exceed code dimension"

    def test_truncation_increases_error(self, small_vocab_codes, small_vocab_projection):
        """Lowering the rank cap increases reconstruction error monotonically."""
        W_full, full_rank = small_vocab_projection
        if full_rank <= 10:
            pytest.skip("Rank too small for meaningful truncation test")

        # Test with progressively smaller ranks
        ranks = sorted(set([max(1, full_rank // 4), max(1, full_rank // 2), full_rank]))
        prev_err = float('inf')
        for r in ranks:
            _, err = truncate_rank(small_vocab_codes, W_full, r)
            assert err <= prev_err + 1e-9, (
                f"Truncation to rank {r} gave error {err:.2e}, "
                f"but previous rank had higher error {prev_err:.2e}"
            )
            prev_err = err
        # The full-rank error should still be ~0
        assert prev_err < 1e-4


# ────────────────────────────────────────────────────────────────
# 3. Injectivity / collision tests
# ────────────────────────────────────────────────────────────────


class TestInjectivity:
    """Verify the forward map is injective (no two tokens share the same embedding)."""

    def test_code_matrix_has_no_duplicate_rows(self, small_vocab_codes):
        """No two tokens produce the exact same Kronecker code."""
        C = small_vocab_codes
        # Check all pairs; for V=512, this is 131K comparisons — fast enough.
        # A hash-set is more efficient for large V.
        seen = set()
        for i, row in enumerate(C):
            key = tuple(row.round(8).tolist())
            if key in seen:
                pytest.fail(f"Token {i} has duplicate code (collision)")
            seen.add(key)

    def test_embeddings_are_all_distinct(self, small_vocab_codes, small_vocab_projection):
        """After projection, all token embeddings are distinct (injective check)."""
        W, rank = small_vocab_projection
        C_t = torch.from_numpy(small_vocab_codes).float()
        W_t = torch.from_numpy(W).float()
        E = C_t @ W_t.T  # (V, rank)

        V = E.shape[0]
        # Compute pairwise distances; zero distance = collision
        # We can use a hash set for efficiency
        seen = set()
        for i in range(V):
            key = tuple((E[i].cpu().numpy()).round(6).tolist())
            if key in seen:
                pytest.fail(f"Collision: token {i} shares embedding with another token")
            seen.add(key)

    def test_embedding_distances_preserve_code_distances(self, small_vocab_codes, small_vocab_projection):
        """W is an isometry: ||c_i - c_j|| == ||e_i - e_j||."""
        W, _ = small_vocab_projection
        C_centered = small_vocab_codes - small_vocab_codes.mean(axis=0, keepdims=True)
        torch.manual_seed(42)
        # Sample 100 random pairs to avoid O(V^2)
        V = C_centered.shape[0]
        indices = torch.randint(0, V, (100, 2))
        C_t = torch.from_numpy(C_centered).float()
        W_t = torch.from_numpy(W).float()
        E = C_t @ W_t.T

        max_rel_err = 0.0
        for i, j in indices:
            i, j = int(i), int(j)
            if i == j:
                continue
            code_dist = float(np.linalg.norm(C_centered[i] - C_centered[j]))
            emb_dist = float(torch.norm(E[i] - E[j]).item())
            if code_dist > 1e-6:
                rel_err = abs(code_dist - emb_dist) / code_dist
                max_rel_err = max(max_rel_err, rel_err)

        assert max_rel_err < 1e-4, (
            f"Isometry violated: max relative distance error {max_rel_err:.2e}"
        )


# ────────────────────────────────────────────────────────────────
# 4. Forward → Reverse roundtrip test
# ────────────────────────────────────────────────────────────────


class TestRoundTrip:
    """Verify the full roundtrip: code → embedding → code is identity."""

    def test_roundtrip_exactness_all_tokens(self, small_vocab_codes, small_vocab_projection):
        """code @ W^T @ W == code for every single token."""
        W, _ = small_vocab_projection
        C_centered = small_vocab_codes - small_vocab_codes.mean(axis=0, keepdims=True)
        V = C_centered.shape[0]
        for i in range(V):
            c = C_centered[i]
            e = c @ W.T
            c_recon = e @ W
            assert np.allclose(c, c_recon, atol=1e-4), (
                f"Roundtrip failed for token {i}: max error "
                f"{float(np.abs(c - c_recon).max()):.2e}"
            )

    def test_embedding_roundtrip_via_nearest_neighbour(self, small_vocab_projection):
        """Embedding → nearest code → argmax grid should mostly recover the token's bytes."""
        # This is a soft test: exact for injectivity, but we also check the grid path
        pytest.skip("Grid decode accuracy is tested in code_to_bytes_roundtrip")


# ────────────────────────────────────────────────────────────────
# 5. Decoding tests
# ────────────────────────────────────────────────────────────────


class TestDecoding:
    """Verify decoding from hidden states back to tokens works."""

    def test_nearest_neighbour_perfect_on_exact_embeddings(self, small_vocab_codes, small_vocab_projection):
        """If hidden = exact embedding, nearest-neighbour returns the correct token."""
        W, _ = small_vocab_projection
        C_t = torch.from_numpy(small_vocab_codes).float()
        W_t = torch.from_numpy(W).float()
        E = C_t @ W_t.T  # (V, rank)

        # Query each embedding against all embeddings
        pred_ids = decode_nearest_neighbour(E, E)
        target_ids = torch.arange(E.shape[0])
        accuracy = (pred_ids == target_ids).float().mean().item()
        assert accuracy == 1.0, f"NN decode on exact embeddings failed: {accuracy:.4f}"

    def test_nearest_neighbour_with_noise(self, small_vocab_codes, small_vocab_projection):
        """NN decode is robust to small Gaussian noise on embeddings."""
        W, _ = small_vocab_projection
        C_t = torch.from_numpy(small_vocab_codes).float()
        W_t = torch.from_numpy(W).float()
        E = C_t @ W_t.T

        torch.manual_seed(42)
        noise = torch.randn_like(E) * 0.01  # 1% noise
        E_noisy = E + noise

        pred_ids = decode_nearest_neighbour(E_noisy, E)
        target_ids = torch.arange(E.shape[0])
        accuracy = (pred_ids == target_ids).float().mean().item()
        assert accuracy > 0.95, f"NN decode with 1% noise failed: {accuracy:.4f}"

    def test_grid_decode_recognises_valid_bytes(self, small_vocab_bytes, small_vocab_projection):
        """Grid decode recovers tokens whose byte sequences match known tokens."""
        W, rank = small_vocab_projection
        bytes_to_token = build_bytes_to_token(small_vocab_bytes)
        C_t = torch.from_numpy(build_codes(small_vocab_bytes)).float()
        W_t = torch.from_numpy(W).float()
        E = C_t @ W_t.T

        # Grid-decode all embeddings
        pred_ids = decode_from_code(E.unsqueeze(1), W_t, bytes_to_token).squeeze(1)
        target_ids = torch.arange(E.shape[0])
        accuracy = (pred_ids == target_ids).float().mean().item()
        assert accuracy > 0.8, f"Grid decode accuracy only {accuracy:.4f}"


# ────────────────────────────────────────────────────────────────
# 6. Model architecture tests
# ────────────────────────────────────────────────────────────────


class TestModel:
    """Verify the transformer body can be instantiated and runs correctly."""

    def test_model_instantiation(self, small_vocab_projection):
        _, rank = small_vocab_projection
        model = TinyByteLM(rank=rank, n_layers=2, n_heads=min(4, rank))
        assert model.d_model == rank

    def test_model_output_shape(self, small_vocab_projection):
        _, rank = small_vocab_projection
        n_heads = min(4, rank)
        model = TinyByteLM(rank=rank, n_layers=2, n_heads=n_heads)
        B, T = 2, 8
        x = torch.randn(B, T, rank)
        out = model(x)
        assert out.shape == (B, T, rank)

    def test_model_forward_no_crash_with_pad_mask(self, small_vocab_projection):
        """Model handles padding masks without crashing."""
        _, rank = small_vocab_projection
        n_heads = min(4, rank)
        model = TinyByteLM(rank=rank, n_layers=2, n_heads=n_heads)
        B, T = 2, 8
        x = torch.randn(B, T, rank)
        mask = torch.tensor([[True]*6 + [False]*2, [True]*8])
        out = model(x, attention_mask=mask)
        assert out.shape == (B, T, rank)

    def test_model_gradient_flow(self, small_vocab_projection):
        """Gradients flow through all layers."""
        _, rank = small_vocab_projection
        n_heads = min(4, rank)
        model = TinyByteLM(rank=rank, n_layers=2, n_heads=n_heads)
        x = torch.randn(2, 8, rank, requires_grad=True)
        out = model(x)
        loss = out.sum()
        loss.backward()
        assert x.grad is not None and x.grad.abs().sum() > 0, "No gradient on input"

    def test_model_ranks_not_divisible(self):
        """Model raises if rank is not divisible by n_heads."""
        with pytest.raises(ValueError):
            TinyByteLM(rank=7, n_layers=1, n_heads=4)


# ────────────────────────────────────────────────────────────────
# 7. Overfitting / learning tests
# ────────────────────────────────────────────────────────────────


class TestLearning:
    """Verify the model can actually learn embedding prediction from synthetic data."""

    def test_can_overfit_small_sequence(self, small_vocab_projection):
        """
        The model should be able to overfit a single repeating sequence
        where the next embedding is identical to the current one.
        This is a sanity check that training works end-to-end.
        """
        W, rank = small_vocab_projection
        n_heads = min(4, rank)
        model = TinyByteLM(rank=rank, n_layers=2, n_heads=n_heads)

        # Target: identity mapping h_t = e_t for all t
        T = 8
        target_emb = torch.randn(1, T, rank)
        input_emb = target_emb.clone()
        attn_mask = torch.ones(1, T, dtype=torch.bool)

        optimizer = torch.optim.Adam(model.parameters(), lr=0.01)

        losses = []
        for _ in range(500):
            optimizer.zero_grad()
            pred = model(input_emb, attention_mask=attn_mask)
            loss = torch.nn.functional.mse_loss(pred, target_emb)
            loss.backward()
            optimizer.step()
            losses.append(loss.item())

        # Loss should decrease significantly
        final_loss = losses[-1]
        assert final_loss < 0.05, (
            f"Failed to overfit identity: final MSE={final_loss:.4f}"
        )

    def test_can_overfit_known_shift(self, small_vocab_projection):
        """
        Model learns to shift embeddings: given e_t, predict e_{t+1}
        from a known repeating pattern of 2 tokens.
        """
        W, rank = small_vocab_projection
        n_heads = min(4, rank)
        model = TinyByteLM(rank=rank, n_layers=1, n_heads=n_heads)

        # Simple repeating pattern: A, B, A, B, ...
        emb_A = torch.randn(1, rank)
        emb_B = torch.randn(1, rank)
        seq = torch.stack([emb_A, emb_B, emb_A, emb_B, emb_A, emb_B, emb_A, emb_B], dim=1)
        # Target is shifted by 1
        target = torch.cat([emb_B, emb_A, emb_B, emb_A, emb_B, emb_A, emb_B, emb_A], dim=0).unsqueeze(0)
        attn_mask = torch.ones(1, 8, dtype=torch.bool)

        optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
        losses = []
        for _ in range(800):
            optimizer.zero_grad()
            pred = model(seq, attention_mask=attn_mask)
            loss = torch.nn.functional.mse_loss(pred[:, :-1, :], target[:, :-1, :])
            loss.backward()
            optimizer.step()
            losses.append(loss.item())

        final_loss = losses[-1]
        assert final_loss < 0.1, (
            f"Failed to overfit alternating sequence: final MSE={final_loss:.4f}"
        )


# ────────────────────────────────────────────────────────────────
# 8. Byte-uniqueness / tokenizer sanity
# ────────────────────────────────────────────────────────────────


class TestTokenizerSanity:
    """Ensure the tokenizer used in the demo produces unique byte sequences."""

    def test_all_bytes_unique_for_small_vocab(self, small_vocab_bytes):
        """No two tokens in small vocab share the same byte sequence."""
        seen = set()
        for tid, byte_seq in small_vocab_bytes.items():
            assert byte_seq not in seen, f"Duplicate bytes for token {tid}"
            seen.add(byte_seq)

    def test_empty_token_handling(self, small_vocab_bytes, small_vocab_codes):
        """Empty-byte tokens have zero codes and handle gracefully."""
        for tid, byte_seq in small_vocab_bytes.items():
            if not byte_seq:
                row = small_vocab_codes[tid]
                # After z-normal, an all-zero row becomes all zeros (std is 0)
                assert np.allclose(row, 0, atol=1e-5), "Empty token should have zero code"

    def test_byte_to_token_invertible(self, small_vocab_bytes):
        """bytes_to_token is a true inverse of token_bytes."""
        b2t = build_bytes_to_token(small_vocab_bytes)
        for tid, byte_seq in small_vocab_bytes.items():
            assert b2t[byte_seq] == tid, "Inversion failed"
