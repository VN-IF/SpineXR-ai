"""Tests for the Modal embedding extractor (AI-11) — pool_and_normalize.

`predict_with_embedding` and `probe_embedding_dim` need a real YOLO model to
exercise the forward hook, so they're left to integration testing (running
`modal serve` against a real .pt). This file tests the pure pooling /
normalization function in isolation — numpy and torch-tensor-like inputs,
zero-norm edge case, malformed shapes.
"""

import numpy as np
import pytest

from modal_app.embedding import pool_and_normalize


class _FakeTorchTensor:
    """Minimal duck-type stand-in for torch.Tensor.

    pool_and_normalize uses `hasattr(features, "detach")` to detect tensors
    and then chains `.detach().cpu().numpy()`. We mimic that chain without
    importing torch (which would pull GPU runtime into a unit test).
    """

    def __init__(self, arr: np.ndarray):
        self._arr = arr

    def detach(self):
        return self

    def cpu(self):
        return self

    def numpy(self):
        return self._arr


class TestPoolAndNormalize:
    def test_4d_input_gap_then_l2_normalize(self):
        # (B, C, H, W) — typical YOLO backbone activation shape. After GAP
        # over (H, W) we get a (C,) vector, then L2 norm to unit length.
        rng = np.random.default_rng(0)
        feat = rng.standard_normal((1, 16, 8, 8)).astype(np.float32)

        emb = pool_and_normalize(feat)

        assert emb.shape == (16,)
        assert emb.dtype == np.float32
        assert np.linalg.norm(emb) == pytest.approx(1.0, abs=1e-5)
        # Per-channel mean equals what GAP should produce, then scaled by
        # the inverse L2 norm — verify against a recomputation.
        expected = feat.mean(axis=(2, 3))[0]
        expected = expected / np.linalg.norm(expected)
        np.testing.assert_allclose(emb, expected, atol=1e-6)

    def test_2d_input_skips_gap_just_normalizes(self):
        # (B, C) — model already pooled. Just take batch 0 and L2 norm.
        feat = np.array([[3.0, 4.0]], dtype=np.float32)
        emb = pool_and_normalize(feat)
        assert emb.shape == (2,)
        assert emb.dtype == np.float32
        # ||(3, 4)|| = 5 -> normalized is (0.6, 0.8).
        np.testing.assert_allclose(emb, [0.6, 0.8])

    def test_torch_like_tensor_is_detached_and_converted(self):
        # Hook returns a torch.Tensor in production; the function must
        # detach + cpu + numpy() it before processing.
        rng = np.random.default_rng(1)
        underlying = rng.standard_normal((1, 8, 4, 4)).astype(np.float32)
        tensor = _FakeTorchTensor(underlying)

        emb = pool_and_normalize(tensor)

        assert emb.shape == (8,)
        # Result should match the same input flowing through as plain numpy.
        np.testing.assert_allclose(emb, pool_and_normalize(underlying))

    def test_zero_input_returns_zero_vector_without_crash(self):
        # Pathological: all-dead activations (a model bug or untrained
        # weights). Function must not divide by zero — returns zeros, lets
        # the upsert proceed (Pinecone accepts zero vectors; ranking against
        # them is undefined but won't crash).
        feat = np.zeros((1, 4, 2, 2), dtype=np.float32)
        emb = pool_and_normalize(feat)
        assert emb.shape == (4,)
        assert np.all(emb == 0)

    def test_1d_input_passes_through_just_normalized(self):
        # A 1-D vector is treated as already-pooled — no GAP, just L2 norm.
        # Lets the function compose cleanly when the caller pre-pools (e.g.,
        # in a future probe path).
        feat = np.array([3.0, 4.0], dtype=np.float32)
        emb = pool_and_normalize(feat)
        np.testing.assert_allclose(emb, [0.6, 0.8])

    @pytest.mark.parametrize("shape", [(1, 1, 4, 4, 4), (4, 4, 4)])
    def test_malformed_shape_raises_value_error(self, shape):
        # 3-D and 5-D inputs are misuse — surface loud rather than silently
        # mangle. (1-D and 2-D and 4-D are all valid: covered above.)
        feat = np.zeros(shape, dtype=np.float32)
        with pytest.raises(ValueError, match="Expected 4-D"):
            pool_and_normalize(feat)
