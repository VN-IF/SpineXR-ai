"""Tests for modal_app.pinecone_client (AI-11).

We don't talk to a real Pinecone account — `upsert_embedding` takes an
already-initialized index handle, so a `Mock()` substitutes cleanly. For
`get_or_create_index` we only test the disabled-mode short-circuit
(empty api key); the live path needs an integration test with a real key.
"""

from datetime import datetime
from unittest.mock import MagicMock

import numpy as np

from modal_app.pinecone_client import get_or_create_index, upsert_embedding


def _example_kwargs(**overrides):
    defaults = dict(
        vector=np.array([0.1, 0.2, 0.3, 0.4], dtype=np.float32),
        run_id="run-abc",
        s3_key="cases/c1/uploads/u1.dcm",
        upload_id="u1",
        case_id="c1",
        labels=["Osteophytes", "Disc space narrowing"],
    )
    defaults.update(overrides)
    return defaults


class TestGetOrCreateIndex:
    def test_returns_none_when_api_key_empty(self):
        # Empty API key = "Pinecone disabled" mode used in dev/CI without a
        # real account. Caller stores the returned None on self.pinecone_index
        # and upsert_embedding short-circuits.
        result = get_or_create_index(api_key="", name="any", dimension=128)
        assert result is None


class TestUpsertEmbedding:
    def test_returns_false_when_index_is_none(self):
        # The "Pinecone disabled" path — must not raise, must not call into
        # anything, must just return False.
        assert upsert_embedding(None, **_example_kwargs()) is False

    def test_returns_true_when_upsert_succeeds(self):
        index = MagicMock()
        assert upsert_embedding(index, **_example_kwargs()) is True
        index.upsert.assert_called_once()

    def test_swallows_exception_and_returns_false(self):
        # AI-11 explicit requirement: Pinecone failure must NOT bubble up.
        # The endpoint has already POSTed the success callback by this
        # point — raising would force the caller into pointless error
        # handling for an already-completed inference.
        index = MagicMock()
        index.upsert.side_effect = RuntimeError("pinecone is down")
        assert upsert_embedding(index, **_example_kwargs()) is False

    def test_upsert_payload_shape(self):
        # Verify the wire format Pinecone sees: a single-element vectors list
        # with id, values (list of floats), metadata dict.
        index = MagicMock()
        upsert_embedding(index, **_example_kwargs())

        call_kwargs = index.upsert.call_args.kwargs
        assert "vectors" in call_kwargs
        vectors = call_kwargs["vectors"]
        assert len(vectors) == 1
        v = vectors[0]
        assert v["id"] == "run-abc"
        # values is a list (not a numpy array) — Pinecone-client rejects
        # numpy scalar floats in some versions.
        assert isinstance(v["values"], list)
        assert v["values"] == [
            pytest_approx_equal_float(x) for x in [0.1, 0.2, 0.3, 0.4]
        ]

    def test_metadata_contains_all_required_fields(self):
        # AI-11 spec: metadata must include run_id, s3_key, upload_id,
        # case_id, labels (list), timestamp. Timestamp is server-generated
        # so we only check shape + ISO format, not exact value.
        index = MagicMock()
        upsert_embedding(index, **_example_kwargs())

        v = index.upsert.call_args.kwargs["vectors"][0]
        md = v["metadata"]

        assert md["run_id"] == "run-abc"
        assert md["s3_key"] == "cases/c1/uploads/u1.dcm"
        assert md["upload_id"] == "u1"
        assert md["case_id"] == "c1"
        assert md["labels"] == ["Osteophytes", "Disc space narrowing"]

        # Timestamp must be parseable as ISO 8601 with timezone info.
        ts = datetime.fromisoformat(md["timestamp"])
        assert ts.tzinfo is not None, "timestamp must include timezone (UTC)"

    def test_accepts_plain_list_vector(self):
        # The extractor returns numpy, but allow plain list for test fixtures
        # and future flexibility. Must end up as list[float] either way.
        index = MagicMock()
        upsert_embedding(
            index, **_example_kwargs(vector=[0.5, 0.6])
        )
        v = index.upsert.call_args.kwargs["vectors"][0]
        assert v["values"] == [0.5, 0.6]


def pytest_approx_equal_float(value: float):
    """Inline approx helper — Pinecone .tolist() may produce float64 scalars."""
    import pytest

    return pytest.approx(value, abs=1e-6)
