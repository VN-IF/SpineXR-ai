"""Tests for the AI-12 training-set indexer.

Focuses on the pure orchestration helpers in `src/modal_app/indexer.py` and the
training-batch path in `src/modal_app/pinecone_client.py`. The Modal-class
methods (`@modal.enter`, `@modal.method`) need a real GPU container to
exercise and are left to integration testing.
"""

from unittest.mock import MagicMock

import numpy as np
import pytest

from modal_app.indexer import (
    chunk_items,
    group_labels_by_image_id,
    load_train_ids,
)
from modal_app.pinecone_client import list_all_ids, upsert_training_batch


# ---------------------------------------------------------------------------
# load_train_ids
# ---------------------------------------------------------------------------
class TestLoadTrainIds:
    def test_dedupes_and_preserves_order(self, tmp_path):
        # The real train.txt has each image_id appear once per annotation
        # row — same image can show up 1-7 times. Dedupe must keep
        # first-seen ordering so re-runs are deterministic.
        splits = tmp_path / "train.txt"
        splits.write_text(
            "interim/images/train/aaa.jpg\n"
            "interim/images/train/bbb.jpg\n"
            "interim/images/train/aaa.jpg\n"  # duplicate
            "interim/images/train/ccc.jpg\n"
        )
        assert load_train_ids(splits) == ["aaa", "bbb", "ccc"]

    def test_ignores_blank_lines(self, tmp_path):
        splits = tmp_path / "train.txt"
        splits.write_text("\ninterim/images/train/x.jpg\n\n")
        assert load_train_ids(splits) == ["x"]


# ---------------------------------------------------------------------------
# group_labels_by_image_id
# ---------------------------------------------------------------------------
class TestGroupLabelsByImageId:
    def _write_csv(self, path, rows):
        header = "study_id,series_id,image_id,lesion_type,xmin,ymin,xmax,ymax\n"
        path.write_text(header + "\n".join(rows) + "\n")

    def test_merges_labels_per_image(self, tmp_path):
        # img1 has two distinct lesions across two annotation rows.
        csv_path = tmp_path / "ann.csv"
        self._write_csv(
            csv_path,
            [
                "s1,ser1,img1,Osteophytes,1,2,3,4",
                "s1,ser1,img1,Disc space narrowing,5,6,7,8",
                "s2,ser2,img2,Vertebral collapse,1,2,3,4",
            ],
        )
        result = group_labels_by_image_id(csv_path)
        assert result["img1"] == ("s1", ["Disc space narrowing", "Osteophytes"])
        assert result["img2"] == ("s2", ["Vertebral collapse"])

    def test_filters_no_finding(self, tmp_path):
        # "No finding" rows must NOT appear in labels — they encode the
        # absence of a lesion. Image still appears in the dict (so it can
        # be indexed as a clean-spine reference).
        csv_path = tmp_path / "ann.csv"
        self._write_csv(
            csv_path,
            [
                "s1,ser1,img1,No finding,,,,",
                "s1,ser1,img1,Osteophytes,1,2,3,4",
                "s3,ser3,img3,No finding,,,,",
            ],
        )
        result = group_labels_by_image_id(csv_path)
        assert result["img1"] == ("s1", ["Osteophytes"])
        assert result["img3"] == ("s3", [])

    def test_deduplicates_labels(self, tmp_path):
        # Same lesion annotated by multiple radiologists → one entry.
        csv_path = tmp_path / "ann.csv"
        self._write_csv(
            csv_path,
            [
                "s1,ser1,img1,Osteophytes,1,2,3,4",
                "s1,ser1,img1,Osteophytes,10,20,30,40",
            ],
        )
        result = group_labels_by_image_id(csv_path)
        assert result["img1"] == ("s1", ["Osteophytes"])


# ---------------------------------------------------------------------------
# chunk_items
# ---------------------------------------------------------------------------
class TestChunkItems:
    def test_full_chunks(self):
        assert chunk_items([1, 2, 3, 4], 2) == [[1, 2], [3, 4]]

    def test_last_chunk_short(self):
        # Trailing partial chunk is preserved, not dropped.
        assert chunk_items([1, 2, 3, 4, 5], 2) == [[1, 2], [3, 4], [5]]

    def test_empty_input(self):
        assert chunk_items([], 100) == []


# ---------------------------------------------------------------------------
# list_all_ids
# ---------------------------------------------------------------------------
class TestListAllIds:
    def test_returns_empty_when_index_none(self):
        # Disabled-Pinecone mode (no API key) should be a no-op set, not
        # crash. Callers downstream (the indexer's resume logic) treat
        # an empty set as "nothing indexed yet."
        assert list_all_ids(None) == set()

    def test_paginates_and_unions_pages(self):
        # index.list() is a generator of pages — each page is itself an
        # iterable of IDs. The helper must walk the generator and union.
        index = MagicMock()
        index.list.return_value = iter([["a", "b"], ["c"], ["d", "e"]])
        assert list_all_ids(index, page_size=2) == {"a", "b", "c", "d", "e"}
        index.list.assert_called_once_with(limit=2)


# ---------------------------------------------------------------------------
# upsert_training_batch
# ---------------------------------------------------------------------------
class TestUpsertTrainingBatch:
    def _item(self, **overrides):
        defaults = dict(
            image_id="img1",
            study_id="study1",
            labels=["Osteophytes"],
            vector=np.array([0.1, 0.2, 0.3], dtype=np.float32),
        )
        defaults.update(overrides)
        return defaults

    def test_returns_zero_when_index_none(self):
        assert upsert_training_batch(None, [self._item()]) == 0

    def test_returns_zero_when_batch_empty(self):
        index = MagicMock()
        assert upsert_training_batch(index, []) == 0
        index.upsert.assert_not_called()

    def test_returns_count_and_calls_upsert_once(self):
        # The whole point of batching: one upsert call per chunk.
        index = MagicMock()
        batch = [self._item(image_id=f"img{i}") for i in range(5)]
        assert upsert_training_batch(index, batch) == 5
        index.upsert.assert_called_once()

    def test_vector_values_are_plain_floats(self):
        # Pinecone-client rejects numpy scalars in some versions — values
        # must be a list of native Python floats.
        index = MagicMock()
        upsert_training_batch(index, [self._item()])
        vectors = index.upsert.call_args.kwargs["vectors"]
        assert vectors[0]["values"] == [
            pytest.approx(0.1, abs=1e-6),
            pytest.approx(0.2, abs=1e-6),
            pytest.approx(0.3, abs=1e-6),
        ]

    def test_metadata_schema(self):
        # AI-12 metadata is intentionally different from AI-11's runtime
        # upsert — no run_id/upload_id/case_id, plus a source="training"
        # tag and an indexed_at timestamp.
        index = MagicMock()
        upsert_training_batch(index, [self._item()])
        md = index.upsert.call_args.kwargs["vectors"][0]["metadata"]
        assert md["image_id"] == "img1"
        assert md["study_id"] == "study1"
        assert md["labels"] == ["Osteophytes"]
        assert md["source"] == "training"
        assert "indexed_at" in md
        # No runtime fields leaking in:
        assert "run_id" not in md
        assert "upload_id" not in md
        assert "case_id" not in md

    def test_pinecone_id_equals_image_id(self):
        # The Pinecone vector ID must be the image_id (stable, dedupes
        # across runs — that's how resume works).
        index = MagicMock()
        upsert_training_batch(index, [self._item(image_id="abc123")])
        v = index.upsert.call_args.kwargs["vectors"][0]
        assert v["id"] == "abc123"
