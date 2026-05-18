"""Pinecone client wrappers for the SpineXR Modal pipelines (AI-11 + AI-12).

Two distinct write paths share this module:
  * `upsert_embedding` (AI-11) — single-vector fire-and-forget after each
    online inference. Failures are logged and swallowed.
  * `upsert_training_batch` (AI-12) — batch upsert of training-set vectors
    with ground-truth metadata. Caller surfaces failures, not us.

`get_or_create_index` is shared infra: idempotent index init called once
at container start (after the embedding dim has been probed from the
model).

`list_all_ids` supports AI-12 resume: enumerates IDs already in the index
so a re-run skips work that's already been done.

`pinecone` is imported lazily inside `get_or_create_index` so this module
can be imported (and unit-tested) without pinecone-client installed locally.
The other functions just call methods on the `index` handle passed in,
which lets tests inject a Mock easily.
"""

import logging
from datetime import UTC, datetime

logger = logging.getLogger(__name__)


def get_or_create_index(
    *,
    api_key: str,
    name: str,
    dimension: int,
    metric: str = "cosine",
    region: str = "us-east-1",
):
    """Initialize Pinecone and ensure the named index exists at `dimension`.

    Returns:
        The Pinecone Index handle on success, or None if `api_key` is empty
        (treated as "Pinecone disabled" — useful for local dev / CI without
        a real key).

    Pinecone API errors propagate from here so the caller (the @modal.enter
    method) can log and continue with `self.pinecone_index = None`, which
    `upsert_embedding` then treats as a no-op.
    """
    if not api_key:
        logger.info(
            "[pinecone] PINECONE_API_KEY not set — similar-case retrieval disabled"
        )
        return None

    from pinecone import Pinecone, ServerlessSpec

    pc = Pinecone(api_key=api_key)
    existing_names = pc.list_indexes().names()
    if name not in existing_names:
        logger.info(
            "[pinecone] creating index %s (dim=%d, metric=%s)", name, dimension, metric
        )
        pc.create_index(
            name=name,
            dimension=dimension,
            metric=metric,
            spec=ServerlessSpec(cloud="aws", region=region),
        )
    return pc.Index(name)


def upsert_embedding(
    index,
    *,
    vector,
    run_id: str,
    s3_key: str,
    upload_id: str,
    case_id: str,
    labels: list[str],
) -> bool:
    """Upsert a single embedding + metadata. Returns True on success, False on any failure.

    Idempotent on `run_id`: re-upserting the same run_id overwrites. This is
    deliberate — a retry after a transient failure shouldn't pollute the
    index with duplicate vectors for the same logical inference.

    The broad `except Exception` is intentional. By the time this function
    runs, inference has already succeeded and the backend has received its
    callback. Raising here would force the caller into pointless error
    handling (the run is already "done" from the backend's point of view)
    and there's no failure mode where adding the vector later is wrong —
    the next inference for the same case will re-upsert anyway.
    """
    if index is None:
        return False

    values = vector.tolist() if hasattr(vector, "tolist") else list(vector)
    try:
        index.upsert(
            vectors=[
                {
                    "id": run_id,
                    "values": values,
                    "metadata": {
                        "run_id": run_id,
                        "s3_key": s3_key,
                        "upload_id": upload_id,
                        "case_id": case_id,
                        "labels": labels,
                        "timestamp": datetime.now(UTC).isoformat(),
                    },
                }
            ]
        )
        return True
    except Exception as e:
        logger.warning("[pinecone] upsert failed for run %s: %s", run_id, e)
        return False


def list_all_ids(index, *, page_size: int = 100) -> set[str]:
    """Paginate through all vector IDs in the index. Returns a set for O(1) lookups.

    Used by AI-12's training-set indexer to skip already-indexed image_ids
    on resume. For ~10K vectors this is ~100 round-trips at page_size=100,
    well under a minute. For larger indexes consider increasing page_size
    (Pinecone caps it at 100 for serverless as of v3 SDK).

    Errors propagate — unlike `upsert_embedding`, this is called by an
    orchestrator that needs to know if Pinecone is unreachable BEFORE
    spending GPU minutes on indexing.
    """
    if index is None:
        return set()

    ids: set[str] = set()
    for page in index.list(limit=page_size):
        ids.update(page)
    return ids


def upsert_training_batch(index, batch: list[dict]) -> int:
    """Batch-upsert training-set vectors. Returns the number of vectors written.

    `batch` items must be dicts with keys:
        image_id  (str)   — used as the Pinecone vector ID
        vector    (list[float] | numpy.ndarray) — L2-normalized embedding
        study_id  (str)
        labels    (list[str]) — ground-truth lesion types from annotations

    Metadata schema is intentionally different from `upsert_embedding`:
    no run_id/upload_id/case_id (those are runtime-only concepts), and a
    `source: "training"` tag so downstream similarity search can filter
    training vs runtime vectors if needed.

    Errors propagate — the caller (AI-12 orchestrator) needs to react to
    partial failures, e.g. retry the batch or stop the script.
    """
    if index is None or not batch:
        return 0

    vectors = []
    for item in batch:
        v = item["vector"]
        values = v.tolist() if hasattr(v, "tolist") else list(v)
        vectors.append(
            {
                "id": item["image_id"],
                "values": values,
                "metadata": {
                    "image_id": item["image_id"],
                    "study_id": item["study_id"],
                    "labels": item["labels"],
                    "source": "training",
                    "indexed_at": datetime.now(UTC).isoformat(),
                },
            }
        )
    index.upsert(vectors=vectors)
    return len(vectors)
