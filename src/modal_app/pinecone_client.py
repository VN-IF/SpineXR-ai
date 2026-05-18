"""Pinecone client wrappers for the SpineXR Modal inference endpoint (AI-11).

Two responsibilities, kept as two separate functions:
  1. `get_or_create_index` — idempotent index init, called once at container
     start once we've probed the embedding dimension from the loaded model.
  2. `upsert_embedding` — fire-and-forget single-vector upsert per inference.

Both isolate the caller from Pinecone errors. A missing API key, a network
blip, or an unexpected Pinecone API response logs a warning and returns
False/None rather than raising. AI-11 explicitly states:
    "Nếu Pinecone upsert fail: log warning, không fail toàn bộ inference job"
Similar-case retrieval is a nice-to-have on top of inference; it must never
take the primary flow down with it.

`pinecone` is imported lazily inside `get_or_create_index` so this module
can be imported (and unit-tested) without pinecone-client installed locally.
`upsert_embedding` doesn't import pinecone at all — it just calls methods
on the `index` handle passed in, which lets tests inject a Mock easily.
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
