"""Bulk-index the SpineXR training set into Pinecone (AI-12).

Pipeline:
  1. Operator uploads training JPGs once to the `spinexr-training-images`
     Modal Volume via `modal run src/modal_app/indexer.py::upload_images`.
  2. Operator runs `modal run src/modal_app/indexer.py::index_training_set`,
     which dispatches `TrainingIndexer.index_batch` across parallel Modal
     containers via `.map()`. Each container reads its assigned JPGs from
     the mounted Volume, extracts a backbone embedding (AI-11), and
     batch-upserts to Pinecone with ground-truth labels as metadata.

Separate Modal App from `spinexr-inference` (AI-09/10/11) so this bulk
pipeline can run with a longer timeout (15 min/batch vs 60s/request)
without affecting the request-path container's lifecycle config.
"""

from __future__ import annotations

import csv
import os
from collections import defaultdict
from pathlib import Path

import modal

# Same staging/prod isolation pattern as src/modal_app/app.py (AI-13).
MODAL_ENV = os.environ.get("MODAL_ENV", "staging")

# Reuse the inference image but extend it with pandas for CSV parsing
# inside the local_entrypoints (annotations join). pandas isn't needed
# in the container at all — the indexer methods just take pre-built dicts.
inference_image = (
    modal.Image.debian_slim(python_version="3.11")
    # libgl1 + libglib2.0-0: ultralytics pulls opencv-python (non-headless) as
    # a transitive dep, which needs libGL.so.1 at import time.
    .apt_install("libgl1", "libglib2.0-0")
    .pip_install(
        "ultralytics>=8.1.0,<9.0",
        "Pillow>=10.0.0",
        "pydicom>=3.0.0",
        "opencv-python-headless>=4.8.0",
        "numpy>=1.24.0,<2.0",
        "pyyaml>=6.0",
        "pinecone>=3.0.0",
        "tqdm>=4.65.0",
    )
    .add_local_python_source("modal_app")
    .add_local_file("configs/classes.yaml", remote_path="/configs/classes.yaml")
)

CLASSES_YAML_PATH = "/configs/classes.yaml"

# Reuse the same weights volume as the inference endpoint — we want the
# same model both serving requests and indexing the training set so
# embeddings live in the same space.
weights_volume = modal.Volume.from_name("spinexr-weights", create_if_missing=True)
WEIGHTS_MOUNT = "/weights"
WEIGHTS_PATH = f"{WEIGHTS_MOUNT}/best.pt"

# New Volume holding the training JPGs. One-time upload via
# `modal run src/modal_app/indexer.py::upload_images`.
training_images_volume = modal.Volume.from_name(
    "spinexr-training-images", create_if_missing=True
)
TRAINING_IMAGES_MOUNT = "/training-images"

app = modal.App(f"spinexr-indexer-{MODAL_ENV}")

# Pinecone batch size — caps both the Modal-side batch ingest and the
# Pinecone upsert call. 100 keeps under Pinecone's per-request limit on
# the free tier and amortizes HTTP overhead.
PINECONE_BATCH_SIZE = 100


# ---------------------------------------------------------------------------
# Pure helpers (testable without Modal)
# ---------------------------------------------------------------------------
def load_train_ids(splits_file: Path) -> list[str]:
    """Read a YOLO-style splits file and return unique image_ids in order.

    `splits_file` looks like:
        interim/images/train/<image_id>.jpg
        interim/images/train/<image_id>.jpg
        ...
    Duplicate lines (same image appearing in multiple annotation rows) are
    deduped while preserving first-seen order.
    """
    seen: set[str] = set()
    ordered: list[str] = []
    with open(splits_file) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            image_id = Path(line).stem
            if image_id not in seen:
                seen.add(image_id)
                ordered.append(image_id)
    return ordered


def group_labels_by_image_id(
    annotations_csv: Path,
) -> dict[str, tuple[str, list[str]]]:
    """Read normalized annotations CSV → {image_id: (study_id, sorted unique labels)}.

    Filters out "No finding" — the AI-11 metadata schema only stores
    positive lesion types. An image with only "No finding" rows ends up
    with an empty labels list (which is still useful to index — it tells
    similar-case search "this looks like a clean spine").
    """
    by_image: dict[str, dict] = defaultdict(lambda: {"study_id": "", "labels": set()})
    with open(annotations_csv, newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            image_id = row["image_id"]
            entry = by_image[image_id]
            entry["study_id"] = row.get("study_id", "")
            lesion = row.get("lesion_type", "").strip()
            if lesion and lesion != "No finding":
                entry["labels"].add(lesion)
    return {
        image_id: (entry["study_id"], sorted(entry["labels"]))
        for image_id, entry in by_image.items()
    }


def chunk_items(items: list, size: int) -> list[list]:
    """Split `items` into consecutive chunks of `size`. Last chunk may be shorter."""
    return [items[i : i + size] for i in range(0, len(items), size)]


# ---------------------------------------------------------------------------
# Modal indexer class
# ---------------------------------------------------------------------------
@app.cls(
    image=inference_image,
    gpu="T4",
    timeout=900,  # 15 min per batch — generous to absorb cold start + 100 images
    volumes={
        WEIGHTS_MOUNT: weights_volume,
        TRAINING_IMAGES_MOUNT: training_images_volume,
    },
    secrets=[modal.Secret.from_name(f"spinexr-pinecone-{MODAL_ENV}")],
    min_containers=0,
    scaledown_window=120,
)
class TrainingIndexer:
    @modal.enter()
    def setup(self):
        """Load YOLO + open Pinecone once per container."""
        import os

        from ultralytics import YOLO

        from modal_app.embedding import probe_embedding_dim
        from modal_app.pinecone_client import get_or_create_index

        self.model = YOLO(WEIGHTS_PATH)
        self.embedding_dim = probe_embedding_dim(self.model)
        self.pinecone_index = get_or_create_index(
            api_key=os.environ.get("PINECONE_API_KEY", ""),
            name=os.environ.get("PINECONE_INDEX_NAME", "spinexr-cases-dev"),
            dimension=self.embedding_dim,
        )
        if self.pinecone_index is None:
            raise RuntimeError(
                "Pinecone not configured (PINECONE_API_KEY missing). "
                "AI-12 requires a live index to write into."
            )
        print(f"[indexer] model loaded, embedding_dim={self.embedding_dim}")

    @modal.method()
    def list_indexed_ids(self) -> list[str]:
        """Return every vector ID currently in the index — for resume."""
        from modal_app.pinecone_client import list_all_ids

        return sorted(list_all_ids(self.pinecone_index))

    @modal.method()
    def total_vectors(self) -> int:
        """Total vector count, queried from Pinecone index stats."""
        stats = self.pinecone_index.describe_index_stats()
        return int(stats.get("total_vector_count", 0))

    @modal.method()
    def index_batch(self, items: list[dict]) -> int:
        """Embed + batch-upsert one chunk of training images. Returns count written.

        `items`: list of {"image_id": str, "study_id": str, "labels": list[str]}.
        Bytes are read from the mounted volume on the container, so the caller
        only ships metadata — keeps the per-call payload to a few KB regardless
        of image count.
        """
        from modal_app.embedding import predict_with_embedding
        from modal_app.pinecone_client import upsert_training_batch
        from modal_app.preprocessing import preprocess_for_yolo

        batch = []
        for item in items:
            image_id = item["image_id"]
            jpg_path = Path(TRAINING_IMAGES_MOUNT) / f"{image_id}.jpg"
            if not jpg_path.exists():
                print(f"[indexer] missing JPG for {image_id} — skipped")
                continue

            image_bytes = jpg_path.read_bytes()
            arr, _, _ = preprocess_for_yolo(image_bytes, is_dicom=False)
            _, embedding = predict_with_embedding(self.model, arr, verbose=False)

            batch.append(
                {
                    "image_id": image_id,
                    "study_id": item["study_id"],
                    "labels": item["labels"],
                    "vector": embedding,
                }
            )

        return upsert_training_batch(self.pinecone_index, batch)


# ---------------------------------------------------------------------------
# Local entrypoints — orchestration glue (run with `modal run`)
# ---------------------------------------------------------------------------
@app.local_entrypoint()
def upload_images(images_dir: str = "data/interim/images/train") -> None:
    """Upload all JPGs under `images_dir` to the spinexr-training-images Volume.

    One-time setup before the first `index_training_set` run. Re-running
    re-uploads (force=True overwrites), useful if you regenerate the
    converted JPGs.
    """
    src = Path(images_dir)
    if not src.is_dir():
        print(f"{src} is not a directory")
        return
    jpgs = sorted(src.glob("*.jpg"))
    print(f"Found {len(jpgs)} JPGs in {src}")
    if not jpgs:
        return
    with training_images_volume.batch_upload(force=True) as batch:
        for jpg in jpgs:
            batch.put_file(str(jpg), f"/{jpg.name}")
    print(f"Uploaded {len(jpgs)} files to volume 'spinexr-training-images'")


@app.local_entrypoint()
def index_training_set(
    annotations_csv: str = "data/interim/annotations_normalized_train.csv",
    splits_file: str = "data/splits/train.txt",
    batch_size: int = PINECONE_BATCH_SIZE,
) -> None:
    """Orchestrate the AI-12 indexing run.

    1. Load train split + group ground-truth labels by image_id.
    2. Ask Pinecone what's already there → skip those (resume).
    3. Chunk the remainder + dispatch via TrainingIndexer.index_batch.map().
    4. Print total vector count when done.
    """
    from tqdm import tqdm

    train_ids = load_train_ids(Path(splits_file))
    labels_by_id = group_labels_by_image_id(Path(annotations_csv))

    items = [
        {
            "image_id": image_id,
            "study_id": labels_by_id.get(image_id, ("", []))[0],
            "labels": labels_by_id.get(image_id, ("", []))[1],
        }
        for image_id in train_ids
    ]
    print(f"Train set: {len(items)} unique image_ids")

    indexer = TrainingIndexer()
    existing = set(indexer.list_indexed_ids.remote())
    print(f"Pinecone already has: {len(existing)} vectors")

    todo = [it for it in items if it["image_id"] not in existing]
    print(f"To index this run: {len(todo)}")

    if not todo:
        total = indexer.total_vectors.remote()
        print(f"Nothing to do. Index total: {total}")
        return

    batches = chunk_items(todo, batch_size)
    upserted = 0
    for n in tqdm(
        indexer.index_batch.map(batches),
        total=len(batches),
        desc="Indexing",
    ):
        upserted += n

    total = indexer.total_vectors.remote()
    print(f"Done. Upserted {upserted} new vectors. Index total: {total}")
