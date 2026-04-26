"""Pinecone-based similar case retrieval for SpineXR.

Indexes image embeddings in Pinecone and retrieves similar historical cases
to support clinical decision-making (RAG for medical images).
"""

import os
from pathlib import Path

import numpy as np
from pinecone import Pinecone, ServerlessSpec


def get_pinecone_client() -> Pinecone:
    """Initialize Pinecone client from environment variable."""
    api_key = os.environ.get("PINECONE_API_KEY")
    if not api_key:
        raise RuntimeError("PINECONE_API_KEY environment variable not set")
    return Pinecone(api_key=api_key)


def create_index(
    index_name: str = "spinexr-cases",
    dimension: int = 14,  # NUM_CLASSES * 2 from embeddings.py
    metric: str = "cosine",
) -> None:
    """Create a Pinecone index for SpineXR embeddings."""
    pc = get_pinecone_client()

    if index_name not in pc.list_indexes().names():
        pc.create_index(
            name=index_name,
            dimension=dimension,
            metric=metric,
            spec=ServerlessSpec(cloud="aws", region="us-east-1"),
        )
        print(f"Created Pinecone index: {index_name} (dim={dimension}, metric={metric})")
    else:
        print(f"Index {index_name} already exists")


def upsert_embeddings(
    embeddings_path: Path,
    annotations_path: Path,
    index_name: str = "spinexr-cases",
    batch_size: int = 100,
) -> int:
    """Upload embeddings to Pinecone with metadata.

    Args:
        embeddings_path: Path to .npz file with embeddings.
        annotations_path: Path to normalized annotations CSV.
        index_name: Pinecone index name.
        batch_size: Upload batch size.

    Returns:
        Number of vectors upserted.
    """
    import pandas as pd

    pc = get_pinecone_client()
    index = pc.Index(index_name)

    # Load embeddings
    data = np.load(str(embeddings_path))
    image_ids = list(data.keys())

    # Load annotations for metadata
    annotations = pd.read_csv(annotations_path)
    image_metadata = {}
    for image_id, group in annotations.groupby("image_id"):
        lesion_types = group["lesion_type"].unique().tolist()
        study_id = group["study_id"].iloc[0]
        image_metadata[image_id] = {
            "study_id": study_id,
            "lesion_types": lesion_types,
            "num_lesions": len(group[group["lesion_type"] != "No finding"]),
        }

    # Batch upsert
    vectors = []
    for image_id in image_ids:
        embedding = data[image_id].tolist()
        metadata = image_metadata.get(
            image_id, {"study_id": "", "lesion_types": [], "num_lesions": 0}
        )
        vectors.append(
            {
                "id": image_id,
                "values": embedding,
                "metadata": metadata,
            }
        )

    total = 0
    for i in range(0, len(vectors), batch_size):
        batch = vectors[i : i + batch_size]
        index.upsert(vectors=batch)
        total += len(batch)

    print(f"Upserted {total} vectors to Pinecone index '{index_name}'")
    return total


def search_similar(
    query_embedding: np.ndarray,
    top_k: int = 5,
    index_name: str = "spinexr-cases",
) -> list[dict]:
    """Find similar cases in Pinecone.

    Args:
        query_embedding: 1-D embedding vector for the query image.
        top_k: Number of similar cases to return.
        index_name: Pinecone index name.

    Returns:
        List of dicts with keys: image_id, similarity_score, study_id, lesion_types.
    """
    pc = get_pinecone_client()
    index = pc.Index(index_name)

    results = index.query(
        vector=query_embedding.tolist(),
        top_k=top_k,
        include_metadata=True,
    )

    similar_cases = []
    for match in results["matches"]:
        similar_cases.append(
            {
                "image_id": match["id"],
                "similarity_score": float(match["score"]),
                "study_id": match["metadata"].get("study_id", ""),
                "lesion_types": match["metadata"].get("lesion_types", []),
            }
        )

    return similar_cases
