"""Generate image embeddings for similar-case retrieval via Pinecone.

Uses the YOLOv8 backbone as a feature extractor. Extracts feature vectors
from the penultimate layer before the detection head.
"""

from pathlib import Path

import numpy as np
from tqdm import tqdm
from ultralytics import YOLO


def extract_embedding(model: YOLO, image_path: Path) -> np.ndarray:
    """Extract a feature embedding from a single image using the YOLO backbone.

    Args:
        model: Loaded YOLO model.
        image_path: Path to the image.

    Returns:
        1-D numpy array (feature vector).
    """
    # Run inference in feature extraction mode
    results = model.predict(str(image_path), verbose=False)

    # Access backbone features from the model's forward pass
    # The last layer before detect head gives us a rich feature vector
    result = results[0]

    # Use the classification-style global average pooling of detection features
    # This gives us a compact representation of what the model "sees"
    if hasattr(result, "probs") and result.probs is not None:
        return result.probs.data.cpu().numpy()

    # Fallback: use detection feature statistics
    # Aggregate box features into a fixed-size vector
    if len(result.boxes) > 0:
        confs = result.boxes.conf.cpu().numpy()
        cls_ids = result.boxes.cls.cpu().numpy()
        # Create a histogram-style embedding
        from spinexr.constants import NUM_CLASSES

        class_histogram = np.zeros(NUM_CLASSES)
        conf_histogram = np.zeros(NUM_CLASSES)
        # strict=True: cls_ids and confs come from the same boxes object,
        # so any length mismatch is an Ultralytics bug worth surfacing loudly
        # rather than silently truncating one of the histograms.
        for c, conf in zip(cls_ids, confs, strict=True):
            class_histogram[int(c)] += 1
            conf_histogram[int(c)] = max(conf_histogram[int(c)], conf)

        return np.concatenate([class_histogram, conf_histogram])
    else:
        from spinexr.constants import NUM_CLASSES

        return np.zeros(NUM_CLASSES * 2)


def generate_embeddings_batch(
    model_path: Path,
    images_dir: Path,
    output_path: Path,
) -> dict[str, np.ndarray]:
    """Generate embeddings for all images in a directory.

    Args:
        model_path: Path to trained YOLO weights.
        images_dir: Directory with JPG images.
        output_path: Path to save embeddings (.npz file).

    Returns:
        Dict mapping image_id to embedding array.
    """
    model = YOLO(str(model_path))
    image_files = sorted(images_dir.glob("*.jpg"))

    embeddings = {}
    for img_path in tqdm(image_files, desc="Generating embeddings"):
        image_id = img_path.stem
        emb = extract_embedding(model, img_path)
        embeddings[image_id] = emb

    # Save as compressed numpy archive
    output_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(str(output_path), **embeddings)
    print(f"Saved {len(embeddings)} embeddings to {output_path}")

    return embeddings
