"""Create a stratified 500-image subset for Week 1 prototyping.

Selects images proportionally to the full dataset's class distribution.
Creates symlinks to avoid duplicating data.
"""

import json
from pathlib import Path

import pandas as pd
from sklearn.model_selection import StratifiedShuffleSplit

from spinexr.constants import PROTOTYPE_N_IMAGES, RANDOM_SEED


def create_prototype_subset(
    annotations: pd.DataFrame,
    images_dir: Path,
    labels_dir: Path,
    output_dir: Path,
    n_images: int = PROTOTYPE_N_IMAGES,
    seed: int = RANDOM_SEED,
) -> list[str]:
    """Create a small stratified subset for rapid prototyping.

    Args:
        annotations: Normalized annotations DataFrame.
        images_dir: Directory with converted JPG images.
        labels_dir: Directory with YOLO label files.
        output_dir: Root output directory for the subset.
        n_images: Number of images to sample.
        seed: Random seed.

    Returns:
        List of sampled image_ids.
    """
    # Get unique images with their primary label
    image_labels = annotations.groupby("image_id")["lesion_type"].first().reset_index()

    # Only include images that have been converted
    available = {p.stem for p in images_dir.glob("*.jpg")}
    image_labels = image_labels[image_labels["image_id"].isin(available)]

    if len(image_labels) <= n_images:
        print(f"Only {len(image_labels)} images available, using all.")
        sampled_ids = image_labels["image_id"].tolist()
    else:
        splitter = StratifiedShuffleSplit(n_splits=1, train_size=n_images, random_state=seed)
        idx, _ = next(splitter.split(image_labels, image_labels["lesion_type"]))
        sampled_ids = image_labels.iloc[idx]["image_id"].tolist()

    # Create output directories and symlinks
    img_out = output_dir / "images" / "train"
    lbl_out = output_dir / "labels" / "train"
    img_out.mkdir(parents=True, exist_ok=True)
    lbl_out.mkdir(parents=True, exist_ok=True)

    import shutil

    copied_images = 0
    missing_images = 0
    for image_id in sampled_ids:
        src_img = images_dir / f"{image_id}.jpg"
        src_lbl = labels_dir / f"{image_id}.txt"
        dst_img = img_out / f"{image_id}.jpg"
        dst_lbl = lbl_out / f"{image_id}.txt"

        # Use copy on Windows (symlinks require elevated permissions). Count
        # only successful image copies — the previous `linked += 1` ran even
        # when the source JPG was missing, silently inflating the manifest.
        if src_img.exists():
            if not dst_img.exists():
                shutil.copy2(str(src_img), str(dst_img))
            copied_images += 1
        else:
            missing_images += 1

        if src_lbl.exists() and not dst_lbl.exists():
            shutil.copy2(str(src_lbl), str(dst_lbl))

    # Save sample manifest
    manifest = {"n_images": len(sampled_ids), "seed": seed, "image_ids": sorted(sampled_ids)}
    (output_dir / "sample_manifest.json").write_text(json.dumps(manifest, indent=2))

    print(f"✓ Created prototype subset: {copied_images} images in {output_dir}")
    if missing_images:
        print(f"  ⚠ {missing_images} sampled image_id(s) had no JPG on disk")
    return sampled_ids
