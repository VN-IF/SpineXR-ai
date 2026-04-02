#!/usr/bin/env python3
"""Reorganize raw VinDr-SpineXR data into the 3-tier directory structure.

Moves data/ contents into data/raw/ and creates data/interim/ and data/processed/ trees.
Uses os.rename (instant on same filesystem — no copy needed for 37GB).

Usage:
    python scripts/organize_raw_data.py
"""

import shutil
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"


def organize() -> None:
    raw_dir = DATA_DIR / "raw"

    # Check if already organized
    if raw_dir.exists() and (raw_dir / "annotations").exists():
        print("[OK] Data already organized (data/raw/annotations/ exists). Skipping.")
        return

    # Check source data exists
    annotations_dir = DATA_DIR / "annotations"
    if not annotations_dir.exists():
        print("[ERROR] No data/annotations/ found. Place VinDr-SpineXR data in data/ first.")
        sys.exit(1)

    print("Moving data/ contents into data/raw/ ...")
    raw_dir.mkdir(exist_ok=True)

    # Files and directories to move
    items_to_move = [
        "annotations",
        "train_images",
        "test_images",
        "LICENSE.txt",
        "SHA256SUMS.txt",
        "supplemental_file_DICOM_tags_SpineXR.pdf",
    ]

    for item_name in items_to_move:
        src = DATA_DIR / item_name
        dst = raw_dir / item_name
        if src.exists() and not dst.exists():
            print(f"  {item_name} -> raw/{item_name}")
            shutil.move(str(src), str(dst))
        elif dst.exists():
            print(f"  {item_name} already in raw/, skipping")
        else:
            print(f"  {item_name} not found, skipping")

    # Create interim directory structure
    interim_dir = DATA_DIR / "interim"
    for subdir in ["images/train", "images/test"]:
        (interim_dir / subdir).mkdir(parents=True, exist_ok=True)
    print("[OK] Created data/interim/images/{train,test}/")

    # Create processed directory structure
    processed_dir = DATA_DIR / "processed"
    for subdir in [
        "images/train",
        "images/val",
        "images/test",
        "labels/train",
        "labels/val",
        "labels/test",
    ]:
        (processed_dir / subdir).mkdir(parents=True, exist_ok=True)
    print("[OK] Created data/processed/{images,labels}/{train,val,test}/")

    print("\n[OK] Data reorganization complete!")
    print(f"  Raw data:      {raw_dir}")
    print(f"  Interim data:  {interim_dir}")
    print(f"  Processed data:{processed_dir}")


if __name__ == "__main__":
    organize()
