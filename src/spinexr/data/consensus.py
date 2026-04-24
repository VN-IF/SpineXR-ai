"""Normalize VinDr-SpineXR annotations into a per-image consensus.

Note on the dataset structure: the VinDr-SpineXR CSVs label each image
with exactly one radiologist (rad1/rad2/rad3 split the workload; they do
NOT cross-validate each other per image). Empirical check on the shipped
CSVs: 8389/8389 train images and 2077/2077 test images each have a
single rad_id. No image contains both "No finding" rows and lesion rows.

What this function does:
- Lesion bboxes: drop rad_id and deduplicate any identical bbox rows
  (defensive — zero in practice since one rad can't duplicate itself).
- "No finding": emit exactly one row per image that the rad marked as
  normal, with bbox fields set to None.

The name "consensus" is retained for backward compatibility with
downstream callers (prepare_labels.py, tests) but the operation is
normalization, not inter-rater reconciliation.
"""

import pandas as pd


def merge_annotations(df: pd.DataFrame) -> pd.DataFrame:
    """Normalize annotations into per-image rows (see module docstring).

    Args:
        df: Raw annotation DataFrame with columns:
            study_id, series_id, image_id, rad_id, lesion_type, xmin, ymin, xmax, ymax

    Returns:
        DataFrame with same columns minus rad_id; lesion rows are deduplicated
        and normal images appear as a single "No finding" row.
    """
    lesions = df[df["lesion_type"] != "No finding"]
    no_finding = df[df["lesion_type"] == "No finding"]

    lesion_consensus = (
        lesions.drop(columns=["rad_id"])
        .drop_duplicates(subset=["image_id", "lesion_type", "xmin", "ymin", "xmax", "ymax"])
        .reset_index(drop=True)
    )

    images_with_lesions = set(lesion_consensus["image_id"].unique())
    normal_image_ids = set(no_finding["image_id"].unique()) - images_with_lesions

    if normal_image_ids:
        normal_rows = (
            df[df["image_id"].isin(normal_image_ids)]
            .drop_duplicates(subset=["image_id"])[["study_id", "series_id", "image_id"]]
            .copy()
        )
        normal_rows["lesion_type"] = "No finding"
        normal_rows["xmin"] = None
        normal_rows["ymin"] = None
        normal_rows["xmax"] = None
        normal_rows["ymax"] = None
        no_finding_consensus = normal_rows
    else:
        no_finding_consensus = pd.DataFrame(
            columns=[
                "study_id",
                "series_id",
                "image_id",
                "lesion_type",
                "xmin",
                "ymin",
                "xmax",
                "ymax",
            ]
        )

    result = pd.concat([lesion_consensus, no_finding_consensus], ignore_index=True)
    result = result.sort_values(["study_id", "image_id", "lesion_type"]).reset_index(drop=True)

    n_images = result["image_id"].nunique()
    n_lesion_images = lesion_consensus["image_id"].nunique()
    n_normal_images = len(normal_image_ids)
    print(
        f"✓ Normalized: {n_images} images ({n_lesion_images} with lesions, {n_normal_images} normal)"
    )
    print(f"  Total bboxes: {len(lesion_consensus)}")

    return result
