"""Merge multi-radiologist annotations into a single consensus.

The VinDr-SpineXR dataset has 3 radiologists (rad1, rad2, rad3) annotating each image.
Strategy:
- Lesion bboxes: UNION of all radiologist bboxes (maximizes recall for screening).
- "No finding": majority vote (2+ radiologists must agree).
"""

import pandas as pd


def merge_annotations(df: pd.DataFrame) -> pd.DataFrame:
    """Merge multi-radiologist annotations into consensus annotations.

    Args:
        df: Raw annotation DataFrame with columns:
            study_id, series_id, image_id, rad_id, lesion_type, xmin, ymin, xmax, ymax

    Returns:
        Consensus DataFrame with same columns (minus rad_id), deduplicated.
    """
    # Separate "No finding" from actual lesions
    no_finding = df[df["lesion_type"] == "No finding"]
    lesions = df[df["lesion_type"] != "No finding"]

    # --- Lesion consensus: keep all bboxes (union strategy) ---
    # Drop rad_id and deduplicate identical bboxes from different rads
    lesion_consensus = (
        lesions.drop(columns=["rad_id"])
        .drop_duplicates(subset=["image_id", "lesion_type", "xmin", "ymin", "xmax", "ymax"])
        .reset_index(drop=True)
    )

    # --- No finding consensus: majority vote ---
    # Count how many rads labeled each image as "No finding"
    no_finding_counts = no_finding.groupby("image_id")["rad_id"].nunique().reset_index()
    no_finding_counts.columns = ["image_id", "n_rads_no_finding"]

    # Total rads per image
    total_rads = df.groupby("image_id")["rad_id"].nunique().reset_index()
    total_rads.columns = ["image_id", "n_rads_total"]

    votes = no_finding_counts.merge(total_rads, on="image_id")
    # Majority: more than half of rads say "No finding"
    majority_no_finding = votes[votes["n_rads_no_finding"] > votes["n_rads_total"] / 2]

    # Only keep "No finding" for images that have NO lesion annotations at all
    images_with_lesions = set(lesion_consensus["image_id"].unique())
    pure_no_finding_images = set(majority_no_finding["image_id"]) - images_with_lesions

    # Build "No finding" rows (no bboxes)
    if pure_no_finding_images:
        # Get study_id and series_id from original data
        id_mapping = (
            df[df["image_id"].isin(pure_no_finding_images)]
            .drop_duplicates(subset=["image_id"])[["study_id", "series_id", "image_id"]]
        )
        id_mapping["lesion_type"] = "No finding"
        id_mapping["xmin"] = None
        id_mapping["ymin"] = None
        id_mapping["xmax"] = None
        id_mapping["ymax"] = None
        no_finding_consensus = id_mapping
    else:
        no_finding_consensus = pd.DataFrame(
            columns=["study_id", "series_id", "image_id", "lesion_type", "xmin", "ymin", "xmax", "ymax"]
        )

    # Combine
    result = pd.concat([lesion_consensus, no_finding_consensus], ignore_index=True)
    result = result.sort_values(["study_id", "image_id", "lesion_type"]).reset_index(drop=True)

    n_images = result["image_id"].nunique()
    n_lesion_images = lesion_consensus["image_id"].nunique()
    n_normal_images = len(pure_no_finding_images)
    print(f"✓ Consensus: {n_images} images ({n_lesion_images} with lesions, {n_normal_images} normal)")
    print(f"  Total bboxes: {len(lesion_consensus)}")

    return result
