"""Postprocessing for SpineXR Modal inference (AI-10).

Maps raw YOLO detections to the API contract returned to the backend:

    {
      "model_version": str,
      "inference_time_ms": float,
      "image_width": int,    # ORIGINAL image dimensions (pre-resize)
      "image_height": int,
      "detections": [
        {
          "label": str,        # English class name (e.g. "Osteophytes")
          "label_vn": str,     # Vietnamese class name (from classes.yaml)
          "label_fr": str,     # French class name (from classes.yaml)
          "confidence": float,
          "bbox": {"x1": ..., "y1": ..., "x2": ..., "y2": ...},   # ORIGINAL coords
          "vertebra": str | None,   # 4-region heuristic; null when ambiguous
        },
        ...
      ]
    }

The `bbox` is rescaled back to the user's original-upload pixel coordinates
so the backend can overlay detections on the source image directly (the
1024-side resize from preprocess_for_yolo is an internal model detail).
"""

import yaml

# Y-axis fractional boundaries between adjacent vertebra regions on a
# full-length AP spine X-ray. Values are upper bounds: a bbox center at
# y_norm < 0.20 is Cervical, < 0.60 is Thoracic, etc.
#
# These are a coarse anatomical approximation — see estimate_vertebra_region
# for the limitations a backend / radiologist should be aware of before
# trusting the field.
_REGION_BOUNDARIES: tuple[tuple[float, str], ...] = (
    (0.20, "Cervical"),
    (0.60, "Thoracic"),
    (0.90, "Lumbar"),
    (1.01, "Sacrum"),  # > 1.0 so y_norm == 1.0 still resolves to Sacrum
)


def load_class_names(
    classes_yaml_path: str,
) -> tuple[list[str], list[str], list[str]]:
    """Load (English, Vietnamese, French) class-name lists from configs/classes.yaml.

    The yaml schema expected:
        classes:
          - id: 0
            en: Osteophytes
            vn: Gai xương
            fr: Ostéophytes
          - id: 1
            ...

    Returns three parallel lists indexed by class id so caller can do
    `class_names_en[cls_id]`, `class_names_vn[cls_id]`, `class_names_fr[cls_id]`
    cheaply.
    """
    with open(classes_yaml_path) as f:
        cfg = yaml.safe_load(f) or {}
    entries = sorted(cfg.get("classes", []), key=lambda c: c["id"])
    return (
        [c["en"] for c in entries],
        [c["vn"] for c in entries],
        [c["fr"] for c in entries],
    )


def _region_for_y(y_norm: float) -> str:
    """Return the region name for a single normalized Y coordinate in [0, 1]."""
    for upper_bound, name in _REGION_BOUNDARIES:
        if y_norm < upper_bound:
            return name
    return "Sacrum"  # fallback for y_norm >= 1.0 (shouldn't hit due to 1.01 sentinel)


def estimate_vertebra_region(y_top_norm: float, y_bottom_norm: float) -> str | None:
    """Coarse 4-region heuristic — Cervical / Thoracic / Lumbar / Sacrum.

    Args:
        y_top_norm:    bbox top edge normalized to [0, 1] (0 = image top).
        y_bottom_norm: bbox bottom edge normalized to [0, 1].

    Returns:
        Region name if the bbox fits cleanly inside a single region; None when
        the bbox crosses a region boundary or its coordinates are outside [0, 1].

    Returning None at boundaries — rather than picking the larger overlap — is
    deliberate: a lesion straddling C7/T1 is ambiguous, and surfacing the
    ambiguity to the backend ("vertebra": null) is more honest than a fake
    label. Subdivision into specific vertebrae (C1-C7, T1-T12, L1-L5, S1) is
    intentionally NOT done: Y position alone can't reliably distinguish them
    on real X-rays.

    LIMITATIONS:
      * Assumes a full-spine AP view. Cropped views (e.g. lumbar-only scans,
        which are typical in VinDr-SpineXR) will mislabel everything — for
        a pure lumbar X-ray the "Cervical" region of the IMAGE actually
        contains lumbar vertebrae.
      * Ignores patient rotation, image padding, scoliosis.
      * Returns None for malformed bboxes (y_top > y_bottom).
    """
    if not (0.0 <= y_top_norm <= 1.0 and 0.0 <= y_bottom_norm <= 1.0):
        return None
    if y_top_norm > y_bottom_norm:
        return None

    top_region = _region_for_y(y_top_norm)
    bottom_region = _region_for_y(y_bottom_norm)
    if top_region != bottom_region:
        return None
    return top_region


def rescale_bbox(
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    *,
    resized_w: int,
    resized_h: int,
    original_w: int,
    original_h: int,
) -> dict[str, float]:
    """Scale a bbox from the resized image back to ORIGINAL pixel coordinates.

    YOLO sees the post-resize array (1024-max-side); the backend renders the
    original upload, so coords must be inverted. Uses independent x / y scale
    factors because the longest-side resize preserves aspect ratio: only one
    axis hits the target_size cap, the other shrinks proportionally — but
    integer rounding means sx and sy differ slightly, so apply them separately.
    """
    sx = original_w / resized_w
    sy = original_h / resized_h
    return {"x1": x1 * sx, "y1": y1 * sy, "x2": x2 * sx, "y2": y2 * sy}


def build_result_json(
    yolo_results,
    *,
    inference_time_ms: float,
    original_size: tuple[int, int],
    resized_size: tuple[int, int],
    model_version: str,
    class_names_en: list[str],
    class_names_vn: list[str],
    class_names_fr: list[str],
    conf_threshold: float = 0.25,
) -> dict:
    """Build the result_json payload POSTed to callback_url.

    Args:
        yolo_results:     The list returned by `ultralytics.YOLO.predict(...)`.
        inference_time_ms: Wall-clock time of the predict() call.
        original_size:    (height, width) of the raw user upload (pre-resize).
        resized_size:     (height, width) of the array fed into YOLO.
        model_version:    Free-form string; sourced from env MODEL_VERSION.
        class_names_en:   List indexed by class id (from classes.yaml).
        class_names_vn:   Same, Vietnamese names.
        class_names_fr:   Same, French names.
        conf_threshold:   Drop detections below this. Redundant with YOLO's
                          internal filter but cheap insurance against
                          someone lowering YOLO's threshold for debugging.
    """
    orig_h, orig_w = original_size
    rsz_h, rsz_w = resized_size

    detections = []
    for result in yolo_results:
        for box in result.boxes:
            conf = float(box.conf[0])
            if conf < conf_threshold:
                continue
            cls_id = int(box.cls[0])
            x1, y1, x2, y2 = box.xyxy[0].tolist()

            bbox = rescale_bbox(
                x1,
                y1,
                x2,
                y2,
                resized_w=rsz_w,
                resized_h=rsz_h,
                original_w=orig_w,
                original_h=orig_h,
            )
            vertebra = estimate_vertebra_region(
                y_top_norm=bbox["y1"] / orig_h,
                y_bottom_norm=bbox["y2"] / orig_h,
            )

            detections.append(
                {
                    "label": class_names_en[cls_id],
                    "label_vn": class_names_vn[cls_id],
                    "label_fr": class_names_fr[cls_id],
                    "confidence": conf,
                    "bbox": bbox,
                    "vertebra": vertebra,
                }
            )

    return {
        "model_version": model_version,
        "inference_time_ms": inference_time_ms,
        "image_width": orig_w,
        "image_height": orig_h,
        "detections": detections,
    }
