# `/predict` output contract (locked — AI-P1-01)

This is the **single source of truth** for the JSON the AI service produces.
The backend (`SpineXR-backend`) and agent (`SpineXR-agent`) depend on it
directly, so it is locked by an executable test:
[tests/test_modal_contract.py](../tests/test_modal_contract.py). Producer of
the shape: [`build_result_json`](../src/modal_app/postprocess.py).

Any change here requires a coordinated change in backend
`app/schemas/inference.py` (`InferenceCompleteRequest` / `Detection`) and a
heads-up to the agent team — never change one side alone.

## Delivery (Phase 1)

`/predict` runs inference **synchronously inside the request**, but delivers the
result **asynchronously via callback**, not in the HTTP response body:

```
Backend → POST /predict { run_id, s3_key, callback_url, callback_error_url, upload_id?, case_id? }
          Authorization: Bearer <BACKEND_SERVICE_TOKEN>
AI      → on success: POST <callback_url>       with the payload below
          on failure: POST <callback_error_url> { "error_message": "..." }
          Authorization: Bearer <BACKEND_CALLBACK_TOKEN>
AI      → returns { "status": "ok"|"error", "run_id": "..." } to the caller
```

The Phase-1 trial flow (`POST /v1/trial/infer` on the backend) keeps this
callback pattern: the backend correlates the callback by `run_id` and returns
the result synchronously to the frontend. The AI service is **stateless** — the
image is processed in memory and discarded; nothing is persisted (spec-phase-1
§4, §6.1).

## Success payload

Fields are **top-level** (NOT wrapped in a `result_json` object):

```json
{
  "model_version": "yolo11s-p2-2026-05-18",
  "inference_time_ms": 340.12,
  "image_width": 1024,
  "image_height": 2048,
  "detections": [
    {
      "label": "Disc space narrowing",
      "label_vn": "Hẹp khoang đĩa đệm",
      "label_fr": "Pincement discal",
      "confidence": 0.87,
      "bbox": { "x1": 412.0, "y1": 800.0, "x2": 612.0, "y2": 870.0 },
      "vertebra": "Lumbar"
    }
  ]
}
```

### Top-level fields

| Field | Type | Notes |
|---|---|---|
| `model_version` | string | From Modal secret `MODEL_VERSION`. Current: `yolo11s-p2-2026-05-18`. Free-form traceability string. |
| `inference_time_ms` | float | Wall-clock of the `predict()` call. |
| `image_width` | int | **Original upload** width (pre-resize). Dimension only — needed for bbox overlay, NOT identifying. |
| `image_height` | int | **Original upload** height (pre-resize). |
| `detections` | array | May be empty. |

### Detection fields

| Field | Type | Notes |
|---|---|---|
| `label` | string | Canonical **English title-case** name, one of the 7 VinDr-SpineXR classes (`configs/classes.yaml` `en`). |
| `label_vn` | string | Vietnamese name (`classes.yaml` `vn`). |
| `label_fr` | string | French name (`classes.yaml` `fr`). |
| `confidence` | float | `0.0–1.0`. Detections below the confidence threshold are dropped. |
| `bbox` | object | `{ x1, y1, x2, y2 }`, floats, in **original-upload pixel coordinates** (rescaled from the model's internal resize). **Object, not array.** |
| `vertebra` | string \| null | Coarse 4-region heuristic: `"Cervical"` / `"Thoracic"` / `"Lumbar"` / `"Sacrum"`, or `null` when the box straddles a region boundary / is out of range. **Does NOT promise specific levels** (e.g. `L4-L5`): Y-position alone can't reliably distinguish them, especially on lumbar-only VinDr scans. Consumers MUST handle `null`. |

The 7 classes (English canonical): Osteophytes · Disc space narrowing ·
Foraminal stenosis · Other lesions · Spondylolysthesis · Surgical implant ·
Vertebral collapse. See [classes.md](classes.md).

## Privacy guarantees (Phase 1, spec-phase-1 §4)

- The payload contains **no patient-identifying metadata**: no EXIF, no patient
  name/ID, no S3 key / filename / path, no study/series/accession. Only
  detections + image dimensions. Enforced by `test_modal_contract.py`
  (`FORBIDDEN_KEY_SUBSTRINGS`).
- Stateless: image is in-memory only; no S3/DB persistence on the AI side.

## Known spec-doc drift (illustrative examples only)

The integrated **code** above is authoritative. Some sibling-repo spec
*examples* are stale and should be updated to match (cross-repo, not changed
from this repo):

- `SpineXR-agent/spec-phase-1.md` §6.4 shows `bbox` as an array `[x1,y1,x2,y2]`
  and `label` as snake_case (`disc_space_narrowing`) → should be an object and
  English title-case.
- `SpineXR-frontend/spec.md` §4.2 / §12 use illustrative `model_version` values
  and an older MVP label list that predates the VinDr 7-class mapping.
