"""Modal serverless GPU inference endpoint for SpineXR (AI-09).

Flow:
    Backend POSTs {run_id, s3_key, callback_url, callback_error_url} with
    Authorization: Bearer <BACKEND_SERVICE_TOKEN>. This function downloads
    the image from S3, converts DICOM -> PNG if needed (same windowing as
    AI-03), runs YOLO inference, then POSTs the result back to callback_url
    (or callback_error_url on failure).

Deploy:
    modal deploy src/modal_app/app.py
    modal serve  src/modal_app/app.py   # dev mode with hot reload
"""

# PEP 563 — annotations stay as strings so that `Request` in the predict
# signature isn't evaluated locally. `Request` is only importable inside
# the Modal container (see `inference_image.imports()` below).
from __future__ import annotations

import modal
from pydantic import BaseModel

from modal_app.preprocessing import preprocess_for_yolo

# ---------------------------------------------------------------------------
# Modal app + image
# ---------------------------------------------------------------------------
# Pinned Python 3.11 to match training env (see pyproject.toml requires-python).
# opencv-python-headless is included on top of the ticket's dep list because
# AI-03 preprocessing (CLAHE + resize) uses cv2 and the inference image must
# match training preprocessing or accuracy degrades.
inference_image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "ultralytics>=8.1.0,<9.0",
        "boto3>=1.34.0",
        "httpx>=0.26.0",
        "Pillow>=10.0.0",
        "pydicom>=3.0.0",
        "opencv-python-headless>=4.8.0",
        "numpy>=1.24.0,<2.0",
        "fastapi>=0.104.0",
    )
    # Ship the whole modal_app package so the container can import sibling
    # `preprocessing.py` from app.py (the preprocessing helpers live there
    # so they're unit-testable without depending on `modal`).
    .add_local_python_source("modal_app")
)

# Persistent volume holding the trained YOLO weights. Uploaded once via
# `scripts/deploy.py --upload-weights`; survives across deploys so we don't
# re-ship a 200 MB .pt file with every code change.
weights_volume = modal.Volume.from_name("spinexr-weights", create_if_missing=True)
WEIGHTS_MOUNT = "/weights"
WEIGHTS_PATH = f"{WEIGHTS_MOUNT}/best.pt"

app = modal.App("spinexr-inference")


# ---------------------------------------------------------------------------
# Container-only imports
# ---------------------------------------------------------------------------
# fastapi isn't a local dependency of this project; `image.imports()` makes
# the imports succeed in the Modal container while being a no-op locally.
# Combined with PEP 563 annotations, the `Request` type referenced in the
# endpoint signature stays a string locally and is resolved by FastAPI in
# the container.
with inference_image.imports():
    from fastapi import HTTPException, Request


# Request schema for POST /predict. Defined at module level (not inside the
# imports() block) because pydantic ships transitively with the modal SDK,
# so BaseModel is always importable, even locally.
class PredictRequest(BaseModel):
    run_id: str
    s3_key: str
    callback_url: str
    callback_error_url: str


# YOLO inference thresholds — match ultralytics defaults. CONF is the minimum
# box-confidence we surface to the backend; IOU is for non-max suppression.
CONF_THRESHOLD = 0.25
IOU_THRESHOLD = 0.45


# ---------------------------------------------------------------------------
# Inference class (cold-start optimized via @modal.enter)
# ---------------------------------------------------------------------------
# A Modal `cls` shares one container across requests. Anything done in
# @modal.enter runs once at container start; subsequent requests reuse the
# loaded model. YOLO weight load is the slowest piece (~3-5 s on T4), so
# keeping it out of the request path is the whole point of this pattern.
@app.cls(
    image=inference_image,
    gpu="T4",
    timeout=60,
    volumes={WEIGHTS_MOUNT: weights_volume},
    secrets=[
        # spinexr-aws:  AWS_ACCESS_KEY_ID, AWS_SECRET_ACCESS_KEY, AWS_REGION, S3_BUCKET_NAME
        # spinexr-auth: BACKEND_SERVICE_TOKEN, BACKEND_CALLBACK_TOKEN
        modal.Secret.from_name("spinexr-aws"),
        modal.Secret.from_name("spinexr-auth"),
    ],
    min_containers=0,
    scaledown_window=300,
)
class SpineXRInference:
    @modal.enter()
    def load_model(self):
        """Run once per container — load YOLO weights and init the S3 client."""
        import os

        import boto3
        from ultralytics import YOLO

        self.model = YOLO(WEIGHTS_PATH)

        self.backend_service_token = os.environ.get("BACKEND_SERVICE_TOKEN", "")
        self.backend_callback_token = os.environ.get("BACKEND_CALLBACK_TOKEN", "")
        self.s3_bucket = os.environ["S3_BUCKET_NAME"]
        self.s3 = boto3.client("s3", region_name=os.environ.get("AWS_REGION", "us-east-1"))

        print(f"[enter] model loaded from {WEIGHTS_PATH}, bucket={self.s3_bucket}")

    def _download_s3(self, s3_key: str) -> bytes:
        """Fetch the raw image bytes for `s3_key` from the configured bucket.

        Lets the underlying botocore ClientError propagate so the caller can
        map it to the failure callback — the bucket/key + run_id context
        belongs in that error path, not buried in a wrapper here.
        """
        obj = self.s3.get_object(Bucket=self.s3_bucket, Key=s3_key)
        return obj["Body"].read()

    def _run_inference(self, image_array) -> dict:
        """Forward-pass YOLO on a preprocessed array and shape the result JSON.

        Returns the body that will be POSTed to `callback_url`. The model is
        already loaded on `self.model` (@modal.enter), so this is just the
        forward pass plus detection unpacking.
        """
        import time

        h, w = image_array.shape[:2]
        start = time.perf_counter()
        results = self.model.predict(
            image_array,
            conf=CONF_THRESHOLD,
            iou=IOU_THRESHOLD,
            verbose=False,
        )
        elapsed_ms = round((time.perf_counter() - start) * 1000, 2)

        detections = []
        for result in results:
            for box in result.boxes:
                cls_id = int(box.cls[0])
                x1, y1, x2, y2 = box.xyxy[0].tolist()
                detections.append(
                    {
                        "label": self.model.names[cls_id],
                        "confidence": float(box.conf[0]),
                        "bbox": {"x1": x1, "y1": y1, "x2": x2, "y2": y2},
                    }
                )

        return {
            "inference_time_ms": elapsed_ms,
            "image_width": w,
            "image_height": h,
            "num_detections": len(detections),
            "detections": detections,
        }

    def _post_callback(self, url: str, payload: dict) -> None:
        """POST `payload` to a backend callback URL (success or error).

        We don't raise on callback failure — by the time we're calling back,
        inference has already run; bubbling the error would just trigger the
        error callback to the same broken endpoint. Log and move on; backend
        owns its own retry/replay if it cares.
        """
        import httpx

        headers = {}
        if self.backend_callback_token:
            headers["Authorization"] = f"Bearer {self.backend_callback_token}"
        try:
            with httpx.Client(timeout=10.0) as client:
                resp = client.post(url, json=payload, headers=headers)
                if resp.status_code >= 400:
                    print(f"[callback] {url} -> HTTP {resp.status_code}: {resp.text[:200]}")
        except httpx.RequestError as e:
            print(f"[callback] failed to POST {url}: {e}")

    @modal.fastapi_endpoint(method="POST")
    def predict(self, req: PredictRequest, request: Request):
        """Inference endpoint orchestrating the full pipeline.

        Contract (AI-09):
            Auth      Authorization: Bearer <BACKEND_SERVICE_TOKEN>
            Body      {run_id, s3_key, callback_url, callback_error_url}
            On 2xx    Result POSTed to callback_url (fire-and-log).
            On fail   {"error_message": ...} POSTed to callback_error_url.

        Auth failure returns 401 to the caller — it must NOT trigger the
        error callback, because a forged caller wouldn't legitimately own
        either callback URL.
        """
        auth = request.headers.get("authorization", "")
        if not self.backend_service_token or auth != f"Bearer {self.backend_service_token}":
            raise HTTPException(status_code=401, detail="Unauthorized")

        try:
            image_bytes = self._download_s3(req.s3_key)
            is_dicom = req.s3_key.lower().endswith(".dcm")
            image_array = preprocess_for_yolo(image_bytes, is_dicom=is_dicom)
            result = self._run_inference(image_array)

            print(
                f"[infer] run_id={req.run_id} "
                f"s3_key={req.s3_key} "
                f"is_dicom={is_dicom} "
                f"inference_ms={result['inference_time_ms']} "
                f"detections={result['num_detections']}"
            )
            self._post_callback(req.callback_url, result)
            return {"status": "ok", "run_id": req.run_id}

        except Exception as e:
            # Catching broad Exception is intentional: ANY failure after auth
            # — S3 NoSuchKey, malformed DICOM, OOM during inference — must
            # surface to the backend via the error callback. Letting it
            # bubble would 500 to the caller and the run would silently
            # stall.
            print(f"[infer] run_id={req.run_id} FAILED: {type(e).__name__}: {e}")
            self._post_callback(req.callback_error_url, {"error_message": str(e)})
            return {"status": "error", "run_id": req.run_id}


# ---------------------------------------------------------------------------
# Local entrypoint — upload trained weights into the persistent Volume
# ---------------------------------------------------------------------------
# Runs on the local machine (not in Modal); used once after training:
#     modal run src/modal_app/app.py --local-path runs/spinexr/weights/best.pt
@app.local_entrypoint()
def upload_weights(local_path: str = "runs/spinexr/weights/best.pt") -> None:
    import os

    if not os.path.exists(local_path):
        print(f"File not found: {local_path}")
        return

    with weights_volume.batch_upload(force=True) as batch:
        batch.put_file(local_path, "/best.pt")
    print(f"Uploaded {local_path} to Modal volume 'spinexr-weights' as /best.pt")
