"""Modal serverless GPU inference endpoint for SpineXR (AI-09 / AI-10 / AI-11).

Flow:
    Backend POSTs {run_id, s3_key, callback_url, callback_error_url, ...}
    with Authorization: Bearer <BACKEND_SERVICE_TOKEN>. This function:
      1. Downloads the image from S3.
      2. Converts DICOM -> PNG if needed (AI-03 windowing).
      3. Runs YOLO inference once, capturing both detections AND a backbone
         embedding via forward hook (AI-11).
      4. Posts the result to callback_url (or callback_error_url on failure).
      5. Best-effort upserts the embedding into Pinecone after the callback.
         Pinecone failures log a warning and are otherwise ignored.

Deploy:
    modal deploy src/modal_app/app.py
    modal serve  src/modal_app/app.py   # dev mode with hot reload
"""

# PEP 563 — annotations stay as strings so that `Request` in the predict
# signature isn't evaluated locally. `Request` is only importable inside
# the Modal container (see `inference_image.imports()` below).
from __future__ import annotations

import os

import modal
from pydantic import BaseModel

from modal_app.embedding import predict_with_embedding, probe_embedding_dim
from modal_app.pinecone_client import get_or_create_index, upsert_embedding
from modal_app.postprocess import build_result_json, load_class_names
from modal_app.preprocessing import preprocess_for_yolo

# Staging vs production isolation (AI-13). Set MODAL_ENV=prod at deploy time;
# default "staging" keeps developers safe — an unsuffixed deploy command
# always lands in the staging Modal app, never accidentally touches prod.
# The same suffix is appended to every secret name so a staging deploy
# physically cannot read prod credentials.
MODAL_ENV = os.environ.get("MODAL_ENV", "staging")

# ---------------------------------------------------------------------------
# Modal app + image
# ---------------------------------------------------------------------------
# Pinned Python 3.11 to match training env (see pyproject.toml requires-python).
# opencv-python-headless is included on top of the ticket's dep list because
# AI-03 preprocessing (CLAHE + resize) uses cv2 and the inference image must
# match training preprocessing or accuracy degrades.
inference_image = (
    modal.Image.debian_slim(python_version="3.11")
    # libgl1 + libglib2.0-0: ultralytics pulls opencv-python (non-headless) as
    # a transitive dep, which needs libGL.so.1 at import time. Without these,
    # `import cv2` crashes the container before @modal.enter even runs.
    .apt_install("libgl1", "libglib2.0-0")
    .pip_install(
        "ultralytics>=8.1.0,<9.0",
        "boto3>=1.34.0",
        "httpx>=0.26.0",
        "Pillow>=10.0.0",
        "pydicom>=3.0.0",
        "opencv-python-headless>=4.8.0",
        "numpy>=1.24.0,<2.0",
        "fastapi>=0.104.0",
        "pyyaml>=6.0",
        "pinecone>=3.0.0",
    )
    # Ship the whole modal_app package so the container can import sibling
    # `preprocessing.py` / `postprocess.py` from app.py — these helpers live
    # in separate modules so they're unit-testable without depending on `modal`.
    .add_local_python_source("modal_app")
    # Mount the canonical class-name mapping into the container. Single source
    # of truth lives in configs/classes.yaml; postprocess loads it at @modal.enter
    # to resolve label_vn for each detection.
    .add_local_file("configs/classes.yaml", remote_path="/configs/classes.yaml")
)

CLASSES_YAML_PATH = "/configs/classes.yaml"

# Persistent volume holding the trained YOLO weights. Uploaded once via
# `modal run src/modal_app/app.py::upload_weights --local-path ...`;
# survives across deploys so we don't re-ship a 200 MB .pt file with every
# code change.
weights_volume = modal.Volume.from_name("spinexr-weights", create_if_missing=True)
WEIGHTS_MOUNT = "/weights"
WEIGHTS_PATH = f"{WEIGHTS_MOUNT}/best.pt"

app = modal.App(f"spinexr-inference-{MODAL_ENV}")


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
    # Optional IDs the backend uses to group inferences. Forwarded into the
    # Pinecone vector metadata for similar-case retrieval. Default "" so an
    # older backend that doesn't yet send them still gets a valid request.
    upload_id: str = ""
    case_id: str = ""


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
        # Per-env secret naming (AI-13). Each secret is suffixed with MODAL_ENV
        # so the staging app physically cannot read prod credentials.
        # spinexr-aws-{env}:      AWS_ACCESS_KEY_ID, AWS_SECRET_ACCESS_KEY, AWS_REGION, S3_BUCKET_NAME
        # spinexr-auth-{env}:     BACKEND_SERVICE_TOKEN, BACKEND_CALLBACK_TOKEN, MODEL_VERSION
        # spinexr-pinecone-{env}: PINECONE_API_KEY, PINECONE_INDEX_NAME
        modal.Secret.from_name(f"spinexr-aws-{MODAL_ENV}"),
        modal.Secret.from_name(f"spinexr-auth-{MODAL_ENV}"),
        modal.Secret.from_name(f"spinexr-pinecone-{MODAL_ENV}"),
    ],
    min_containers=0,
    scaledown_window=300,
)
class SpineXRInference:
    @modal.enter()
    def load_model(self):
        """Run once per container — load YOLO weights, class names, and clients."""
        import os

        import boto3
        from ultralytics import YOLO

        self.model = YOLO(WEIGHTS_PATH)

        # Class-name mapping (English + Vietnamese + French) for postprocess
        # label_vn / label_fr fields.
        (
            self.class_names_en,
            self.class_names_vn,
            self.class_names_fr,
        ) = load_class_names(CLASSES_YAML_PATH)

        # Free-form version string for traceability in the result payload.
        # Set MODEL_VERSION when uploading new weights (e.g. "yolo11s-2025-05-17");
        # falls back to "unknown" so deploys don't fail when the env is unset.
        self.model_version = os.environ.get("MODEL_VERSION", "unknown")

        self.backend_service_token = os.environ.get("BACKEND_SERVICE_TOKEN", "")
        self.backend_callback_token = os.environ.get("BACKEND_CALLBACK_TOKEN", "")
        self.s3_bucket = os.environ["S3_BUCKET_NAME"]
        self.s3 = boto3.client("s3", region_name=os.environ.get("AWS_REGION", "us-east-1"))

        # Pinecone for similar-case retrieval (AI-11). The embedding dimension
        # depends on the model architecture, so we probe it once with a dummy
        # forward pass instead of hardcoding it. If PINECONE_API_KEY is unset
        # we leave self.pinecone_index = None and the upsert step becomes a
        # no-op — useful for dev/CI without a real Pinecone account.
        try:
            self.embedding_dim = probe_embedding_dim(self.model)
        except Exception as e:
            print(f"[enter] embedding probe failed: {e} — Pinecone upsert disabled")
            self.embedding_dim = 0
            self.pinecone_index = None
        else:
            try:
                self.pinecone_index = get_or_create_index(
                    api_key=os.environ.get("PINECONE_API_KEY", ""),
                    name=os.environ.get("PINECONE_INDEX_NAME", "spinexr-cases-dev"),
                    dimension=self.embedding_dim,
                )
            except Exception as e:
                print(f"[enter] Pinecone init failed: {e} — upsert disabled")
                self.pinecone_index = None

        print(
            f"[enter] model={WEIGHTS_PATH} version={self.model_version} "
            f"bucket={self.s3_bucket} classes={len(self.class_names_en)} "
            f"embedding_dim={self.embedding_dim} "
            f"pinecone={'on' if self.pinecone_index is not None else 'off'}"
        )

    def _download_s3(self, s3_key: str) -> bytes:
        """Fetch the raw image bytes for `s3_key` from the configured bucket.

        Lets the underlying botocore ClientError propagate so the caller can
        map it to the failure callback — the bucket/key + run_id context
        belongs in that error path, not buried in a wrapper here.
        """
        obj = self.s3.get_object(Bucket=self.s3_bucket, Key=s3_key)
        return obj["Body"].read()

    def _run_inference(self, image_array, *, original_size: tuple[int, int]):
        """Forward-pass YOLO + assemble result_json + capture backbone embedding.

        Returns:
            (result_json, embedding) — the dict POSTed to the callback and a
            1-D numpy vector for Pinecone. The forward hook in
            `predict_with_embedding` captures both in a single GPU pass.
        """
        import time

        rsz_h, rsz_w = image_array.shape[:2]
        start = time.perf_counter()
        results, embedding = predict_with_embedding(
            self.model,
            image_array,
            conf=CONF_THRESHOLD,
            iou=IOU_THRESHOLD,
            verbose=False,
        )
        elapsed_ms = round((time.perf_counter() - start) * 1000, 2)

        result_json = build_result_json(
            results,
            inference_time_ms=elapsed_ms,
            original_size=original_size,
            resized_size=(rsz_h, rsz_w),
            model_version=self.model_version,
            class_names_en=self.class_names_en,
            class_names_vn=self.class_names_vn,
            class_names_fr=self.class_names_fr,
            conf_threshold=CONF_THRESHOLD,
        )
        return result_json, embedding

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
            image_array, orig_h, orig_w = preprocess_for_yolo(
                image_bytes, is_dicom=is_dicom
            )
            result, embedding = self._run_inference(
                image_array, original_size=(orig_h, orig_w)
            )

            print(
                f"[infer] run_id={req.run_id} "
                f"s3_key={req.s3_key} "
                f"is_dicom={is_dicom} "
                f"inference_ms={result['inference_time_ms']} "
                f"detections={len(result['detections'])}"
            )
            # Callback first — backend gets results without waiting for the
            # Pinecone round-trip. Then upsert best-effort: a failure here is
            # logged and swallowed inside `upsert_embedding` so the response
            # stays "ok" (similar-case retrieval is non-critical).
            self._post_callback(req.callback_url, result)
            upsert_embedding(
                self.pinecone_index,
                vector=embedding,
                run_id=req.run_id,
                s3_key=req.s3_key,
                upload_id=req.upload_id,
                case_id=req.case_id,
                labels=[d["label"] for d in result["detections"]],
            )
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
#     modal run src/modal_app/app.py::upload_weights \
#       --local-path experiments/runs/<run_id>/weights/best.pt
#
# No default: the old one pointed at a fixed runs/spinexr/ path, and run
# directories are now timestamped and unique. A stale default would silently
# upload whatever happened to sit at that path, or nothing at all.
@app.local_entrypoint()
def upload_weights(local_path: str) -> None:
    import os

    if not os.path.exists(local_path):
        print(f"File not found: {local_path}")
        return

    with weights_volume.batch_upload(force=True) as batch:
        batch.put_file(local_path, "/best.pt")
    print(f"Uploaded {local_path} to Modal volume 'spinexr-weights' as /best.pt")
