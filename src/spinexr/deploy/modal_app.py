"""Modal.com serverless GPU deployment for SpineXR.

API contract (see spec section 6):
    POST /predict
    Authorization: Bearer <AI_SERVICE_TOKEN>
    Body: {
        "run_id": "uuid",
        "s3_key": "cases/abc/uploads/xyz.png",
        "callback_url": "https://api.spinexr.app/v1/internal/runs/uuid/complete",
        "callback_error_url": "https://api.spinexr.app/v1/internal/runs/uuid/fail"
    }

Flow:
    1. Backend dispatches job (sync ack 202)
    2. AI downloads image from S3 using s3_key
    3. YOLO inference + embedding extraction
    4. Pinecone upsert for similar-case index
    5. POST result to callback_url (success) or callback_error_url (failure)

Usage:
    modal deploy src/spinexr/deploy/modal_app.py
    modal serve src/spinexr/deploy/modal_app.py   # Dev mode with hot reload
"""

import modal

# ---------------------------------------------------------------------------
# Modal configuration
# ---------------------------------------------------------------------------
app = modal.App("spinexr")

image = modal.Image.debian_slim(python_version="3.11").pip_install(
    "ultralytics>=8.1.0",
    "fastapi>=0.104.0",
    "pydantic>=2.0.0",
    "pydicom>=2.4.0",
    "opencv-python-headless>=4.8.0",
    "numpy>=1.24.0,<2.0",
    "Pillow>=10.0.0",
    "boto3>=1.34.0",
    "pinecone-client>=3.0.0",
    "httpx>=0.26.0",
)

# Persistent volume for model weights (avoids re-uploading every deploy)
weights_volume = modal.Volume.from_name("spinexr-weights", create_if_missing=True)
WEIGHTS_PATH = "/weights/best.pt"


# ---------------------------------------------------------------------------
# FastAPI web endpoint
# ---------------------------------------------------------------------------
@app.function(
    image=image,
    gpu="T4",
    volumes={"/weights": weights_volume},
    secrets=[modal.Secret.from_name("spinexr-secrets")],
    timeout=120,
    container_idle_timeout=300,
)
@modal.asgi_app()
def web_app():
    """Expose FastAPI endpoint on Modal — matches spec section 6."""
    import os
    import time

    import boto3
    import cv2
    import httpx
    import numpy as np
    from fastapi import BackgroundTasks, FastAPI, Header, HTTPException
    from pinecone import Pinecone, ServerlessSpec
    from pydantic import BaseModel
    from ultralytics import YOLO

    # ---- Config from environment ----
    AI_SERVICE_TOKEN = os.environ.get("AI_SERVICE_TOKEN", "")
    BACKEND_CALLBACK_TOKEN = os.environ.get("BACKEND_CALLBACK_TOKEN", "")
    AWS_REGION = os.environ.get("AWS_REGION", "us-east-1")
    S3_BUCKET = os.environ.get("S3_BUCKET_NAME", "")
    PINECONE_API_KEY = os.environ.get("PINECONE_API_KEY", "")
    PINECONE_INDEX_NAME = os.environ.get("PINECONE_INDEX_NAME", "spinexr-cases-dev")

    # ---- Clients (init once per container) ----
    api = FastAPI(title="SpineXR AI API", version="1.0")
    model = YOLO(WEIGHTS_PATH)
    s3 = boto3.client("s3", region_name=AWS_REGION)

    # Initialize Pinecone index lazily
    pinecone_index = None
    if PINECONE_API_KEY:
        pc = Pinecone(api_key=PINECONE_API_KEY)
        if PINECONE_INDEX_NAME not in pc.list_indexes().names():
            pc.create_index(
                name=PINECONE_INDEX_NAME,
                dimension=14,  # NUM_CLASSES * 2 (class hist + conf hist)
                metric="cosine",
                spec=ServerlessSpec(cloud="aws", region="us-east-1"),
            )
        pinecone_index = pc.Index(PINECONE_INDEX_NAME)

    # ---- Auth ----
    def verify_token(authorization: str):
        if AI_SERVICE_TOKEN and authorization != f"Bearer {AI_SERVICE_TOKEN}":
            raise HTTPException(status_code=401, detail="Unauthorized")

    # ---- Request schema ----
    class PredictRequest(BaseModel):
        run_id: str
        s3_key: str
        callback_url: str
        callback_error_url: str

    # ---- Routes ----
    @api.get("/health")
    async def health():
        return {
            "status": "ok",
            "model_loaded": True,
            "pinecone_enabled": pinecone_index is not None,
        }

    @api.post("/predict", status_code=202)
    async def predict(
        req: PredictRequest,
        background_tasks: BackgroundTasks,
        authorization: str = Header(default=""),
    ):
        """Dispatch inference job — returns 202 immediately, posts result to callback."""
        verify_token(authorization)
        background_tasks.add_task(_run_inference, req)
        return {"status": "accepted", "run_id": req.run_id}

    # ---- Background worker ----
    def _run_inference(req: PredictRequest):
        start = time.perf_counter()
        try:
            # 1. Download image from S3
            obj = s3.get_object(Bucket=S3_BUCKET, Key=req.s3_key)
            image_bytes = obj["Body"].read()

            nparr = np.frombuffer(image_bytes, np.uint8)
            image = cv2.imdecode(nparr, cv2.IMREAD_GRAYSCALE)
            if image is None:
                raise ValueError(f"Failed to decode image from s3://{S3_BUCKET}/{req.s3_key}")

            h, w = image.shape[:2]

            # 2. YOLO inference
            results = model.predict(image, conf=0.25, iou=0.45, verbose=False)
            detections = []
            class_hist = np.zeros(7)
            conf_hist = np.zeros(7)
            for result in results:
                for box in result.boxes:
                    cls_id = int(box.cls[0])
                    conf = float(box.conf[0])
                    x1, y1, x2, y2 = box.xyxy[0].tolist()
                    detections.append(
                        {
                            "label": model.names[cls_id],
                            "confidence": conf,
                            "bbox": {"x1": x1, "y1": y1, "x2": x2, "y2": y2},
                        }
                    )
                    class_hist[cls_id] += 1
                    conf_hist[cls_id] = max(conf_hist[cls_id], conf)

            elapsed_ms = round((time.perf_counter() - start) * 1000, 2)

            result_json = {
                "model_version": "yolov8m-spinexr-v0.1",
                "inference_time_ms": elapsed_ms,
                "image_width": w,
                "image_height": h,
                "detections": detections,
            }

            # 3. Upsert embedding to Pinecone (best-effort, doesn't block callback)
            if pinecone_index is not None:
                try:
                    embedding = np.concatenate([class_hist, conf_hist]).tolist()
                    pinecone_index.upsert(
                        vectors=[
                            {
                                "id": req.run_id,
                                "values": embedding,
                                "metadata": {
                                    "s3_key": req.s3_key,
                                    "num_detections": len(detections),
                                },
                            }
                        ]
                    )
                except Exception as e:
                    print(f"[pinecone] upsert failed: {e}")

            # 4. POST success callback
            _post_callback(req.callback_url, result_json)

        except Exception as e:
            print(f"[inference] failed for run {req.run_id}: {e}")
            _post_callback(req.callback_error_url, {"error": str(e)})

    def _post_callback(url: str, payload: dict):
        headers = {}
        if BACKEND_CALLBACK_TOKEN:
            headers["Authorization"] = f"Bearer {BACKEND_CALLBACK_TOKEN}"
        try:
            with httpx.Client(timeout=10.0) as client:
                client.post(url, json=payload, headers=headers)
        except Exception as e:
            print(f"[callback] failed to POST {url}: {e}")

    return api


# ---------------------------------------------------------------------------
# Helper: Upload weights to Modal volume
# ---------------------------------------------------------------------------
@app.local_entrypoint()
def upload_weights(local_path: str = "runs/spinexr/weights/best.pt"):
    """Upload model weights to Modal volume.

    Usage: modal run src/spinexr/deploy/modal_app.py --local-path path/to/best.pt
    """
    import os

    if not os.path.exists(local_path):
        print(f"File not found: {local_path}")
        return

    with modal.Volume.from_name("spinexr-weights") as vol, open(local_path, "rb") as f:
        vol.write("best.pt", f.read())
    print(f"Uploaded {local_path} to Modal volume 'spinexr-weights'")
