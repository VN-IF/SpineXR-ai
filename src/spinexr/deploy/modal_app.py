"""Modal.com serverless GPU deployment for SpineXR.

Usage:
    modal deploy src/spinexr/deploy/modal_app.py
    modal serve src/spinexr/deploy/modal_app.py   # Dev mode with hot reload
"""

import modal

# ---------------------------------------------------------------------------
# Modal configuration
# ---------------------------------------------------------------------------
app = modal.App("spinexr")

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "ultralytics>=8.1.0",
        "fastapi>=0.104.0",
        "python-multipart>=0.0.6",
        "pydicom>=2.4.0",
        "opencv-python-headless>=4.8.0",
        "numpy>=1.24.0,<2.0",
        "Pillow>=10.0.0",
    )
)

# Persistent volume for model weights (avoids re-uploading every deploy)
weights_volume = modal.Volume.from_name("spinexr-weights", create_if_missing=True)
WEIGHTS_PATH = "/weights/best.pt"


# ---------------------------------------------------------------------------
# Model class (GPU-accelerated)
# ---------------------------------------------------------------------------
@app.cls(
    gpu="T4",
    image=image,
    volumes={"/weights": weights_volume},
    timeout=60,
    container_idle_timeout=300,
)
class SpineXRModel:
    """Serverless GPU inference for spine X-ray analysis."""

    @modal.enter()
    def load_model(self):
        """Load YOLO model once when container starts."""
        from ultralytics import YOLO

        self.model = YOLO(WEIGHTS_PATH)
        print(f"Model loaded from {WEIGHTS_PATH}")

    @modal.method()
    def predict(self, image_bytes: bytes) -> list[dict]:
        """Run inference on JPG/PNG image bytes."""
        import cv2
        import numpy as np

        nparr = np.frombuffer(image_bytes, np.uint8)
        image = cv2.imdecode(nparr, cv2.IMREAD_GRAYSCALE)

        results = self.model.predict(image, conf=0.25, iou=0.45, verbose=False)
        detections = []
        for result in results:
            for box in result.boxes:
                detections.append({
                    "class_id": int(box.cls[0]),
                    "class_name": self.model.names[int(box.cls[0])],
                    "confidence": float(box.conf[0]),
                    "bbox": box.xyxy[0].tolist(),
                })
        return detections

    @modal.method()
    def predict_dicom(self, dicom_bytes: bytes) -> list[dict]:
        """Run inference on DICOM file bytes (with full preprocessing)."""
        import io

        import cv2
        import numpy as np
        import pydicom
        from pydicom.pixel_data_handlers.util import apply_voi_lut

        ds = pydicom.dcmread(io.BytesIO(dicom_bytes))
        pixel_array = apply_voi_lut(ds.pixel_array, ds).astype(np.float64)

        if getattr(ds, "PhotometricInterpretation", "") == "MONOCHROME1":
            pixel_array = pixel_array.max() - pixel_array

        pmin, pmax = pixel_array.min(), pixel_array.max()
        if pmax > pmin:
            pixel_array = (pixel_array - pmin) / (pmax - pmin) * 255.0
        image = pixel_array.astype(np.uint8)

        # CLAHE
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        image = clahe.apply(image)

        # Resize
        h, w = image.shape[:2]
        if max(h, w) > 1024:
            if h >= w:
                new_h, new_w = 1024, int(w * 1024 / h)
            else:
                new_w, new_h = 1024, int(h * 1024 / w)
            image = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_AREA)

        return self.predict(cv2.imencode(".jpg", image)[1].tobytes())


# ---------------------------------------------------------------------------
# FastAPI web endpoint
# ---------------------------------------------------------------------------
@app.function(
    image=image,
    volumes={"/weights": weights_volume},
    secrets=[modal.Secret.from_name("spinexr-secrets")],
    timeout=60,
)
@modal.asgi_app()
def web_app():
    """Expose FastAPI endpoint on Modal."""
    import os
    import time

    from fastapi import FastAPI, File, Header, HTTPException, UploadFile
    from ultralytics import YOLO

    SERVICE_TOKEN = os.environ.get("BACKEND_SERVICE_TOKEN", "")

    api = FastAPI(title="SpineXR AI API")
    model = YOLO(WEIGHTS_PATH)

    def verify_token(authorization: str = Header(default="")):
        if SERVICE_TOKEN and authorization != f"Bearer {SERVICE_TOKEN}":
            raise HTTPException(status_code=401, detail="Unauthorized")

    @api.get("/health")
    async def health():
        return {"status": "ok", "model_loaded": True}

    @api.post("/predict")
    async def predict(file: UploadFile = File(...), authorization: str = Header(default="")):
        verify_token(authorization)
        import cv2
        import numpy as np

        content = await file.read()
        start = time.perf_counter()

        nparr = np.frombuffer(content, np.uint8)
        image = cv2.imdecode(nparr, cv2.IMREAD_GRAYSCALE)
        results = model.predict(image, conf=0.25, iou=0.45, verbose=False)

        detections = []
        for result in results:
            for box in result.boxes:
                detections.append({
                    "class_id": int(box.cls[0]),
                    "class_name": model.names[int(box.cls[0])],
                    "confidence": float(box.conf[0]),
                    "bbox": box.xyxy[0].tolist(),
                })

        elapsed_ms = (time.perf_counter() - start) * 1000
        return {
            "num_detections": len(detections),
            "detections": detections,
            "processing_time_ms": round(elapsed_ms, 2),
        }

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

    with modal.Volume.from_name("spinexr-weights") as vol:
        with open(local_path, "rb") as f:
            vol.write("best.pt", f.read())
    print(f"Uploaded {local_path} to Modal volume 'spinexr-weights'")
