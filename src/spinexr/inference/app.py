"""FastAPI application for SpineXR inference API."""

import time
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile

from spinexr.inference.predictor import SpineXRPredictor
from spinexr.inference.schemas import (
    Detection,
    HealthResponse,
    PredictionResponse,
)

_predictor: SpineXRPredictor | None = None


def create_app(
    weights_path: str | Path = "runs/spinexr/weights/best.pt",
    conf: float = 0.25,
    iou: float = 0.45,
    device: str = "cpu",
) -> FastAPI:
    """Create and configure the FastAPI application."""
    app = FastAPI(
        title="SpineXR AI API",
        description="AI-powered spinal X-ray abnormality detection",
        version="0.1.0",
    )

    @app.on_event("startup")
    async def load_model():
        global _predictor
        _predictor = SpineXRPredictor(
            weights_path=weights_path,
            conf=conf,
            iou=iou,
            device=device,
        )

    @app.get("/health", response_model=HealthResponse)
    async def health():
        return HealthResponse(
            status="ok",
            model_loaded=_predictor is not None,
            version="0.1.0",
        )

    @app.post("/predict", response_model=PredictionResponse)
    async def predict(file: UploadFile = File(...)):
        """Run inference on an uploaded image (JPG/PNG)."""
        if _predictor is None:
            raise HTTPException(status_code=503, detail="Model not loaded")

        content = await file.read()
        start = time.perf_counter()

        try:
            detections = _predictor.predict_bytes(content, is_dicom=False)
        except Exception as e:
            # `from e` preserves the original traceback for production debugging;
            # without it the 422 hides whatever the predictor actually raised.
            raise HTTPException(status_code=422, detail=f"Failed to process image: {e}") from e

        elapsed_ms = (time.perf_counter() - start) * 1000

        return PredictionResponse(
            image_id=file.filename,
            num_detections=len(detections),
            detections=[Detection(**d) for d in detections],
            processing_time_ms=round(elapsed_ms, 2),
        )

    @app.post("/predict/dicom", response_model=PredictionResponse)
    async def predict_dicom(file: UploadFile = File(...)):
        """Run inference on an uploaded DICOM file."""
        if _predictor is None:
            raise HTTPException(status_code=503, detail="Model not loaded")

        content = await file.read()
        start = time.perf_counter()

        try:
            detections = _predictor.predict_bytes(content, is_dicom=True)
        except Exception as e:
            raise HTTPException(status_code=422, detail=f"Failed to process DICOM: {e}") from e

        elapsed_ms = (time.perf_counter() - start) * 1000

        return PredictionResponse(
            image_id=file.filename,
            num_detections=len(detections),
            detections=[Detection(**d) for d in detections],
            processing_time_ms=round(elapsed_ms, 2),
        )

    return app
