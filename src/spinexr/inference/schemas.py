"""Pydantic models for SpineXR API request/response schemas."""

from pydantic import BaseModel, Field


class Detection(BaseModel):
    """A single detected abnormality."""

    class_id: int = Field(description="Class index (0-6)")
    class_name: str = Field(description="Human-readable class name")
    confidence: float = Field(description="Detection confidence score (0-1)")
    bbox: list[float] = Field(description="Bounding box [x1, y1, x2, y2] in pixels")


class PredictionResponse(BaseModel):
    """Response from /predict endpoint."""

    image_id: str | None = Field(default=None, description="Image identifier")
    num_detections: int = Field(description="Number of detections found")
    detections: list[Detection] = Field(description="List of detected abnormalities")
    processing_time_ms: float = Field(description="Inference time in milliseconds")


class HealthResponse(BaseModel):
    """Response from /health endpoint."""

    status: str = "ok"
    model_loaded: bool
    version: str
