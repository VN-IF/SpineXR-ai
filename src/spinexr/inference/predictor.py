"""SpineXR inference predictor.

Loads a trained YOLOv8 model and runs inference on images.
Supports both JPG/PNG and DICOM inputs.
"""

from pathlib import Path

import numpy as np
from ultralytics import YOLO

from spinexr.constants import CLASS_NAMES
from spinexr.data.dicom_converter import apply_clahe, read_dicom_as_array, resize_longest_side


class SpineXRPredictor:
    """Wrapper around YOLOv8 for spine X-ray inference."""

    def __init__(
        self,
        weights_path: str | Path,
        conf: float = 0.25,
        iou: float = 0.45,
        device: str = "cpu",
    ):
        self.model = YOLO(str(weights_path))
        self.conf = conf
        self.iou = iou
        self.device = device

    def predict_image(self, image: np.ndarray) -> list[dict]:
        """Run inference on a numpy image array.

        Args:
            image: Grayscale or RGB numpy array.

        Returns:
            List of detection dicts with keys:
                class_id, class_name, confidence, bbox (xyxy in pixels)
        """
        results = self.model.predict(
            image,
            conf=self.conf,
            iou=self.iou,
            device=self.device,
            verbose=False,
        )

        detections = []
        for result in results:
            for box in result.boxes:
                det = {
                    "class_id": int(box.cls[0]),
                    "class_name": CLASS_NAMES[int(box.cls[0])],
                    "confidence": float(box.conf[0]),
                    "bbox": box.xyxy[0].tolist(),  # [x1, y1, x2, y2]
                }
                detections.append(det)

        return detections

    def predict_file(self, file_path: str | Path) -> list[dict]:
        """Run inference on an image file (JPG/PNG).

        Args:
            file_path: Path to image file.

        Returns:
            List of detection dicts.
        """
        import cv2

        image = cv2.imread(str(file_path), cv2.IMREAD_GRAYSCALE)
        if image is None:
            raise ValueError(f"Could not read image: {file_path}")
        return self.predict_image(image)

    def predict_dicom(self, dicom_path: str | Path) -> list[dict]:
        """Run inference on a DICOM file.

        Handles full DICOM preprocessing: VOI LUT, MONOCHROME1, CLAHE, resize.

        Args:
            dicom_path: Path to .dicom file.

        Returns:
            List of detection dicts.
        """
        image = read_dicom_as_array(Path(dicom_path))
        image = apply_clahe(image, clip_limit=2.0, tile_grid=(8, 8))
        image = resize_longest_side(image, target_size=1024)
        return self.predict_image(image)

    def predict_bytes(self, image_bytes: bytes, is_dicom: bool = False) -> list[dict]:
        """Run inference on raw bytes (for API usage).

        Args:
            image_bytes: Raw file bytes.
            is_dicom: If True, treat as DICOM; else treat as JPG/PNG.

        Returns:
            List of detection dicts.
        """
        if is_dicom:
            import io
            import pydicom
            from pydicom.pixel_data_handlers.util import apply_voi_lut

            ds = pydicom.dcmread(io.BytesIO(image_bytes))
            pixel_array = apply_voi_lut(ds.pixel_array, ds).astype(np.float64)
            if getattr(ds, "PhotometricInterpretation", "") == "MONOCHROME1":
                pixel_array = pixel_array.max() - pixel_array
            pmin, pmax = pixel_array.min(), pixel_array.max()
            if pmax > pmin:
                pixel_array = (pixel_array - pmin) / (pmax - pmin) * 255.0
            image = pixel_array.astype(np.uint8)
            image = apply_clahe(image, clip_limit=2.0, tile_grid=(8, 8))
            image = resize_longest_side(image, target_size=1024)
        else:
            import cv2
            nparr = np.frombuffer(image_bytes, np.uint8)
            image = cv2.imdecode(nparr, cv2.IMREAD_GRAYSCALE)
            if image is None:
                raise ValueError("Could not decode image bytes")

        return self.predict_image(image)
