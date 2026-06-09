"""YOLOv8 object detection module."""

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
from ultralytics import YOLO

from src.config import BGRColor, DetectionConfig
from src.exceptions import ModelLoadError

logger = logging.getLogger("object_detection.detector")


@dataclass(frozen=True)
class Detection:
    """
    Immutable detection result for a single object in one frame.

    Attributes:
        bbox: Bounding box as (x1, y1, x2, y2) pixel coordinates.
        confidence: Model confidence score in [0, 1].
        class_id: COCO class index.
        class_name: Human-readable class label.
        centroid: Center point (cx, cy) of the bounding box.
    """

    bbox: Tuple[int, int, int, int]
    confidence: float
    class_id: int
    class_name: str
    centroid: Tuple[int, int]


class ObjectDetector:
    """
    YOLOv8-based object detector for real-time inference.

    Handles model loading, device selection, and per-frame detection.
    Class colors are cached to avoid repeated random seeding overhead.
    """

    def __init__(self, config: DetectionConfig) -> None:
        """
        Args:
            config: Detection configuration (model path, thresholds, device).
        """
        self._config = config
        self._color_cache: Dict[int, BGRColor] = {}
        self._device = self._resolve_device(config.device)

        logger.info(
            "Loading YOLOv8 model '%s' on device '%s'",
            config.model_path,
            self._device,
        )

        try:
            self._model = YOLO(config.model_path)
        except Exception as exc:
            raise ModelLoadError(
                f"Failed to load model '{config.model_path}': {exc}"
            ) from exc

        logger.info("Model loaded successfully (inference_size=%d)", config.inference_size)

    @staticmethod
    def _resolve_device(device: str) -> str:
        """
        Resolve 'auto' to the best available compute device.

        Priority: CUDA GPU → Apple MPS → CPU.
        """
        if device != "auto":
            return device

        try:
            import torch

            if torch.cuda.is_available():
                return "cuda"
            if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
                return "mps"
        except ImportError:
            pass

        return "cpu"

    def detect(self, frame: np.ndarray) -> List[Detection]:
        """
        Run object detection on a single BGR frame.

        Args:
            frame: OpenCV BGR image (H × W × 3).

        Returns:
            List of Detection objects above the confidence threshold.
        """
        results = self._model.predict(
            source=frame,
            conf=self._config.confidence_threshold,
            imgsz=self._config.inference_size,
            device=self._device,
            verbose=False,
        )

        if not results or results[0].boxes is None or len(results[0].boxes) == 0:
            return []

        boxes = results[0].boxes
        names = results[0].names
        detections: List[Detection] = []

        # Vectorized extraction is faster than per-box .tolist() in tight loops
        xyxy = boxes.xyxy.cpu().numpy()
        confidences = boxes.conf.cpu().numpy()
        class_ids = boxes.cls.cpu().numpy().astype(int)

        for i in range(len(xyxy)):
            x1, y1, x2, y2 = map(int, xyxy[i])
            class_id = int(class_ids[i])
            detections.append(
                Detection(
                    bbox=(x1, y1, x2, y2),
                    confidence=float(confidences[i]),
                    class_id=class_id,
                    class_name=names[class_id],
                    centroid=((x1 + x2) // 2, (y1 + y2) // 2),
                )
            )

        return detections

    def get_class_color(self, class_id: int) -> BGRColor:
        """
        Return a deterministic BGR color for a COCO class ID.

        Colors are computed once and cached for performance.

        Args:
            class_id: Integer class index from the model.

        Returns:
            BGR color tuple suitable for OpenCV drawing functions.
        """
        if class_id not in self._color_cache:
            # Deterministic pseudo-random color — no np.random.seed side effects
            rng = np.random.default_rng(seed=class_id + 42)
            rgb = rng.integers(80, 255, size=3)
            self._color_cache[class_id] = (int(rgb[2]), int(rgb[1]), int(rgb[0]))

        return self._color_cache[class_id]

    @property
    def model_name(self) -> str:
        """Short display name of the loaded model weights file."""
        return Path(self._config.model_path).name
