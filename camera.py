"""Webcam capture module with robust error handling."""

import logging
import time
from typing import Generator, Optional, Tuple

import cv2
import numpy as np

from src.config import CameraConfig
from src.exceptions import CameraError

logger = logging.getLogger("object_detection.camera")


class WebcamCapture:
    """
    Context-managed webcam wrapper with configurable resolution and retries.

    Usage:
        with WebcamCapture(config) as cam:
            for frame in cam.frames():
                process(frame)
    """

    def __init__(self, config: CameraConfig) -> None:
        """
        Args:
            config: Camera index, resolution, and failure tolerance settings.
        """
        self._config = config
        self._cap: Optional[cv2.VideoCapture] = None
        self._consecutive_failures: int = 0

    def __enter__(self) -> "WebcamCapture":
        self.open()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.release()

    def open(self) -> None:
        """
        Open the webcam and verify that frames can be read.

        Raises:
            CameraError: If the device cannot be opened or initial read fails.
        """
        logger.info("Opening webcam at index %d", self._config.index)
        self._cap = cv2.VideoCapture(self._config.index)

        if not self._cap.isOpened():
            raise CameraError(
                f"Cannot open webcam (index {self._config.index}).\n"
                "  • Verify a camera is connected.\n"
                "  • Close other applications using the camera.\n"
                "  • On macOS, grant camera permission to your terminal/IDE."
            )

        self._cap.set(cv2.CAP_PROP_FRAME_WIDTH, self._config.width)
        self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self._config.height)

        # Log actual resolution (driver may adjust requested values)
        actual_w = int(self._cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        actual_h = int(self._cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        logger.info("Webcam resolution: %dx%d", actual_w, actual_h)

        ret, frame = self._cap.read()
        if not ret or frame is None:
            self.release()
            raise CameraError(
                "Webcam opened but failed to read an initial frame.\n"
                "  • The camera may be in use by another application."
            )

        logger.info("Webcam ready")

    def read(self) -> Tuple[bool, Optional[np.ndarray]]:
        """
        Read the next frame from the webcam.

        Returns:
            Tuple of (success, frame). Frame is None on failure.
        """
        if self._cap is None or not self._cap.isOpened():
            return False, None
        return self._cap.read()

    def frames(self) -> Generator[np.ndarray, None, None]:
        """
        Generator that yields frames until max consecutive failures is reached.

        Yields:
            BGR numpy arrays from the webcam.

        Raises:
            CameraError: After exceeding max_read_failures consecutive errors.
        """
        while True:
            ret, frame = self.read()

            if ret and frame is not None:
                self._consecutive_failures = 0
                yield frame
                continue

            self._consecutive_failures += 1
            logger.warning(
                "Frame read failed (%d/%d)",
                self._consecutive_failures,
                self._config.max_read_failures,
            )

            if self._consecutive_failures >= self._config.max_read_failures:
                raise CameraError(
                    f"Webcam stopped responding after "
                    f"{self._config.max_read_failures} consecutive failures."
                )

            time.sleep(0.05)

    def release(self) -> None:
        """Release the webcam resource."""
        if self._cap is not None:
            self._cap.release()
            self._cap = None
            logger.info("Webcam released")
