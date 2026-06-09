"""Frame annotation and heads-up display rendering."""

import logging
from typing import List

import cv2
import numpy as np

from src.config import BGRColor, DisplayConfig
from src.detector import ObjectDetector
from src.tracker import TrackedObject

logger = logging.getLogger("object_detection.visualizer")

# OpenCV font constants used throughout the UI
_FONT = cv2.FONT_HERSHEY_SIMPLEX
_FONT_SCALE_LABEL = 0.55
_FONT_THICKNESS = 2


class FrameVisualizer:
    """
    Renders detection overlays and a professional HUD on video frames.

    Separates all drawing logic from the main application loop so the
    UI can be modified independently of detection/tracking code.
    """

    def __init__(self, config: DisplayConfig) -> None:
        """
        Args:
            config: Display theme, toggles, and window settings.
        """
        self._config = config

    def setup_window(self) -> None:
        """Create and size the OpenCV display window."""
        cv2.namedWindow(self._config.window_name, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(
            self._config.window_name,
            self._config.window_width,
            self._config.window_height,
        )
        logger.debug("Display window created: '%s'", self._config.window_name)

    def annotate_frame(
        self,
        frame: np.ndarray,
        tracked_objects: List[TrackedObject],
        detector: ObjectDetector,
        fps: float,
        active_count: int,
        total_count: int,
    ) -> np.ndarray:
        """
        Draw all overlays on a frame and return the annotated copy.

        Args:
            frame: Raw BGR frame from the webcam.
            tracked_objects: Active tracked objects for this frame.
            detector: Detector instance (used for per-class colors).
            fps: Current smoothed frames per second.
            active_count: Objects visible right now.
            total_count: Cumulative unique objects tracked.

        Returns:
            Annotated frame (same array, modified in-place for performance).
        """
        for tracked in tracked_objects:
            color = detector.get_class_color(tracked.detection.class_id)
            self._draw_tracked_object(frame, tracked, color)

        self._draw_header(frame, fps, active_count, total_count, detector.model_name)

        if self._config.show_footer:
            self._draw_footer(frame)

        return frame

    def show(self, frame: np.ndarray) -> int:
        """
        Display a frame and return the key code pressed (if any).

        Args:
            frame: Annotated BGR frame to display.

        Returns:
            Integer key code from cv2.waitKey, or -1 if no key pressed.
        """
        cv2.imshow(self._config.window_name, frame)
        return cv2.waitKey(1) & 0xFF

    def destroy(self) -> None:
        """Close all OpenCV windows."""
        cv2.destroyAllWindows()

    # ── Private drawing helpers ───────────────────────────────────────────────

    def _draw_tracked_object(
        self,
        frame: np.ndarray,
        tracked: TrackedObject,
        color: BGRColor,
    ) -> None:
        """Draw bounding box, label, centroid, and optional track ID badge."""
        det = tracked.detection
        x1, y1, x2, y2 = det.bbox

        # Bounding box with subtle shadow for depth
        cv2.rectangle(frame, (x1 + 1, y1 + 1), (x2 + 1, y2 + 1), (0, 0, 0), 3)
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

        # Centroid marker
        cv2.circle(frame, det.centroid, 5, color, -1)
        cv2.circle(frame, det.centroid, 5, (255, 255, 255), 1)

        # Build label string based on config toggles
        label_parts: List[str] = []
        if self._config.show_track_ids:
            label_parts.append(f"ID:{tracked.track_id}")
        label_parts.append(det.class_name)
        if self._config.show_confidence:
            label_parts.append(f"{det.confidence:.0%}")
        label = " ".join(label_parts)

        self._draw_label(frame, label, x1, y1, color)

        # Track ID badge on bottom-left of box
        if self._config.show_track_ids:
            badge = f"#{tracked.track_id}"
            cv2.putText(
                frame, badge,
                (x1 + 4, y2 - 8),
                _FONT, 0.45, self._config.warning_color, 1, cv2.LINE_AA,
            )

    def _draw_label(
        self,
        frame: np.ndarray,
        text: str,
        x: int,
        y: int,
        bg_color: BGRColor,
    ) -> None:
        """Draw a text label with a filled background pill above a bounding box."""
        (text_w, text_h), baseline = cv2.getTextSize(
            text, _FONT, _FONT_SCALE_LABEL, _FONT_THICKNESS
        )
        pad = 6
        label_top = max(y - text_h - baseline - pad * 2, 0)
        label_bottom = label_top + text_h + baseline + pad

        cv2.rectangle(
            frame,
            (x, label_top),
            (x + text_w + pad * 2, label_bottom),
            bg_color,
            -1,
        )
        cv2.putText(
            frame, text,
            (x + pad, label_bottom - baseline - pad // 2),
            _FONT, _FONT_SCALE_LABEL, (0, 0, 0), _FONT_THICKNESS, cv2.LINE_AA,
        )

    def _draw_header(
        self,
        frame: np.ndarray,
        fps: float,
        active_count: int,
        total_count: int,
        model_name: str,
    ) -> None:
        """Draw semi-transparent top panel with live statistics."""
        h, w = frame.shape[:2]
        panel_h = 82

        overlay = frame.copy()
        cv2.rectangle(overlay, (0, 0), (w, panel_h), self._config.panel_color, -1)
        cv2.addWeighted(overlay, self._config.panel_alpha, frame, 1 - self._config.panel_alpha, 0, frame)

        # Accent line under header
        cv2.line(frame, (0, panel_h), (w, panel_h), self._config.accent_color, 2)

        # Title
        cv2.putText(
            frame, "YOLOv8  Object Detection & Tracking",
            (16, 30), _FONT, 0.72, self._config.text_color, 2, cv2.LINE_AA,
        )

        # Model badge
        cv2.putText(
            frame, f"[{model_name}]",
            (16, 54), _FONT, 0.42, self._config.muted_color, 1, cv2.LINE_AA,
        )

        # Live stats on the right side of the header
        stats: List[str] = []
        if self._config.show_fps:
            stats.append(f"FPS: {fps:.1f}")
        if self._config.show_object_count:
            stats.append(f"Active: {active_count}")
            stats.append(f"Total: {total_count}")

        x_offset = w - 16
        for stat in reversed(stats):
            (tw, _), _ = cv2.getTextSize(stat, _FONT, 0.58, 2)
            x_offset -= tw
            cv2.putText(
                frame, stat,
                (x_offset, 38), _FONT, 0.58, self._config.accent_color, 2, cv2.LINE_AA,
            )
            x_offset -= 28

    def _draw_footer(self, frame: np.ndarray) -> None:
        """Draw a bottom status bar with keyboard hints."""
        h, w = frame.shape[:2]
        footer_h = 32

        overlay = frame.copy()
        cv2.rectangle(
            overlay,
            (0, h - footer_h), (w, h),
            self._config.footer_color, -1,
        )
        cv2.addWeighted(overlay, 0.75, frame, 0.25, 0, frame)

        hint = "Press  Q  or  ESC  to quit"
        cv2.putText(
            frame, hint,
            (16, h - 10), _FONT, 0.48, self._config.muted_color, 1, cv2.LINE_AA,
        )

        # Live indicator dot
        cv2.circle(frame, (w - 80, h - 14), 5, (0, 0, 255), -1)
        cv2.putText(
            frame, "LIVE",
            (w - 68, h - 10), _FONT, 0.45, (0, 80, 255), 1, cv2.LINE_AA,
        )
