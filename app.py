"""Application orchestrator — wires all modules into the main pipeline."""

import logging
import sys
from typing import Optional

from src.camera import WebcamCapture
from src.config import QUIT_KEY_CODES, AppConfig
from src.detector import ObjectDetector
from src.exceptions import AppError, CameraError, ConfigurationError, ModelLoadError
from src.tracker import ObjectTracker
from src.utils.fps import FPSCounter
from src.utils.logger import setup_logger
from src.visualizer import FrameVisualizer

logger = logging.getLogger("object_detection.app")


class DetectionApp:
    """
    Main application class for real-time object detection and tracking.

    Orchestrates the full pipeline:
        Webcam → Detect → Track → Visualize → Display

    All dependencies are injected via AppConfig, making the class
    straightforward to test and extend.
    """

    def __init__(self, config: AppConfig) -> None:
        """
        Args:
            config: Validated application configuration.
        """
        self._config = config
        self._detector: Optional[ObjectDetector] = None
        self._tracker: Optional[ObjectTracker] = None
        self._visualizer: Optional[FrameVisualizer] = None
        self._fps_counter: Optional[FPSCounter] = None

    def run(self) -> int:
        """
        Execute the main detection loop.

        Returns:
            Process exit code (0 = success, 1 = error).
        """
        self._initialize_logging()
        self._log_banner()
        self._initialize_components()

        camera = WebcamCapture(self._config.camera)

        try:
            with camera:
                self._visualizer.setup_window()
                logger.info("Pipeline running — press Q or ESC to quit")
                self._main_loop(camera)

        except CameraError as exc:
            logger.error("Camera error: %s", exc)
            return 1
        except KeyboardInterrupt:
            logger.info("Interrupted by user (Ctrl+C)")
        finally:
            self._cleanup()

        return 0

    def _initialize_logging(self) -> None:
        """Set up structured logging from config."""
        setup_logger(
            level=self._config.logging.level,
            log_to_file=self._config.logging.log_to_file,
            log_dir=self._config.logging.log_dir,
            log_filename=self._config.logging.log_filename,
        )

    def _initialize_components(self) -> None:
        """Instantiate detector, tracker, visualizer, and FPS counter."""
        self._detector = ObjectDetector(self._config.detection)
        self._tracker = ObjectTracker(self._config.tracking)
        self._visualizer = FrameVisualizer(self._config.display)
        self._fps_counter = FPSCounter(self._config.display.fps_window_size)

    def _main_loop(self, camera: WebcamCapture) -> None:
        """
        Core per-frame processing loop.

        Args:
            camera: Open WebcamCapture instance.
        """
        assert self._detector is not None
        assert self._tracker is not None
        assert self._visualizer is not None
        assert self._fps_counter is not None

        for frame in camera.frames():
            # ── Pipeline: Detect → Track ──────────────────────────────────────
            detections = self._detector.detect(frame)
            tracked_objects = self._tracker.update(detections)

            # ── Render overlays ───────────────────────────────────────────────
            fps = self._fps_counter.tick()
            annotated = self._visualizer.annotate_frame(
                frame=frame,
                tracked_objects=tracked_objects,
                detector=self._detector,
                fps=fps,
                active_count=self._tracker.active_count,
                total_count=self._tracker.total_objects_seen,
            )

            # ── Display and handle input ──────────────────────────────────────
            key = self._visualizer.show(annotated)
            if key in QUIT_KEY_CODES:
                logger.info("Quit key pressed — shutting down")
                break

    def _cleanup(self) -> None:
        """Release OpenCV windows and log shutdown."""
        if self._visualizer is not None:
            self._visualizer.destroy()
        logger.info("Resources released — goodbye!")

    @staticmethod
    def _log_banner() -> None:
        """Print a startup banner to the log."""
        logger.info("=" * 62)
        logger.info("  Real-Time Object Detection and Tracking System  v%s", "1.0.0")
        logger.info("=" * 62)


def run_app(config_path: Optional[str] = None) -> int:
    """
    Load configuration and start the detection application.

    Args:
        config_path: Optional override path to settings YAML.

    Returns:
        Process exit code.
    """
    try:
        from src.config import load_config

        config = load_config(config_path)
        app = DetectionApp(config)
        return app.run()

    except ConfigurationError as exc:
        print(f"[Configuration Error] {exc}", file=sys.stderr)
        return 1
    except ModelLoadError as exc:
        print(f"[Model Error] {exc}", file=sys.stderr)
        return 1
    except AppError as exc:
        print(f"[Application Error] {exc}", file=sys.stderr)
        return 1
