"""Configuration loader and typed settings dataclasses."""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Optional, Set, Tuple

import yaml

from src.exceptions import ConfigurationError

# Type alias for BGR color tuples used by OpenCV
BGRColor = Tuple[int, int, int]

# Keys that quit the application
QUIT_KEY_CODES: Set[int] = {ord("q"), ord("Q"), 27}


@dataclass(frozen=True)
class CameraConfig:
    """Webcam capture settings."""

    index: int = 0
    width: int = 1280
    height: int = 720
    max_read_failures: int = 10


@dataclass(frozen=True)
class DetectionConfig:
    """YOLOv8 inference settings."""

    model_path: str = "yolov8n.pt"
    confidence_threshold: float = 0.5
    inference_size: int = 640
    device: str = "auto"


@dataclass(frozen=True)
class TrackingConfig:
    """Multi-object tracking settings."""

    iou_threshold: float = 0.3
    max_disappeared: int = 30


@dataclass(frozen=True)
class DisplayConfig:
    """UI and visualization settings."""

    window_name: str = "Real-Time Object Detection & Tracking"
    window_width: int = 1280
    window_height: int = 720
    show_fps: bool = True
    show_object_count: bool = True
    show_track_ids: bool = True
    show_confidence: bool = True
    show_footer: bool = True
    fps_window_size: int = 30

    # Visual theme (BGR)
    panel_color: BGRColor = (25, 25, 35)
    panel_alpha: float = 0.72
    accent_color: BGRColor = (80, 220, 100)
    text_color: BGRColor = (255, 255, 255)
    muted_color: BGRColor = (160, 160, 170)
    warning_color: BGRColor = (80, 160, 255)
    footer_color: BGRColor = (20, 20, 28)


@dataclass(frozen=True)
class LoggingConfig:
    """Logging behavior settings."""

    level: str = "INFO"
    log_to_file: bool = True
    log_dir: str = "logs"
    log_filename: str = "app.log"


@dataclass(frozen=True)
class AppConfig:
    """Root configuration container."""

    camera: CameraConfig = field(default_factory=CameraConfig)
    detection: DetectionConfig = field(default_factory=DetectionConfig)
    tracking: TrackingConfig = field(default_factory=TrackingConfig)
    display: DisplayConfig = field(default_factory=DisplayConfig)
    logging: LoggingConfig = field(default_factory=LoggingConfig)


def _validate_config(config: AppConfig) -> None:
    """Raise ConfigurationError if any setting is out of acceptable range."""
    if not 0.0 < config.detection.confidence_threshold <= 1.0:
        raise ConfigurationError(
            f"confidence_threshold must be in (0, 1], got {config.detection.confidence_threshold}"
        )
    if not 0.0 < config.tracking.iou_threshold <= 1.0:
        raise ConfigurationError(
            f"iou_threshold must be in (0, 1], got {config.tracking.iou_threshold}"
        )
    if config.camera.index < 0:
        raise ConfigurationError(f"camera.index must be >= 0, got {config.camera.index}")
    if config.detection.inference_size < 320:
        raise ConfigurationError("detection.inference_size must be >= 320")


def load_config(config_path: Optional[str] = None) -> AppConfig:
    """
    Load application configuration from a YAML file.

    Args:
        config_path: Path to settings YAML. Defaults to config/settings.yaml
                     relative to the project root.

    Returns:
        Validated AppConfig instance.

    Raises:
        ConfigurationError: If the file is missing or contains invalid values.
    """
    if config_path is None:
        # Resolve relative to project root (parent of src/)
        project_root = Path(__file__).resolve().parent.parent
        config_path = str(project_root / "config" / "settings.yaml")

    path = Path(config_path)
    if not path.exists():
        raise ConfigurationError(f"Configuration file not found: {path}")

    try:
        with path.open("r", encoding="utf-8") as file:
            raw: Dict[str, Any] = yaml.safe_load(file) or {}
    except yaml.YAMLError as exc:
        raise ConfigurationError(f"Invalid YAML in {path}: {exc}") from exc

    config = AppConfig(
        camera=CameraConfig(**raw.get("camera", {})),
        detection=DetectionConfig(**raw.get("detection", {})),
        tracking=TrackingConfig(**raw.get("tracking", {})),
        display=DisplayConfig(**raw.get("display", {})),
        logging=LoggingConfig(**raw.get("logging", {})),
    )

    _validate_config(config)
    return config
