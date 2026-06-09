"""Custom exception hierarchy for the application."""


class AppError(Exception):
    """Base exception for all application-level errors."""


class ConfigurationError(AppError):
    """Raised when configuration loading or validation fails."""


class CameraError(AppError):
    """Raised when the webcam cannot be opened or read reliably."""


class ModelLoadError(AppError):
    """Raised when the YOLOv8 model fails to load."""
