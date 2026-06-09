#!/usr/bin/env python3
"""
Real-Time Object Detection and Tracking System
===============================================
Entry point for the application.

Usage:
    python main.py
    python main.py --config config/settings.yaml
    python main.py --camera 1 --model yolov8s.pt --confidence 0.4
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

# Ensure project root is on sys.path when running as a script
PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import load_config, AppConfig
from src.exceptions import ConfigurationError


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments for runtime overrides."""
    parser = argparse.ArgumentParser(
        description="Real-Time Object Detection and Tracking System (YOLOv8)",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--config",
        type=str,
        default=None,
        help="Path to settings YAML file",
    )
    parser.add_argument(
        "--camera",
        type=int,
        default=None,
        help="Webcam device index (overrides config)",
    )
    parser.add_argument(
        "--model",
        type=str,
        default=None,
        help="YOLOv8 model weights path (overrides config)",
    )
    parser.add_argument(
        "--confidence",
        type=float,
        default=None,
        help="Detection confidence threshold 0–1 (overrides config)",
    )
    parser.add_argument(
        "--log-level",
        type=str,
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        default=None,
        help="Logging verbosity (overrides config)",
    )
    return parser.parse_args()


def apply_cli_overrides(config: AppConfig, args: argparse.Namespace) -> AppConfig:
    """
    Apply command-line overrides to a loaded AppConfig.

    Uses dataclasses.replace() pattern via manual reconstruction since
    nested frozen dataclasses require field-level replacement.
    """
    from dataclasses import replace

    camera = config.camera
    detection = config.detection
    logging_cfg = config.logging

    if args.camera is not None:
        camera = replace(camera, index=args.camera)
    if args.model is not None:
        detection = replace(detection, model_path=args.model)
    if args.confidence is not None:
        detection = replace(detection, confidence_threshold=args.confidence)
    if args.log_level is not None:
        logging_cfg = replace(logging_cfg, level=args.log_level)

    return AppConfig(
        camera=camera,
        detection=detection,
        tracking=config.tracking,
        display=config.display,
        logging=logging_cfg,
    )


def main() -> int:
    """Application entry point."""
    args = parse_args()

    try:
        config = load_config(args.config)
        config = apply_cli_overrides(config, args)
    except ConfigurationError as exc:
        print(f"[Configuration Error] {exc}", file=sys.stderr)
        return 1

    # Re-use run_app logic but with potentially overridden config
    from src.app import DetectionApp

    app = DetectionApp(config)
    return app.run()


if __name__ == "__main__":
    sys.exit(main())
