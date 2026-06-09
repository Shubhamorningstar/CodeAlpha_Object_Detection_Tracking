"""IoU-based multi-object tracking module."""

import logging
from dataclasses import dataclass
from typing import Dict, List, Set, Tuple

import numpy as np

from src.config import TrackingConfig
from src.detector import Detection

logger = logging.getLogger("object_detection.tracker")

# Type alias for axis-aligned bounding boxes
BBox = Tuple[int, int, int, int]


@dataclass
class TrackedObject:
    """
    A detected object with a persistent tracking identity.

    Attributes:
        track_id: Unique integer ID assigned at first detection.
        detection: Latest detection data for this object.
        frames_since_seen: Consecutive frames without a matching detection.
    """

    track_id: int
    detection: Detection
    frames_since_seen: int = 0


class ObjectTracker:
    """
    Greedy IoU-based multi-object tracker.

    Associates per-frame detections with existing tracks by bounding-box
    overlap, assigns new IDs to unmatched detections, and prunes stale tracks.

    Suitable for real-time webcam scenarios with moderate object counts.
    """

    def __init__(self, config: TrackingConfig) -> None:
        """
        Args:
            config: Tracking thresholds and lifecycle settings.
        """
        self._config = config
        self._next_id: int = 1
        self._tracks: Dict[int, TrackedObject] = {}
        self._total_objects_seen: int = 0

        logger.debug(
            "Tracker initialized (iou_threshold=%.2f, max_disappeared=%d)",
            config.iou_threshold,
            config.max_disappeared,
        )

    @staticmethod
    def compute_iou(box_a: BBox, box_b: BBox) -> float:
        """
        Compute Intersection over Union between two axis-aligned boxes.

        Args:
            box_a: First box as (x1, y1, x2, y2).
            box_b: Second box as (x1, y1, x2, y2).

        Returns:
            IoU value in [0.0, 1.0].
        """
        x1 = max(box_a[0], box_b[0])
        y1 = max(box_a[1], box_b[1])
        x2 = min(box_a[2], box_b[2])
        y2 = min(box_a[3], box_b[3])

        intersection = max(0, x2 - x1) * max(0, y2 - y1)
        if intersection == 0:
            return 0.0

        area_a = (box_a[2] - box_a[0]) * (box_a[3] - box_a[1])
        area_b = (box_b[2] - box_b[0]) * (box_b[3] - box_b[1])
        union = area_a + area_b - intersection

        return intersection / union if union > 0 else 0.0

    def update(self, detections: List[Detection]) -> List[TrackedObject]:
        """
        Update tracker state with the current frame's detections.

        Args:
            detections: Detections produced by ObjectDetector for this frame.

        Returns:
            List of TrackedObject instances visible in the current frame.
        """
        if not detections:
            self._increment_all_tracks()
            return self._prune_and_return_active()

        if not self._tracks:
            return self._register_all_new(detections)

        return self._associate_and_update(detections)

    def _associate_and_update(self, detections: List[Detection]) -> List[TrackedObject]:
        """Match detections to existing tracks via greedy IoU assignment."""
        track_ids = list(self._tracks.keys())
        num_tracks = len(track_ids)
        num_dets = len(detections)

        # Pre-extract bboxes for vectorized IoU computation
        track_boxes = np.array([self._tracks[tid].detection.bbox for tid in track_ids])
        det_boxes = np.array([det.bbox for det in detections])

        # Build IoU matrix using broadcasting
        iou_matrix = self._batch_iou(track_boxes, det_boxes)

        matched_tracks: Set[int] = set()
        matched_dets: Set[int] = set()

        # Greedy assignment: repeatedly pick the highest IoU above threshold
        working_matrix = iou_matrix.copy()
        while working_matrix.size > 0:
            max_iou = working_matrix.max()
            if max_iou < self._config.iou_threshold:
                break

            row, col = np.unravel_index(working_matrix.argmax(), working_matrix.shape)
            track_id = track_ids[row]

            self._tracks[track_id].detection = detections[col]
            self._tracks[track_id].frames_since_seen = 0
            matched_tracks.add(track_id)
            matched_dets.add(col)

            working_matrix[row, :] = -1.0
            working_matrix[:, col] = -1.0

        # Register new tracks for unmatched detections
        for col, detection in enumerate(detections):
            if col not in matched_dets:
                self._register_new_track(detection)

        # Age tracks that were not matched this frame
        for track_id in track_ids:
            if track_id not in matched_tracks:
                self._tracks[track_id].frames_since_seen += 1

        return self._prune_and_return_active()

    @staticmethod
    def _batch_iou(track_boxes: np.ndarray, det_boxes: np.ndarray) -> np.ndarray:
        """
        Compute IoU matrix between two sets of boxes using NumPy broadcasting.

        Args:
            track_boxes: Shape (N, 4) array of [x1, y1, x2, y2].
            det_boxes: Shape (M, 4) array of [x1, y1, x2, y2].

        Returns:
            IoU matrix of shape (N, M).
        """
        # Expand dims for broadcasting: tracks (N,1,4) vs dets (1,M,4)
        t = track_boxes[:, np.newaxis, :]
        d = det_boxes[np.newaxis, :, :]

        x1 = np.maximum(t[..., 0], d[..., 0])
        y1 = np.maximum(t[..., 1], d[..., 1])
        x2 = np.minimum(t[..., 2], d[..., 2])
        y2 = np.minimum(t[..., 3], d[..., 3])

        intersection = np.maximum(0, x2 - x1) * np.maximum(0, y2 - y1)

        area_t = (track_boxes[:, 2] - track_boxes[:, 0]) * (track_boxes[:, 3] - track_boxes[:, 1])
        area_d = (det_boxes[:, 2] - det_boxes[:, 0]) * (det_boxes[:, 3] - det_boxes[:, 1])

        union = area_t[:, np.newaxis] + area_d[np.newaxis, :] - intersection

        return np.where(union > 0, intersection / union, 0.0)

    def _register_new_track(self, detection: Detection) -> TrackedObject:
        """Assign a new track ID to an unmatched detection."""
        track_id = self._next_id
        self._next_id += 1
        self._total_objects_seen += 1

        tracked = TrackedObject(track_id=track_id, detection=detection)
        self._tracks[track_id] = tracked
        logger.debug("New track registered: ID=%d (%s)", track_id, detection.class_name)
        return tracked

    def _register_all_new(self, detections: List[Detection]) -> List[TrackedObject]:
        """Bootstrap tracks when no prior tracks exist."""
        return [self._register_new_track(det) for det in detections]

    def _increment_all_tracks(self) -> None:
        """Increment the miss counter for every active track."""
        for track in self._tracks.values():
            track.frames_since_seen += 1

    def _prune_and_return_active(self) -> List[TrackedObject]:
        """Remove expired tracks and return those seen in the current frame."""
        stale_ids = [
            tid
            for tid, track in self._tracks.items()
            if track.frames_since_seen > self._config.max_disappeared
        ]
        for tid in stale_ids:
            logger.debug("Track pruned: ID=%d", tid)
            del self._tracks[tid]

        return [t for t in self._tracks.values() if t.frames_since_seen == 0]

    @property
    def active_count(self) -> int:
        """Number of objects visible in the current frame."""
        return sum(1 for t in self._tracks.values() if t.frames_since_seen == 0)

    @property
    def total_objects_seen(self) -> int:
        """Cumulative count of unique objects tracked since initialization."""
        return self._total_objects_seen
