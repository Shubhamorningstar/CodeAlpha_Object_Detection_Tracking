"""Frames-per-second calculation utility."""

import time
from collections import deque
from typing import Deque


class FPSCounter:
    """
    Smooth FPS calculator using a rolling time window.

    Avoids jitter from single-frame timing by averaging over
    the most recent N frame intervals.
    """

    def __init__(self, window_size: int = 30) -> None:
        """
        Args:
            window_size: Number of recent timestamps to include in the average.
        """
        self._window_size = window_size
        self._timestamps: Deque[float] = deque(maxlen=window_size)

    def tick(self) -> float:
        """
        Record the current frame timestamp and return smoothed FPS.

        Returns:
            Estimated frames per second (0.0 until at least 2 frames recorded).
        """
        now = time.perf_counter()
        self._timestamps.append(now)

        if len(self._timestamps) < 2:
            return 0.0

        elapsed = self._timestamps[-1] - self._timestamps[0]
        if elapsed <= 0:
            return 0.0

        return (len(self._timestamps) - 1) / elapsed

    def reset(self) -> None:
        """Clear all recorded timestamps."""
        self._timestamps.clear()
