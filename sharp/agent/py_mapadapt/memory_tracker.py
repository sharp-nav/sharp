"""Per-episode memory tracking for the sparse hierarchical grid.

Records the number of bytes consumed by the sparse voxel representation
each time a frame is splatted, so the RL training loop can compute an
average memory usage per episode and penalize budget violations.
"""

from __future__ import annotations

import numpy as np


class EpisodeMemoryTracker:
    """Accumulates per-frame voxel memory across an episode."""

    def __init__(self) -> None:
        self._frame_bytes: list[int] = []

    def record(self, grid) -> None:
        """Record memory consumption for one frame."""
        self._frame_bytes.append(grid.byte_size() if grid is not None else 0)

    def reset(self) -> None:
        self._frame_bytes.clear()

    def mean_bytes(self) -> float:
        return float(np.mean(self._frame_bytes)) if self._frame_bytes else 0.0

    def last_bytes(self) -> int:
        """Return the most recently recorded byte count (0 if no frames yet)."""
        return self._frame_bytes[-1] if self._frame_bytes else 0

    def history(self) -> list[int]:
        return list(self._frame_bytes)

    def max_bytes(self) -> float:
        return float(np.max(self._frame_bytes)) if self._frame_bytes else 0.0

    def total_frames(self) -> int:
        return len(self._frame_bytes)


# ── Global tracker singleton (set by the RL training loop) ──────────────

_ACTIVE_TRACKER: EpisodeMemoryTracker | None = None


def set_memory_tracker(tracker: EpisodeMemoryTracker) -> None:
    global _ACTIVE_TRACKER
    _ACTIVE_TRACKER = tracker


def clear_memory_tracker() -> None:
    global _ACTIVE_TRACKER
    _ACTIVE_TRACKER = None


def get_active_tracker() -> EpisodeMemoryTracker | None:
    return _ACTIVE_TRACKER
