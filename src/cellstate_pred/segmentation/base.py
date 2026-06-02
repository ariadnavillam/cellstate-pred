from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol

import numpy as np


@dataclass
class SegmentationResult:
    masks: np.ndarray  # (H, W) int label image
    bboxes: np.ndarray  # (N, 4) min_row, min_col, max_row, max_col
    centroids: np.ndarray  # (N, 2) row, col
    object_ids: np.ndarray  # (N,) int
    scores: np.ndarray | None = None
    backend: str = ""
    params: dict[str, Any] = field(default_factory=dict)


class Segmenter(Protocol):
    name: str

    def segment(self, image_stack: np.ndarray, schema) -> SegmentationResult:
        """Segment an image stack and return a SegmentationResult.

        `image_stack` is (C, H, W) float32 in [0, 1].
        """
        ...
