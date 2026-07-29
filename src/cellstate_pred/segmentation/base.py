from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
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

    # ------------------------------------------------------------------
    def save(self, path: str | Path) -> None:
        """Save the result to a compressed ``.npz`` file.

        Parameters
        ----------
        path:
            Destination file path (``.npz`` suffix is appended if missing).
        """
        path = Path(path)
        if path.suffix != ".npz":
            path = path.with_suffix(".npz")

        kwargs: dict[str, Any] = {
            "masks": self.masks,
            "bboxes": self.bboxes,
            "centroids": self.centroids,
            "object_ids": self.object_ids,
        }
        if self.scores is not None:
            kwargs["scores"] = self.scores

        metadata = json.dumps({"backend": self.backend, "params": self.params})
        kwargs["_metadata"] = np.frombuffer(metadata.encode("utf-8"), dtype=np.uint8)

        np.savez_compressed(str(path), **kwargs)

    @classmethod
    def load(cls, path: str | Path) -> "SegmentationResult":
        """Load a :class:`SegmentationResult` from a ``.npz`` file.

        Parameters
        ----------
        path:
            Path to the ``.npz`` file created by :meth:`save`.
        """
        data = np.load(str(path), allow_pickle=False)

        metadata = json.loads(data["_metadata"].tobytes().decode("utf-8"))

        scores = None
        if "scores" in data:
            scores = data["scores"]

        return cls(
            masks=data["masks"],
            bboxes=data["bboxes"],
            centroids=data["centroids"],
            object_ids=data["object_ids"],
            scores=scores,
            backend=metadata.get("backend", ""),
            params=metadata.get("params", {}),
        )


class Segmenter(Protocol):
    name: str

    def segment(self, image_stack: np.ndarray, schema) -> SegmentationResult:
        """Segment an image stack and return a SegmentationResult.

        `image_stack` is (C, H, W) float32 in [0, 1].
        """
        ...
