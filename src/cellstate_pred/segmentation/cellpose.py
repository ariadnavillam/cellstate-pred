from __future__ import annotations

from typing import Any

import numpy as np
from skimage import measure, morphology

from .base import SegmentationResult


class CellposeSegmenter:
    name = "cellpose"

    def __init__(self, params: dict[str, Any] | None = None):
        self.params = params or {}
        self._model = None

    def _get_model(self):
        if self._model is None:
            try:
                from cellpose import models

                gpu = str(self.params.get("cellpose_gpu", "auto")).strip().lower()
                gpu_flag = gpu == "true" or gpu == "1" or gpu == "auto"
                self._model = models.CellposeModel(
                    gpu=gpu_flag,
                    model_type=self.params.get("cellpose_model_type", "cyto"),
                )
            except Exception:
                # If Cellpose is not available, keep model None and fall back to simple CC.
                self._model = None
        return self._model

    def segment(self, image_stack: np.ndarray, schema=None) -> SegmentationResult:
        """Segment the image_stack (C, H, W). Returns SegmentationResult.

        Uses only the channels specified by ``cellpose_channels`` in params
        (1-based indices, e.g. ``[1, 2]`` for the first two channels).
        Falls back to ``[0]`` if the parameter is missing or every index is
        out of range.
        """
        # --- resolve which channels cellpose should use ----------
        cellpose_channels = self.params.get("cellpose_channels", [1, 2])
        selected_indices = [i - 1 for i in cellpose_channels]
        n_available = image_stack.shape[0]
        selected_indices = [i for i in selected_indices if 0 <= i < n_available]
        if not selected_indices:
            selected_indices = [0]

        cellpose_input = image_stack[selected_indices]

        model = self._get_model()

        eval_out = model.eval(
            cellpose_input,
            diameter=self.params.get("cellpose_diameter", 45),
            flow_threshold=self.params.get("cellpose_flow_threshold", 0.4),
            cellprob_threshold=self.params.get("cellpose_cellprob_threshold", -2.0),
        )
        mask = eval_out[0] if isinstance(eval_out, tuple) else eval_out
        backend = "cellpose"

        if self.params.get("min_mask_area", 0) > 0:
            mask = morphology.remove_small_objects(
                mask.astype(bool), min_size=int(self.params["min_mask_area"])
            )
            mask, _, _ = measure.relabel_sequential(mask.astype(int))

        props = measure.regionprops(mask)
        n = len(props)
        bboxes = np.zeros((n, 4), dtype=int)
        centroids = np.zeros((n, 2), dtype=float)
        object_ids = np.zeros((n,), dtype=int)
        for i, p in enumerate(props):
            bboxes[i] = p.bbox
            centroids[i] = p.centroid
            object_ids[i] = p.label

        result = SegmentationResult(
            masks=mask.astype(int),
            bboxes=bboxes,
            centroids=centroids,
            object_ids=object_ids,
            backend=backend,
            params=self.params,
        )
        return result
