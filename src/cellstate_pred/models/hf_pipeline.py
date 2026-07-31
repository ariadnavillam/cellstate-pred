from __future__ import annotations

from typing import Any

import numpy as np


class HFPipelineEncoder:
    name = "hf"

    def __init__(self, params: dict[str, Any] | None = None):
        self.params = params or {}
        self.output_dim = int(self.params.get("output_dim", 512))
        self.expected_input_size = (224, 224)
        self.expected_channels = int(self.params.get("expected_channels", 3))
        self._pipe = None
        self._load_error: Exception | None = None

    def _get_pipeline(self):
        if self._pipe is None and self._load_error is None:
            try:
                from transformers import pipeline

                self._pipe = pipeline("image-feature-extraction")
            except Exception as exc:
                self._load_error = exc
        return self._pipe

    def embed_batch(self, crops: np.ndarray) -> np.ndarray:
        """Embed crops using a HuggingFace image-feature-extraction pipeline."""
        pipe = self._get_pipeline()
        if pipe is None:
            msg = (
                "HuggingFace image-feature-extraction pipeline could not "
                "be loaded. Make sure 'transformers' is installed."
            )
            raise RuntimeError(msg) from self._load_error

        out = []
        for i in range(crops.shape[0]):
            img = crops[i]
            res = pipe(img)
            if isinstance(res, list) and res:
                vec = res[0].get("embedding") or res[0].get("features")
                if vec is None:
                    vec = np.zeros((self.output_dim,), dtype="float32")
            else:
                vec = np.zeros((self.output_dim,), dtype="float32")
            out.append(np.asarray(vec, dtype="float32"))
        return np.vstack(out)
