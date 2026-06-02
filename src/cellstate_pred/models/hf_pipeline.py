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

    def _get_pipeline(self):
        if self._pipe is None:
            try:
                from transformers import pipeline

                self._pipe = pipeline("image-feature-extraction")
            except Exception:
                self._pipe = None
        return self._pipe

    def embed_batch(self, crops: np.ndarray) -> np.ndarray:
        pipe = self._get_pipeline()
        n = crops.shape[0]
        if pipe is None:
            return np.zeros((n, self.output_dim), dtype="float32")
        # naive loop to call pipeline per image; real implementation should batch
        out = []
        for i in range(n):
            img = crops[i]
            res = pipe(img)
            # pipeline outputs a dict; this is backend-dependent. We'll attempt to flatten.
            if isinstance(res, list) and res:
                vec = res[0].get("embedding") or res[0].get("features")
                if vec is None:
                    vec = np.zeros((self.output_dim,), dtype="float32")
            else:
                vec = np.zeros((self.output_dim,), dtype="float32")
            out.append(np.asarray(vec, dtype="float32"))
        return np.vstack(out)
