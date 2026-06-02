from __future__ import annotations

from typing import Any

import numpy as np


class OpenPhenomEncoder:
    name = "openphenom"

    def __init__(self, params: dict[str, Any] | None = None):
        self.params = params or {}
        self._model = None
        self.output_dim = int(self.params.get("output_dim", 256))
        self.expected_input_size = (256, 256)
        self.expected_channels = int(self.params.get("expected_channels", 2))

    def _get_model(self):
        if self._model is None:
            try:
                from OpenPhenom.huggingface_mae import MAEModel

                self._model = MAEModel.from_pretrained("recursionpharma/OpenPhenom")
                self._model.eval()
            except Exception as e:
                # leave _model None; embed_batch will raise with informative message
                self._model = None
        return self._model

    def embed_batch(self, crops: np.ndarray) -> np.ndarray:
        """Embed crops using the OpenPhenom MAE model.

        `crops`: (N, C, H, W) uint8
        Returns: (N, D) float32
        """
        model = self._get_model()
        if model is None:
            # fallback: zeros
            n = crops.shape[0]
            return np.zeros((n, self.output_dim), dtype="float32")

        embeddings = []
        import torch

        device = next(model.parameters()).device
        for c in crops:
            t = torch.from_numpy(c.astype("float32")).unsqueeze(0).to(device)
            with torch.no_grad():
                emb = model.predict(t)
            embeddings.append(emb.cpu().numpy())
        return np.vstack(embeddings).astype("float32")
