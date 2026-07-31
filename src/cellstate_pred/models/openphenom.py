from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from ..utils import ProjectPaths


class OpenPhenomEncoder:
    name = "openphenom"

    def __init__(self, params: dict[str, Any] | None = None):
        self.params = params or {}
        self._model = None
        self._load_error: Exception | None = None
        self.output_dim = int(self.params.get("output_dim", 256))
        self.expected_input_size = (256, 256)
        self.expected_channels = int(self.params.get("expected_channels", 2))

        raw_dir = self.params.get("model_dir", "./model")
        if not raw_dir:
            raise ValueError(
                "model_dir is empty — set it in the encoder config, e.g.:\n"
                "  encoder:\n"
                "    model_dir: './model'\n"
                "Download the OpenPhenom model from "
                "https://github.com/recursionpharma/OpenPhenom "
                "and place it in that directory."
            )
        self.model_dir = str(ProjectPaths.model_dir)
        self.model_filename = str(self.params.get("model_filename", "model.pt"))

        model_file = Path(self.model_dir) / self.model_filename
        if not model_file.exists():
            raise FileNotFoundError(
                f"OpenPhenom model file not found: {model_file}\n"
                "Download the model from "
                "https://github.com/recursionpharma/OpenPhenom "
                "and place it in the model_dir directory."
            )

    def _get_model(self):
        if self._model is None and self._load_error is None:
            try:
                from OpenPhenom.huggingface_mae import MAEModel

                self._model = MAEModel.from_pretrained(
                    self.model_dir, filename=self.model_filename
                )
                self._model.eval()
            except Exception as exc:
                self._load_error = exc
        return self._model

    def embed_batch(self, crops: np.ndarray) -> np.ndarray:
        """Embed crops using the OpenPhenom MAE model.

        ``crops``: (N, C, H, W) uint8
        Returns: (N, D) float32
        """
        model = self._get_model()
        if model is None:
            msg = (
                "OpenPhenom model could not be loaded. "
                "Make sure the 'openphenom' dependency is installed "
                "and the model weights are available."
            )
            raise RuntimeError(msg) from self._load_error

        embeddings = []
        import torch

        device = next(model.parameters()).device
        for c in crops:
            t = torch.from_numpy(c.astype("float32")).unsqueeze(0).to(device)
            with torch.no_grad():
                emb = model.predict(t)
            embeddings.append(emb.cpu().numpy())
        return np.vstack(embeddings).astype("float32")
