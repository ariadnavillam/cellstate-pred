from __future__ import annotations

from typing import Protocol

import numpy as np


class Encoder(Protocol):
    name: str
    output_dim: int
    expected_input_size: tuple[int, int]
    expected_channels: int

    def embed_batch(self, crops: np.ndarray) -> np.ndarray:
        """Embed a batch of crops.

        `crops`: (N, C, H, W) uint8 or float
        Returns: (N, D) float32
        """
        ...
