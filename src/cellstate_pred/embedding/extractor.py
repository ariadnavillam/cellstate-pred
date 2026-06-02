from __future__ import annotations

import numpy as np


def extract_embeddings(crops: np.ndarray, encoder) -> np.ndarray:
    """Call the encoder to embed a batch of crops and return (N, D) array."""
    return encoder.embed_batch(crops)
