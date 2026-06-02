from __future__ import annotations

from typing import Any

from .base import Segmenter


def create_segmenter(name: str, params: dict[str, Any]) -> Segmenter:
    """Create a segmenter by name. For v1, only 'cellpose' is supported.

    This function performs a lazy import so that the package can be imported
    even when optional dependencies (cellpose) are not installed.
    """
    name = name.lower()
    if name == "cellpose":
        from .cellpose import CellposeSegmenter

        return CellposeSegmenter(params)
    raise ValueError(f"Unknown segmenter '{name}'")
