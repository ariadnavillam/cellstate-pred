"""Top-level re-exports for the refactored `cellstate_pred` package."""

from pathlib import Path

from .api.pipeline import CellImage
from .preprocessing.cropper import extract_cell_crops
from .plotting.cells import (
    plot_cell_grid,
    plot_cell_segmentation,
    plot_cells,
    plot_mask_overlay,
)
from .utils import ProjectPaths

__all__ = [
    "CellImage",
    "ProjectPaths",
    "extract_cell_crops",
    "plot_cell_grid",
    "plot_cell_segmentation",
    "plot_cells",
    "plot_mask_overlay",
]
__version__ = "0.1.0"
