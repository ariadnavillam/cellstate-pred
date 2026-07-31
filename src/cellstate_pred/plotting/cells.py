"""Visualisation helpers for cell segmentation results.

Mirrors the matplotlib-based plots in ``scripts/working_script.py``.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Sequence

import numpy as np

if TYPE_CHECKING:
    from ..api.pipeline import CellImage


def plot_cell_grid(
    cell_crops: Sequence[Sequence[np.ndarray]],
    channel_cmaps: Sequence[str] = ("Blues", "Reds"),
    channel_alphas: Sequence[float] = (1.0, 0.4),
    n_cols: int = 5,
    max_cells: int | None = None,
    cell_ids: Sequence[int] | None = None,
    figure_title: str = "Cell intensity profiles",
    figsize: tuple[float, float] = (15, 15),
):
    """Plot individual cell crops in a grid with multi-channel overlay.

    Parameters
    ----------
    cell_crops:
        Outer sequence = cells, inner sequence = channels.  Each inner
        element is a 2-D ``(H, W)`` crop at the original bounding-box
        resolution, e.g. as returned by :func:`extract_cell_crops`.
    channel_cmaps:
        Matplotlib colormap name per channel.  Defaults to ``("Blues",
        "Reds")``, matching the brightfield + DAPI overlay from the
        working script.
    channel_alphas:
        Alpha (opacity) per channel for the overlay.
    n_cols:
        Number of columns in the grid.
    max_cells:
        If set, only the first *max_cells* cells are plotted.
    cell_ids:
        Optional list of identifiers used in subplot titles.  Defaults to
        1-based integers.
    figure_title:
        Figure-level title (``suptitle``).
    figsize:
        ``(width, height)`` passed to :func:`matplotlib.pyplot.subplots`.

    Returns
    -------
    matplotlib.figure.Figure
    """
    import matplotlib.pyplot as plt

    n_cells = len(cell_crops)
    if max_cells is not None:
        n_cells = min(n_cells, max_cells)

    if n_cells == 0:
        fig, ax = plt.subplots(figsize=figsize)
        ax.text(0.5, 0.5, "No cells to display", ha="center", va="center")
        ax.axis("off")
        if figure_title:
            fig.suptitle(figure_title)
        fig.tight_layout()
        plt.close(fig)
        return fig

    n_rows = int(np.ceil(n_cells / n_cols))
    fig, axs = plt.subplots(n_rows, n_cols, figsize=figsize)
    axs = axs.flatten() if n_rows * n_cols > 1 else [axs]

    for i in range(n_cells):
        ax = axs[i]
        for ch_idx, channel_data in enumerate(cell_crops[i]):
            cmap = channel_cmaps[ch_idx] if ch_idx < len(channel_cmaps) else "gray"
            alpha = channel_alphas[ch_idx] if ch_idx < len(channel_alphas) else 1.0
            ax.imshow(channel_data, cmap=cmap, alpha=alpha)

        cell_label = str(cell_ids[i]) if cell_ids is not None else str(i + 1)
        ax.set_title(f"Cell {cell_label}")
        ax.axis("off")

    # Hide unused axes
    for j in range(n_cells, len(axs)):
        axs[j].axis("off")

    if figure_title:
        fig.suptitle(figure_title)
    fig.tight_layout()
    plt.close(fig)
    return fig


def plot_mask_overlay(
    mask: np.ndarray,
    background: np.ndarray | None = None,
    alpha: float = 0.6,
    bg_label: int = 0,
    figure_title: str = "Cell segmentation",
    figsize: tuple[float, float] = (8, 8),
):
    """Plot segmentation mask overlaid on a background channel image.

    Uses :func:`skimage.color.label2rgb` to colour each labeled region
    and blend it with the background.

    Parameters
    ----------
    mask:
        ``(H, W)`` int label image.
    background:
        ``(H, W)`` image to use as the background layer.  If ``None``,
        ``label2rgb`` renders without a background.
    alpha:
        Transparency of the label colour overlay (0 = labels invisible,
        1 = labels fully opaque).
    bg_label:
        Label that is treated as background (not coloured).
    figure_title:
        Axes title.
    figsize:
        ``(width, height)`` passed to :func:`matplotlib.pyplot.subplots`.

    Returns
    -------
    matplotlib.figure.Figure
    """
    import matplotlib.pyplot as plt
    from skimage.color import label2rgb

    fig, ax = plt.subplots(figsize=figsize)
    rgb_mask = label2rgb(mask, image=background, alpha=alpha, bg_label=bg_label)
    rgb_mask = np.clip(rgb_mask, 0, 1)
    ax.imshow(rgb_mask)
    ax.set_title(figure_title)
    ax.axis("off")
    fig.tight_layout()
    plt.close(fig)
    return fig


def plot_cells(
    cell_image: CellImage,
    channel_indices: list[int] | None = None,
    channel_cmaps: tuple[str, ...] = ("Blues", "Reds"),
    channel_alphas: tuple[float, ...] = (1.0, 0.4),
    n_cols: int = 5,
    max_cells: int | None = None,
    figure_title: str = "Cell intensity profiles",
    figsize: tuple[float, float] = (15, 15),
):
    """Plot individual cell crops in a grid with multi-channel overlay.

    Convenience wrapper around :func:`get_cell_crops` and
    :func:`plot_cell_grid`.  See those functions for parameter details.

    Returns
    -------
    matplotlib.figure.Figure
    """

    crops = cell_image.get_cell_crops(channel_indices=channel_indices)
    return plot_cell_grid(
        crops,
        channel_cmaps=channel_cmaps,
        channel_alphas=channel_alphas,
        n_cols=n_cols,
        max_cells=max_cells,
        figure_title=figure_title,
        figsize=figsize,
    )


def plot_cell_segmentation(
    cell_image: CellImage,
    channel_index: int = 0,
    alpha: float = 0.6,
    bg_label: int = 0,
    figure_title: str = "Cell segmentation",
    figsize: tuple[float, float] = (8, 8),
):
    """Plot segmentation mask overlaid on a background channel image.

    Convenience wrapper around :func:`plot_mask_overlay`.  See that
    function for parameter details.

    Returns
    -------
    matplotlib.figure.Figure
    """
    background = cell_image.stack[channel_index] if cell_image.stack is not None else None
    return plot_mask_overlay(
        cell_image.segmentation_result.masks,
        background=background,
        alpha=alpha,
        bg_label=bg_label,
        figure_title=figure_title,
        figsize=figsize,
    )
