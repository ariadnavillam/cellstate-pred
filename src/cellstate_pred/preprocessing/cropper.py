from __future__ import annotations

import numpy as np
from skimage import measure, transform


def crop_cells(
    image_stack: np.ndarray,
    masks: np.ndarray,
    target_size: int = 256,
) -> np.ndarray:
    """Crop each labeled object from `masks` out of `image_stack`.

    Parameters
    ----------
    image_stack:
            Array with shape (C, H, W).
    masks:
            Labeled mask with shape (H, W).
    target_size:
            Square resize target for each crop.

    Returns
    -------
    np.ndarray
            Array with shape (N, C, target_size, target_size) and dtype uint8.
    """
    props = measure.regionprops(masks)
    crops = []
    for prop in props:
        min_row, min_col, max_row, max_col = prop.bbox
        crop = image_stack[:, min_row:max_row, min_col:max_col]
        crop_resized = transform.resize(
            crop,
            (crop.shape[0], target_size, target_size),
            preserve_range=True,
            anti_aliasing=True,
        )
        crop_uint8 = (np.clip(crop_resized, 0, 1) * 255).astype(np.uint8)
        crops.append(crop_uint8)

    if not crops:
        return np.empty(
            (0, image_stack.shape[0], target_size, target_size), dtype=np.uint8
        )

    return np.stack(crops, axis=0)


def extract_cell_crops(
    masks: np.ndarray,
    image_stack: np.ndarray,
    channel_indices: list[int] | None = None,
) -> list[list[np.ndarray]]:
    """Extract per-cell crops from specified channels at original resolution.

    Uses ``skimage.measure.regionprops`` with ``intensity_image`` so each
    cell's crop keeps the original resolution of its bounding box — no
    resizing or quantisation is applied.  This mirrors the per-channel
    ``regionprops`` pattern from the working script.

    Parameters
    ----------
    masks:
        (H, W) int label image.
    image_stack:
        (C, H, W) float32 array of processed per-channel images.
    channel_indices:
        0-based indices of channels to extract from.  If ``None``, all
        channels are used.

    Returns
    -------
    list[list[np.ndarray]]
        Outer list length = *N* (cell count).  Each inner list has length
        ``len(channel_indices)`` and contains 2-D arrays ``(H_crop, W_crop)``
        at the original bounding-box resolution.
    """
    if channel_indices is None:
        channel_indices = list(range(image_stack.shape[0]))

    # regionprops per channel (same pattern as the working script)
    props_per_channel = [
        measure.regionprops(masks, intensity_image=image_stack[ch])
        for ch in channel_indices
    ]

    n_cells = len(props_per_channel[0]) if props_per_channel else 0
    cell_crops: list[list[np.ndarray]] = []
    for cell_idx in range(n_cells):
        cell_crops.append(
            [ch_props[cell_idx].image_intensity for ch_props in props_per_channel]
        )

    return cell_crops
