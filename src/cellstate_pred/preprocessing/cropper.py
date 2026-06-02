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
