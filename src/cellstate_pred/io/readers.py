from __future__ import annotations

import re
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
import skimage.io
from skimage import filters

from .channels import ChannelSchema


def _first_available_shape(mapping: Dict[str, Path]) -> tuple[int, int]:
    any_path = next(iter(mapping.values()))
    any_img = skimage.io.imread(any_path).astype(np.float32)
    return any_img.shape


def collect_channel_records(images_dir: Path) -> pd.DataFrame:
    """Collect image paths and parse plate coordinates from filenames.

    This mirrors the logic in the earlier script but returns a DataFrame.
    Expected filename pattern: r(?P<row>\d+)c(?P<column>\d+)f(?P<frame>\d+)p\d+-(?P<channel>ch\d+)t\d+\.tiff
    """
    image_paths = sorted(images_dir.glob("**/*.tiff"))
    records: List[dict] = []

    for image_path in image_paths:
        match = re.search(
            r"r(?P<row>\d+)c(?P<column>\d+)f(?P<frame>\d+)p\d+-(?P<channel>ch\d+)t\d+\.tiff$",
            image_path.name,
        )
        if match is None:
            continue

        records.append(
            {
                "row": int(match.group("row")),
                "column": int(match.group("column")),
                "frame": int(match.group("frame")),
                "channel": match.group("channel"),
                "path": image_path,
            }
        )

    if not records:
        raise ValueError(
            f"No TIFF images matched the expected naming pattern in {images_dir}"
        )

    df_long = (
        pd.DataFrame(records)
        .sort_values(["row", "column", "frame", "channel"])
        .reset_index(drop=True)
    )
    df_long["image_id"] = (
        df_long["row"].astype(str).str.zfill(2)
        + df_long["column"].astype(str).str.zfill(2)
        + df_long["frame"].astype(str).str.zfill(2)
    )
    return df_long


def get_image_pair(df_long: pd.DataFrame, image_id: str) -> Dict[str, Path]:
    """Return the channel-to-path mapping for one image ID."""
    image_df = df_long.query("image_id == @image_id")[["channel", "path"]]
    if image_df.empty:
        raise ValueError(f"Image ID {image_id} was not found")
    return image_df.set_index("channel")["path"].to_dict()


def norm_stretch(
    path: Path,
    illumination_correction: bool = True,
    illumination_sigma: float = 60.0,
    invert: bool = False,
) -> np.ndarray:
    """Load an image, optionally correct illumination, and scale it to [0, 1]."""
    img = skimage.io.imread(path).astype(np.float32)
    if illumination_correction:
        background = filters.gaussian(img, sigma=illumination_sigma, preserve_range=True)
        img = img - background
        img = img - img.min()

    p2, p98 = np.percentile(img, (2, 98))
    img = np.clip((img - p2) / (p98 - p2 + 1e-5), 0, 1)
    if invert:
        img = 1.0 - img
    return img


def load_image_stack(
    images_dir: Path,
    image_id: str,
    schema: ChannelSchema | None = None,
    n_channels: int | None = None,
    invert_map: Dict[str, bool] | None = None,
) -> np.ndarray:
    """Load the image channels for a single image_id and return (C, H, W) float32 in [0,1].

    - When `schema` is provided it controls which raw channels are stacked and in what order.
    - When `schema` is omitted, the first `n_channels` available raw channels are loaded.
    - `invert_map` optionally maps raw channel names to a boolean 'invert' flag.
    """
    df_long = collect_channel_records(images_dir)
    mapping = get_image_pair(df_long, image_id)

    if schema is not None:
        raw_channels = schema.resolve_channels()
    else:
        raw_channels = sorted(mapping.keys())
        if n_channels is not None:
            raw_channels = raw_channels[:n_channels]

    imgs = []
    for ch in raw_channels:
        if ch in mapping:
            invert = False
            if invert_map and ch in invert_map:
                invert = invert_map[ch]
            imgs.append(
                norm_stretch(
                    mapping[ch],
                    illumination_correction=True,
                    illumination_sigma=60.0,
                    invert=invert,
                )
            )
        else:
            if schema is None:
                continue
            # missing channel -- zero fill according to policy
            # we create an array of zeros matching the first available image shape
            if imgs:
                h, w = imgs[0].shape
            else:
                h, w = _first_available_shape(mapping)
            imgs.append(np.zeros((h, w), dtype=np.float32))

    stack = np.stack(imgs, axis=0).astype(np.float32)
    return stack
