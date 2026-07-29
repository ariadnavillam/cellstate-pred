from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import anndata as ad
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from ..config import load_config
from ..embedding.extractor import extract_embeddings
from ..io.channels import ChannelSchema
from ..io.readers import load_image_stack
from ..models.registry import create_encoder
from ..segmentation.registry import create_segmenter
from ..preprocessing.cropper import crop_cells


@dataclass
class CellImage:
    """Container for a single field of view and its derived features.

    The object owns loading, segmentation, feature extraction, and AnnData
    conversion so it can be used directly in downstream analysis code.
    """

    images_dir: Path
    image_id: str
    config: dict[str, Any] = field(default_factory=dict)
    n_channels: int | None = None
    schema: ChannelSchema | None = None
    stack: np.ndarray | None = None
    segmentation_result: Any | None = None
    crops: np.ndarray | None = None
    embeddings: np.ndarray | None = None
    encoder: Any | None = None
    segmenter: Any | None = None

    @classmethod
    def from_config(
        cls,
        path: str | Path,
        image_id: str,
        images_dir: str | Path | None = None,
        n_channels: int | None = None,
    ) -> "CellImage":
        config = load_config(Path(path))
        if images_dir is not None:
            config["images_dir"] = str(images_dir)
        return cls(
            images_dir=Path(config.get("images_dir", ".")),
            image_id=image_id,
            config=config,
            n_channels=n_channels,
        )

    @property
    def channel_schema(self) -> ChannelSchema:
        if self.schema is not None:
            return self.schema
        channels_cfg = self.config.get("channels", {})
        schema_cfg = channels_cfg.get("schema", {})
        encoder_order = channels_cfg.get("encoder_order", list(schema_cfg.keys()))
        self.schema = ChannelSchema(
            schema=schema_cfg,
            encoder_order=encoder_order,
            missing_policy=channels_cfg.get("missing_policy", "zero_fill"),
        )
        return self.schema

    def load(self) -> np.ndarray:
        """Load the image stack for this field of view."""
        self.stack = load_image_stack(
            self.images_dir,
            self.image_id,
            schema=self.channel_schema if self.config.get("channels") else None,
            n_channels=self.n_channels,
        )
        return self.stack

    def segment(self, segmentation_model: str | None = None) -> Any:
        """Segment the loaded image stack using the requested segmenter backend."""
        if self.stack is None:
            self.load()
        seg_cfg = dict(self.config.get("segmentation", {}))
        # Fall back to top-level config keys when no "segmentation" block
        # exists (supports the flat YAML layout from the working script).
        if not seg_cfg:
            for key in (
                "cellpose_model_type",
                "cellpose_diameter",
                "cellpose_gpu",
                "cellpose_channels",
                "cellpose_flow_threshold",
                "cellpose_cellprob_threshold",
                "min_mask_area",
            ):
                if key in self.config:
                    seg_cfg[key] = self.config[key]
        backend = segmentation_model or seg_cfg.get("backend", "cellpose")
        if segmentation_model is not None:
            seg_cfg["backend"] = segmentation_model
        self.segmenter = create_segmenter(backend, seg_cfg)
        self.segmentation_result = self.segmenter.segment(self.stack, self.channel_schema)
        return self.segmentation_result

    def extract_features(self, encoder_name: str | None = None) -> np.ndarray:
        """Crop cells and extract feature embeddings."""
        if self.stack is None:
            self.load()
        if self.segmentation_result is None:
            self.segment()
        model_cfg = dict(self.config.get("encoder", {"type": "openphenom"}))
        encoder_type = encoder_name or model_cfg.get("type", "openphenom")
        if encoder_name is not None:
            model_cfg["type"] = encoder_name
        self.encoder = create_encoder(encoder_type, model_cfg)
        self.crops = crop_cells(
            self.stack,
            self.segmentation_result.masks,
            target_size=self.encoder.expected_input_size[0],
        )
        self.embeddings = extract_embeddings(self.crops, self.encoder)
        return self.embeddings

    def get_cell_crops(
        self,
        channel_indices: list[int] | None = None,
    ) -> list[list[np.ndarray]]:
        """Return per-cell crops at original resolution for visualisation.

        Parameters
        ----------
        channel_indices:
            0-based channel indices to extract.  If ``None``, the
            ``cellpose_channels`` from the segmentation config are used
            (converted from 1-based), falling back to all channels.

        Returns
        -------
        list[list[np.ndarray]]
            Outer list = cells, inner list = channels.  Each inner
            element is a 2-D crop at the original bounding-box resolution.
        """
        if self.stack is None:
            raise RuntimeError("No stack loaded. Call .load() or .segment() first.")
        if self.segmentation_result is None:
            raise RuntimeError("No segmentation. Call .segment() first.")

        if channel_indices is None:
            seg_cfg = self.config.get("segmentation", {})
            if not seg_cfg:
                seg_cfg = self.config
            cellpose_channels = seg_cfg.get("cellpose_channels", [1, 2])
            channel_indices = [i - 1 for i in cellpose_channels]
            n = self.stack.shape[0]
            channel_indices = [i for i in channel_indices if 0 <= i < n]
            if not channel_indices:
                channel_indices = list(range(n))

        from ..preprocessing.cropper import extract_cell_crops

        return extract_cell_crops(
            self.segmentation_result.masks,
            self.stack,
            channel_indices=channel_indices,
        )

    def to_anndata(self) -> ad.AnnData:
        """Return the extracted features and metadata as AnnData."""
        if self.segmentation_result is None:
            self.segment()
        if self.embeddings is None:
            self.extract_features()

        result = self.segmentation_result
        bboxes = result.bboxes
        centroids = result.centroids
        object_ids = result.object_ids

        obs = pd.DataFrame(
            {
                "cell_id": [f"cell_{i:05d}" for i in range(len(object_ids))],
                "object_id": object_ids,
                "bbox_min_row": bboxes[:, 0] if len(bboxes) else [],
                "bbox_min_col": bboxes[:, 1] if len(bboxes) else [],
                "bbox_max_row": bboxes[:, 2] if len(bboxes) else [],
                "bbox_max_col": bboxes[:, 3] if len(bboxes) else [],
                "centroid_row": centroids[:, 0] if len(centroids) else [],
                "centroid_col": centroids[:, 1] if len(centroids) else [],
            }
        ).set_index("cell_id")

        X = np.asarray(self.embeddings)
        if X.ndim == 1:
            X = X[:, None]

        adata = ad.AnnData(X=X, obs=obs)
        adata.obsm["X_embed"] = X
        adata.uns["image_id"] = self.image_id
        adata.uns["encoder"] = {
            "name": getattr(self.encoder, "name", "unknown"),
            "params": getattr(self.encoder, "params", {}),
            "output_dim": getattr(self.encoder, "output_dim", None),
        }
        adata.uns["segmentation"] = {
            "backend": getattr(self.segmentation_result, "backend", "unknown"),
            "params": getattr(self.segmentation_result, "params", {}),
        }
        adata.uns["channel_schema"] = {
            "schema": self.channel_schema.schema,
            "encoder_order": self.channel_schema.encoder_order,
            "missing_policy": self.channel_schema.missing_policy,
        }
        if X.size:
            try:
                adata.obsm["X_embed_scaled"] = StandardScaler().fit_transform(X)
            except Exception:
                adata.obsm["X_embed_scaled"] = X
        else:
            adata.obsm["X_embed_scaled"] = X
        return adata

    def run(
        self, segmentation_model: str | None = None, encoder_name: str | None = None
    ) -> ad.AnnData:
        """Convenience method: load -> segment -> extract -> AnnData."""
        if self.stack is None:
            self.load()
        if self.segmentation_result is None:
            self.segment(segmentation_model=segmentation_model)
        self.extract_features(encoder_name=encoder_name)
        return self.to_anndata()
