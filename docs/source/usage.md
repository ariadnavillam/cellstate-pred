# Usage Guide

## Configuration

The pipeline is driven by a YAML configuration file. Here is a minimal example:

```yaml
# config.yaml
images_dir: "path/to/your/images"

channels:
  schema:
    brightfield: ch03
    nuclei: ch02
    fluorescence: [ch01]
  encoder_order: [nuclei, brightfield, fluorescence]
  missing_policy: zero_fill

segmentation:
  backend: cellpose
  cellpose_model_type: cyto
  cellpose_diameter: 45
  cellpose_channels: [1, 2]       # 1-based channel indices for segmentation
  cellpose_flow_threshold: 0.4
  cellpose_cellprob_threshold: -2.0
  min_mask_area: 100

encoder:
  type: openphenom
  model_dir: "./model"
  model_filename: "model.pt"
  output_dim: 256
  expected_channels: 2
```

## Basic Workflow

### Loading and Processing a Single Image

```python
from cellstate_pred import CellImage, plot_cells, plot_cell_segmentation

# Initialize from a YAML config
cell_image = CellImage.from_config(
    "config.yaml",
    image_id="[]",            # image identifier (e.g., row-column-frame code)
    images_dir="path/to/images",
)

# Run the full pipeline: load -> segment -> extract features -> AnnData
adata = cell_image.run()

# Or run step by step
cell_image.load()             # Load the multi-channel image stack
cell_image.segment()          # Segment cells with Cellpose
cell_image.extract_features() # Extract embeddings with the encoder
adata = cell_image.to_anndata()  # Convert to AnnData
```

### The AnnData Output

The result is an AnnData object ready for scanpy analysis:

```python
# Access the embedding matrix
print(adata.X.shape)           # (n_cells, embedding_dim)

# Pre-scaled embeddings for visualization
print(adata.obsm["X_embed_scaled"].shape)

# Cell metadata (bounding boxes, centroids)
print(adata.obs.head())

# Pipeline metadata
print(adata.uns["image_id"])
print(adata.uns["encoder"])
print(adata.uns["segmentation"])
```

### Using Different Encoders

```python
# OpenPhenom (default, requires model weights)
cell_image = CellImage.from_config("config.yaml", image_id="[]")
adata = cell_image.run(encoder_name="openphenom")

# Hugging Face image-feature-extraction pipeline
cell_image_hf = CellImage.from_config("config_hf.yaml", image_id="[]")
adata = cell_image_hf.run(encoder_name="hf")

# Cellpose internal features
adata = cell_image.run(encoder_name="cellpose")
```

## Visualization

### Segmentation Overlay

```python
plot_cell_segmentation(
    cell_image,
    channel_index=0,    # 0-based index of channel to use as background
    alpha=0.6,          # Label opacity
    figsize=(8, 8),
)
```

### Cell Gallery

```python
# Plot individual cell crops with multi-channel overlay
plot_cells(
    cell_image,
    channel_indices=[0, 1],           # Which channels to display
    channel_cmaps=("Blues", "Reds"),  # Colormap per channel
    channel_alphas=(1.0, 0.4),        # Opacity per channel
    n_cols=5,
    max_cells=25,
    figsize=(15, 15),
)
```

### Custom Crop Extraction

```python
# Get per-cell crops at original resolution
crops = cell_image.get_cell_crops(channel_indices=[0, 1])

# Each crop is a list of 2D arrays (one per channel)
print(len(crops))          # Number of cells
print(len(crops[0]))       # Number of channels per cell
print(crops[0][0].shape)   # (H, W) of first cell, first channel
```

## Persistence

### Saving and Loading Segmentation Results

```python
# Segment and save
cell_image.segment()
cell_image.segmentation_result.save("my_segmentation.npz")

# Load later
from cellstate_pred.segmentation.base import SegmentationResult
result = SegmentationResult.load("my_segmentation.npz")
print(result.masks.shape)      # (H, W)
print(result.bboxes.shape)     # (N, 4)
```

## Processing Multiple Images

```python
from pathlib import Path
from cellstate_pred import CellImage

config_path = "config.yaml"
images_dir = Path("path/to/images")
results = []

for image_id in ["010101", "010201", "010301"]:
    cell_image = CellImage.from_config(
        config_path,
        image_id=image_id,
        images_dir=images_dir,
    )
    adata = cell_image.run()
    adata.obs["image_id"] = image_id
    results.append(adata)

# Combine results
import anndata as ad
combined = ad.concat(results, join="inner")
```

## Channel Schema

The channel schema maps semantic roles to raw channel names in your TIFF files:

```yaml
channels:
  schema:
    brightfield: ch03
    nuclei: ch02
    fluorescence: [ch01, ch04]  # Multiple raw channels per role
  encoder_order: [nuclei, brightfield, fluorescence]
  missing_policy: zero_fill      # What to do when a channel is missing
```

The `encoder_order` determines the stacking order of channels passed to the encoder.
If a channel listed in `encoder_order` is missing from the image directory, the
`missing_policy` controls behavior: `"zero_fill"` inserts a blank array, `"skip"`
omits that channel.
