# Introduction

**cellstate-pred** is a Python package designed for segmenting cells from microscopy images and extracting morphological features using pretrained deep learning models.

## Overview

This package provides tools for:

- **Cell Segmentation**: Automated segmentation of cells from multi-channel microscopy images using [Cellpose](https://github.com/MouseLand/cellpose), a state-of-the-art deep learning based segmentation algorithm
- **Feature Extraction**: Extract morphological embeddings from segmented cells using pretrained models including [OpenPhenom](https://github.com/recursionpharma/OpenPhenom) and Hugging Face vision transformers
- **Analysis Pipeline**: End-to-end workflow from raw images to AnnData objects ready for downstream analysis with [scanpy](https://scanpy.readthedocs.io/)

## Key Components

### CellImage Class

The central class that orchestrates the entire analysis pipeline for a single field of view:

- **Configuration-driven**: Initialize from a YAML config file specifying channels, segmentation parameters, and encoder settings
- **Image loading**: Multi-channel TIFF loading with channel schema resolution and illumination correction
- **Segmentation**: Cellpose-based cell detection with configurable parameters
- **Feature extraction**: Crop cells and extract embeddings with the chosen encoder
- **AnnData conversion**: Export results as AnnData objects with cell metadata and embeddings

### Cell Segmentation

The `segmentation` module provides:

- **CellposeSegmenter**: Wraps the Cellpose deep learning model for cytoplasm/nucleus segmentation
- **SegmentationResult**: Dataclass holding masks, bounding boxes, centroids, and object IDs — with `.save()` and `.load()` methods for persistence

### Encoder Models

The `models` module supports multiple feature extraction backends:

- **OpenPhenomEncoder**: Uses the OpenPhenom MAE (Masked Autoencoder) model pretrained on microscopy images — returns 256-dim embeddings
- **HFPipelineEncoder**: Generic Hugging Face image-feature-extraction pipeline — supports any vision transformer available via `transformers`
- **CellposeEncoder**: Uses the Cellpose model's internal features as cell embeddings

### IO and Preprocessing

- **Channel Schema**: Map named channel roles (e.g. "nuclei", "brightfield") to raw channel filenames with configurable encoder ordering and missing-policy handling
- **Image Readers**: Collect, normalize, and stack multi-channel TIFF images with illumination correction
- **Cell Cropper**: Extract per-cell bounding-box crops at original resolution for visualization, or resized crops for model input

### Plotting Utilities

The `plotting` module provides ready-to-use visualization functions:

- `plot_cell_segmentation()`: Overlay segmentation mask on a channel image
- `plot_cells()`: Gallery of individual cell crops with multi-channel overlay
- `plot_cell_grid()`: Raw crop grid rendering
- `plot_mask_overlay()`: Generic mask-on-background overlay

## Use Cases

This package is particularly useful for:

- High-throughput screening of drug compounds
- Cell morphology analysis and phenotypic profiling
- Generating embeddings for downstream clustering and visualization
- Building reproducible image analysis pipelines with YAML configuration
