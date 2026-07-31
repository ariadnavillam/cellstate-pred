# Installation

## Requirements

- Python 3.11+
- Dependencies as specified in `pyproject.toml`

## Install from Source

To install cellstate-pred from source:

```bash
git clone https://github.com/ariadnavillam/cellstate-pred.git
cd cellstate-pred
uv sync
```

## OpenPhenom Model Installation

The OpenPhenom MAE model weights need to be downloaded separately:

```bash
git clone https://huggingface.co/recursionpharma/OpenPhenom ./model
mv ./model/model.safetensors ./model/model.pt
uv add ./model
```

Verify the model is correctly installed:

```bash
uv run python -c "from OpenPhenom.huggingface_mae import MAEModel; m = MAEModel.from_pretrained('./model', filename='model.pt'); print('ready')"
```

## Development Installation

For development, install with the development dependencies:

```bash
git clone https://github.com/ariadnavillam/cellstate-pred.git
cd cellstate-pred
uv sync --all-extras
```

## Core Dependencies

The package uses modern Python dependency management with `uv` and includes:

- **cellpose**: Deep learning cell segmentation
- **OpenPhenom**: MAE model pretrained on microscopy images
- **transformers**: Hugging Face model integration
- **torch**: PyTorch for GPU acceleration
- **anndata**: Annotated data containers for single-cell data
- **scanpy**: Single-cell analysis toolkit
- **scikit-image**: Image processing utilities
- **scikit-learn**: Machine learning utilities (e.g., StandardScaler)
- **numpy / scipy**: Numerical and scientific computing
- **pandas**: Data manipulation
- **matplotlib / seaborn**: Plotting and visualization
- **tifffile**: TIFF image loading
- **pyarrow**: Parquet/Arrow support for AnnData
