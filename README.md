# cellstate-pred

A Python package for cell segmentation from drug assays and inference with pretrained deep learning models.

## Overview

`cellstate-pred` is designed to analyze microscopy images from drug screening assays by automatically segmenting individual cells and extracting morphological features using pretrained deep learning models. The package provides tools for:

- **Cell Segmentation**: Automated segmentation of cells from microscopy images using advanced image processing techniques
- **Feature Extraction**: Extraction of morphological features from segmented cells using pretrained deep learning models
- **Drug Assay Analysis**: Specialized workflows for analyzing cellular responses in drug screening experiments

## Key Features

- Support for processing of microscopy images
- Cell segmentation using Cellpose
- Integration with Hugging Face transformers for feature extraction
- Batch processing capabilities for high-throughput analysis
- Integration of microscopy images

## Installation

### Requirements

- Python 3.11+
- Dependencies as specified in `pyproject.toml`


### Install from source

```bash
git clone https://github.com/ariadnavillam/cellstate-pred.git
cd cellstate-pred
uv sync
```
### MAE OpenPhenom install

```bash
git clone https://huggingface.co/recursionpharma/OpenPhenom ./model
mv ./model/model.safetensors ./model/model.pt
uv add ./model
```

Test installation

```bash
uv run python -c "from OpenPhenom.huggingface_mae import MAEModel;m = MAEModel.from_pretrained('./model', filename='model.pt');print('ready')"
```

## Quick Start

```python
from cellstate_pred import CellImage, plot_cells, plot_cell_segmentation

cell_image = CellImage.from_config(
        "../configs/config.yaml",
        image_id="010101",
        images_dir="your/path/,
    )
segmentation = cell_image.segment()
adata = cell_image.run("openphenom")
```

## Documentation

For detailed usage examples and API documentation, see the notebooks in the `scripts/` directory.

### Building the docs

The documentation is built with [Sphinx](https://www.sphinx-doc.org/) and uses the [PyData Sphinx Theme](https://pydata-sphinx-theme.readthedocs.io/).

```bash
# Install docs dependencies
uv sync --group dev --group docs

# Build HTML docs
cd docs && make html
```

Open the built docs:

```bash
# Serve locally at http://localhost:8000
python -m http.server 8000 -d docs/build/html

# Or open directly in your browser
xdg-open docs/build/html/index.html
```

## Contributing

This repository was created with a [cookiecutter template](https://github.com/rendeirolab/_project_template), version 0.4.1dev.

## License

