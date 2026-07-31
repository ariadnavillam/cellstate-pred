# cellstate-pred

Welcome to the documentation for **cellstate-pred** — a Python package for cell segmentation from drug assays and feature extraction with pretrained deep learning models.

```{toctree}
:maxdepth: 2
:caption: Getting Started
:hidden:

intro
installation
```

```{toctree}
:maxdepth: 2
:caption: User Guide
:hidden:

usage
example
```

```{toctree}
:maxdepth: 2
:caption: API Reference
:hidden:

api/index
```

## Quick Start

Get started with cellstate-pred in just a few steps:

1. **[Installation](installation.md)** - Install the package and dependencies
2. **[Introduction](intro.md)** - Learn about the package capabilities
3. **[Usage Guide](usage.md)** - See practical examples
4. **[API Reference](api/index.md)** - Complete function documentation

## Key Features

- 🔬 **Cell Segmentation**: Automated cell segmentation using Cellpose deep learning models
- 🧠 **Feature Extraction**: Morphological feature extraction with OpenPhenom MAE and Hugging Face transformers
- 📊 **AnnData Integration**: Results returned as AnnData objects for seamless integration with the scanpy ecosystem
- 🎨 **Visualization**: Built-in plotting utilities for segmentation masks and cell galleries
- ⚡ **Config-Driven**: YAML-based configuration for reproducible analysis pipelines
