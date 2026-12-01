# Data module

This package contains the Lightning data module and dataset implementations used by the training and inference workflows.

- `data_module.py` coordinates dataset setup and data loaders.
- `datasets/` contains tile, tile-embedding, and subset dataset implementations.

Dataset paths and labels are supplied through Hydra configurations; slide data is not included in this repository.
