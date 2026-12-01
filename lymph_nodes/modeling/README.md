# Model components

This package contains the model components used by the training and inference workflows.

- `aggregators.py` implements the supported multiple-instance learning aggregators.
- `patch_mlp.py` and `mil.py` define the tile-level and slide-level models.

Model parameters and training settings are configured through the Hydra files in [`../../configs/`](../../configs/).
