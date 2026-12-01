# Lymph Node Histopathology Pipeline

Research software for analyzing hematoxylin-DAB (HDAB) stained lymph-node whole-slide images (WSIs), from preprocessing and feature extraction to tile- and slide-level prediction.

[Project page](https://ch1l1.github.io/lymph-nodes-detection/) · [Source code](https://github.com/Ch1L1/lymph-nodes-detection)

> **Research use only.** This project is not a medical device and is not intended for clinical diagnosis or treatment. No patient data, WSIs, trained model weights, or prediction results are included in this repository.

## Pipeline

1. **Preprocessing** — Generate tissue and brownish masks, run image-quality checks, and tile WSIs.
2. **Feature extraction** — Extract tile embeddings with supported foundation models: Virchow2, Prov-GigaPath, and UNI2.
3. **Tile classification** — Train and evaluate an MLP on tile embeddings.
4. **Slide classification** — Train and evaluate multiple-instance learning (MIL) models, including MaxPooling, ABMIL, TransMIL, and CLAM.
5. **Visualization** — Generate spatial prediction/attention heatmaps and assemble reports.

Hydra configuration files are in [`configs/`](configs/). Core implementations are in [`preprocessing/`](preprocessing/), [`lymph_nodes/`](lymph_nodes/), and [`postprocessing/`](postprocessing/). The [`scripts/`](scripts/) directory contains job-submission examples for the original institutional compute environment.

## Environment and access requirements

- Python **3.12 or 3.13** and [uv](https://docs.astral.sh/uv/).
- Several project dependencies are hosted in private or institution-managed Git repositories. Access to those dependencies is required to install and run the complete pipeline.
- The provided job scripts use the RationAI Kubernetes job environment and secure institutional storage. They are templates for that environment, not standalone local launchers.
- Processing requires authorized access to the relevant slide data, storage, and experiment-tracking services. Data and credentials are intentionally not included.
- Downloading some foundation models requires Hugging Face access approval and a token. Set `HF_TOKEN` in your environment; never commit tokens or credentials.

This repository does not provide a public sample dataset or a self-contained, out-of-the-box reproduction environment. Model access, dependency availability, compute hardware, and dataset permissions are separate requirements.

## Installation

With the required dependency access configured, install the locked environment:

```bash
uv sync --frozen
```

The Hydra entry points are organized by pipeline stage. For example, preprocessing modules can be launched with a dataset configuration, and the model entry point uses a training configuration:

```bash
uv run -m preprocessing.tissue_masks +data=slide/<dataset-config>
uv run -m lymph_nodes --config-name=train_mil
```

These are command patterns, not ready-to-run recipes: supply valid dataset, model, checkpoint, and service settings for your authorized environment. Review and adapt the configuration files before running jobs. For cluster submission, update the placeholders and environment-specific settings in the relevant files under [`scripts/`](scripts/).

## Repository layout

| Path | Purpose |
| --- | --- |
| [`configs/`](configs/) | Hydra configurations for preprocessing, training, evaluation, prediction, and reporting |
| [`preprocessing/`](preprocessing/) | WSI masks, quality control, tiling, and embedding extraction |
| [`lymph_nodes/`](lymph_nodes/) | Datasets, models, training, evaluation, and prediction |
| [`postprocessing/`](postprocessing/) | Prediction and attention heatmap generation |
| [`scripts/`](scripts/) | Institutional Kubernetes job-submission examples |

## Data, models, and responsible use

Use only data you are authorized to access and process. Do not add WSIs, patient information, credentials, private configuration values, checkpoints, or generated artifacts to a public repository. Respect the separate access terms and licenses of external dependencies and pretrained models.

Predictions and visualizations are research outputs and require appropriate expert review. They must not be used as the sole basis for clinical decisions.

## Authors and license

Authors: Jakub Pekár and Tomáš Homola.

This project is distributed under the license in [`LICENSE`](LICENSE). That license applies to this repository; third-party dependencies, pretrained models, and datasets may have separate terms.
