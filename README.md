# Wreckognition

Transformer-based damage detection from satellite imagery.

## Overview

Wreckognition focuses on detecting and classifying building damage from satellite imagery using modern deep learning methods. The project builds on the xView2/xBD dataset, which provides paired pre-disaster and post-disaster imagery along with building-level annotations and damage labels.

The main research question is whether transformer-based architectures, especially Swin Transformer variants, outperform more traditional CNN-based approaches for building damage assessment.

Even small gains in performance can matter in practice because better automated damage assessment can support faster disaster response and recovery.

## Problem Statement

Given satellite imagery captured before and after a disaster, we want to:

- localize buildings in the scene
- classify building damage severity into:
  - no building
  - undamaged
  - minor damage
  - major damage
  - destroyed

This is a dense prediction and classification problem with both spatial and semantic complexity.

## Approach

The project is structured around a hybrid CNN + transformer workflow centered on the Swin Transformer.

### Model Inputs

- pre-disaster image
- post-disaster image

### Model Outputs

- building segmentation masks for localization
- damage classification for each building

### Why Transformers?

Traditional U-Net-style CNNs are strong baselines, but transformer-based models can capture broader spatial context through attention. That context is useful for:

- understanding structural damage patterns
- capturing neighborhood-level context
- handling large-scale satellite imagery

Standard vision transformers can be expensive because global attention scales quadratically. Swin Transformer addresses this with:

- windowed attention for localized computation
- shifted windows for cross-region information flow
- hierarchical feature maps for multi-scale representation

That makes it a strong fit for dense prediction tasks like building localization and damage estimation.

## Dataset

We use the xView2 dataset, also referred to as xBD. It includes:

- paired pre-disaster and post-disaster satellite images
- building polygons
- damage severity labels

### Dataset Notes

- roughly 51 GB compressed in GeoTIFF form
- distributed as multi-part downloads that need recombination
- spans multiple disaster types and geographies

## Evaluation Metrics

We plan to evaluate model performance using:

- accuracy
- precision
- recall
- F1 score

Comparisons will include:

- transformer-based models
- CNN baselines
- prior xView2 competition results

## Baselines And Related Work

### xView2 Competition

Top 2019 solutions were largely CNN-based, especially U-Net-style architectures. They performed strongly, but they were more limited in their ability to model broader global context.

### Recent Work

Relevant directions include:

- Vision Transformer (ViT)-based approaches
- hybrid CNN + attention models
- Swin Transformer variants for segmentation
- recent transformer-based xBD work

## Repository Structure

```text
wreckognition/
├── configs/            # dataset and experiment configs
├── data/               # local xBD downloads and derived artifacts
├── notebooks/          # exploration and visualization notebooks
├── scripts/            # utility scripts such as dataset download helpers
├── src/
│   ├── datasets/       # dataset loaders and preprocessing
│   ├── evaluation/     # metrics and validation utilities
│   ├── models/         # CNN, Swin Transformer, and hybrid models
│   ├── training/       # training loops and optimization code
│   └── utils/          # shared helpers
└── README.md
```

## Setup

### Requirements

- Python 3.10+
- PyTorch
- torchvision
- numpy
- matplotlib
- optional: `pytorch-fid` if you explore generative evaluation ideas

### Install

If you add a dependency file later, the intended installation flow is:

```bash
pip install -r requirements.txt
```

### Colab Bootstrap

There is also a Colab helper at [scripts/setup_colab.py](scripts/setup_colab.py). Run it from a notebook with `%run` so the environment variables persist in the active kernel:

```python
%run scripts/setup_colab.py \
  --repo your-org/your-repo \
  --project-subdir wreckognition \
  --tier3-drive-path "MyDrive/path/to/tier3"
```

What it does:

- installs `gh` if needed
- clones the repo with `gh repo clone`
- installs project dependencies in a Colab-safe way
- mounts Google Drive
- writes `local.env`
- sets `TIER3_DIR`, `TRAIN_DIR`, and `HOLD_DIR`

## Data Download

Use the config-driven downloader in [scripts/xbd_download_from_config.py](scripts/xbd_download_from_config.py).

1. Copy [configs/xbd_links.example.json](configs/xbd_links.example.json) and replace the placeholders with fresh signed xBD datapart links.
2. Run the downloader from the repository root:

```bash
python3 scripts/xbd_download_from_config.py \
  --config configs/xbd_links.example.json \
  --dest ./data/raw \
  --extract
```

Useful flags:

- `--skip-merge`
- `--skip-verify`
- `--force-remerge`
- `--jobs 6`

## Goals

- evaluate transformer vs CNN performance on damage classification
- understand how context size affects model quality
- analyze tradeoffs between local and global features
- analyze tradeoffs between compute cost and accuracy
- produce a strong baseline for future disaster-response ML systems

## Team

- Ben Czech
- Lucas Nogueira
- Dan Smith
- Danny Youm

## Impact

This project sits at the intersection of:

- computer vision
- geospatial data
- humanitarian response

Improving automated damage assessment can:

- speed up disaster response
- improve resource allocation
- reduce reliance on manual labeling
