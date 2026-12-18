# TGSR: Degradation-Aware Token Grouping for Lightweight Blind Image Super-Resolution

Official PyTorch implementation of **TGSR**, a lightweight blind image super-resolution method that organizes reconstruction tokens according to learned degradation-conditioned restoration states.

## Contents

- [Method](#method)
- [Installation](#installation)
- [Data preparation](#data-preparation)
- [ImageNet-Test-100](#imagenet-test-100)
- [Inference](#inference)
- [Repository structure](#repository-structure)


## Method

<p align="center">
  <img src="assets/tgsr_framework.png" width="100%" alt="TGSR framework">
</p>

The vector version is available [here](assets/tgsr_framework.pdf).

TGSR follows a **TDE to DAR** pipeline:

1. **Token-wise Degradation Estimator (TDE).** Degradation Descriptor Extraction collects degradation evidence while preserving token correspondence. Adaptive Degradation Aggregation summarizes the descriptors into image-adaptive degradation-conditioned restoration states, and Token-wise State Assignment associates each reconstruction token with these states.
2. **Degradation-Aware Reconstruction (DAR).** The states and assignments estimated once by TDE are shared by all reconstruction blocks, keeping the reconstruction process conditioned on the same degradation representation.
3. **Degradation-Aware Grouped Attention Block (DGAB).** Each block combines Intra-Group Self-Attention, Restoration-State Cross-Attention, and Lightweight Window-based Self-Attention. Tokens are sorted by their most likely state and processed in fixed-size groups with overlapping key/value windows. Group boundaries can span adjacent states. Tokens also query the shared restoration states for global guidance.

The implementation can return the TDE descriptors, assignments, states, and assignment logits for controlled analyses and visualization.

## Installation

Python 3.10 or later and PyTorch 2.0 or later are recommended.

```bash
git clone https://github.com/2cr266/TGSR.git
cd TGSR

conda create -n tgsr python=3.10 -y
conda activate tgsr
pip install -r requirements.txt
```

## Data preparation

The manuscript uses DIV2K and Flickr2K for training. Standard synthetic evaluations use Set5, Set14, BSD100, and Urban100. Real-world evaluation uses RealSR and a fixed 100-image subset of the ImageNet-Test data released with ResShift.

A minimal dataset layout is:

```text
datasets/
├── DIV2K/
│   └── HR/
├── Flickr2K/
│   └── HR/
├── Set5/
│   ├── HR/
│   └── LR/
├── Set14/
├── B100/
├── Urban100/
└── RealSR/
```

The low-resolution inputs for controlled synthetic tests should be generated with the degradation settings reported in the manuscript. Five Set5 image pairs are included for checking the pipeline. Supply the other datasets separately.

## ImageNet-Test-100

Following ResShift, we use its released ImageNet-Test data. Our evaluation subset is selected reproducibly from the 3,000 released HR images as follows:

- sort all HR filenames lexicographically;
- sample 100 indices without replacement with `numpy.random.RandomState(0)`;
- apply no manual or content-based filtering;
- use the same fixed subset for every compared method.

The exact [100-image filename list](data/imagenet_test_100.txt) and the full [selection manifest](data/imagenet_test_100.json) are included. The manifest records the seed, sampling rule, candidate count, and SHA-256 hash of the ordered 3,000-image candidate list.

Reproduce the list directly from the released ZIP archive or an extracted directory:

```bash
python scripts/select_imagenet_test_100.py /path/to/imagenet512.zip
```

The script reads the archive index directly, so extraction is optional. Matching basenames identify the paired HR and LR images.

## Inference

This repository provides model code and sample images. Pretrained checkpoints and a complete training recipe are not included. The following CPU check uses random weights to verify the forward pass only:

```bash
python -c "import torch; from model import TGSR; torch.manual_seed(0); model = TGSR(upscale=4).eval(); sr = model(torch.rand(1,3,32,32)); print(sr.shape)"
```

Expected shape: `torch.Size([1, 3, 128, 128])`. For actual inference, replace the example checkpoint path below with a compatible trained checkpoint for your scale:

```bash
python inference.py \
  --input datasets/Set5/LR/baby_x4.png \
  --output outputs/baby_x4_tgsr.png \
  --checkpoint checkpoints/tgsr_x4.pth.tar \
  --scale 4
```

Use `--device cpu` when CUDA is unavailable. The checkpoint loader accepts a plain state dictionary or dictionaries stored under `state_dict` or `model`.

Use `model(lr, return_vis=True)` for detached TDE visualization tensors. With TDE enabled, `sr, aux = model(lr, return_aux=True)` exposes the kernel and differentiable TDE outputs, including `aux["tde"]["descriptors"]` and `aux["tde"]["assignment_logits"]`. The hard sort and detached kernel block reconstruction-loss gradients to the assignment projections and kernel estimator, respectively. Training those parameters requires additional supervision or a differentiable routing path.

To evaluate a compatible checkpoint with the isotropic blur script, run from the repository root:

```bash
python test/mytest_iso.py --hr datasets/Set5/HR --checkpoint checkpoints/tgsr_x4.pth.tar --scale 4 --device cpu
```

The script crops HR dimensions to multiples of the scale, applies a reflection-padded 21×21 Gaussian (skipped for zero blur), then downsamples with PyTorch antialiased bicubic interpolation and rounds to 8-bit RGB. It reports mean per-image Y-channel PSNR and SSIM after shaving the scale in HR pixels from each edge. The default blur widths are `0 1.2 2.4 3.6`. Use `--sigmas` to select a subset. Exact benchmark replication also requires the original weights and matching degradation settings.

## Repository structure

```text
TGSR/
├── assets/                         # framework figure
├── data/                           # ImageNet-Test-100 list and manifest
├── datasets/                       # sample Set5 images
├── model/
│   ├── TGSR.py                     # TDE, DAR, DGAB, and TGSR
│   └── losses.py                   # degradation contrastive loss
├── scripts/
│   └── select_imagenet_test_100.py
├── test/
│   └── mytest_iso.py               # isotropic blur evaluation
├── utils/
├── inference.py
└── requirements.txt
```


