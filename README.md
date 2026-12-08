# TGD-3DGS: Target-Guided Densification for Small Targets in Large-Scale 3D Gaussian Splatting

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Python 3.9+](https://img.shields.io/badge/python-3.9%2B-blue.svg)](https://www.python.org/)
[![PyTorch 2.4.1](https://img.shields.io/badge/PyTorch-2.4.1%2Bcu124-ee4c2c.svg)](https://pytorch.org/)
[![gsplat 1.5.3](https://img.shields.io/badge/gsplat-1.5.3-4b8bbe.svg)](https://github.com/nerfstudio-project/gsplat)

Official PyTorch / `gsplat` implementation of **"Small-Target Degradation Analysis and Target-Guided Densification in Large-Scale 3D Gaussian Splatting"** (大场景三维高斯溅射中的小目标退化分析与目标引导致密化).

**Authors:** Chen Wu<sup>1</sup>, Lin Wu<sup>1\*</sup>, Zhibo Rao<sup>2</sup>, Zilong Guo<sup>1</sup>, Bo Jiang<sup>1</sup>
<sup>1</sup> Jiangxi Flight University, Nanchang, Jiangxi, China
<sup>2</sup> Nanchang Hangkong University, Nanchang, Jiangxi, China
<sup>\*</sup> Corresponding Author: Lin Wu

![Teaser](docs/figures/teaser.jpg)

*Under a fixed 3.0M-primitive export budget, standard 3DGS loses small targets to blurred boundaries, local holes, and background color bleeding (red boxes), while TGD restores them with the same export format and the same number of Gaussians (cyan boxes).*

---

## Overview

When reconstructing large-scale scenes with 3D Gaussian Splatting (3DGS) under a capped exported primitive budget (e.g., 3.0M Gaussians), small targets occupying a tiny screen area (typically 0.38%–1.45% of image pixels) often suffer from blurred boundaries, local holes, and background color bleeding.

**Target-Guided Densification (TGD)** introduces a lightweight, single-model densification criterion adjustment:

1. Requires only a 3D target center $\mathbf{h} \in \mathbb{R}^3$ (no per-frame 2D masks).
2. Computes smooth Gaussian-kernel spatial weights from the horizontal projection distance $d_i$ between each Gaussian center and $\mathbf{h}$.
3. Applies global-mean normalization ($s_i = N\tilde{s}_i / \sum_j \tilde{s}_j$) so the average weight across all primitives remains $1$ at every densification step.
4. Scales the normalized densification criterion to $s_i \cdot q_i > 1$ while keeping the photometric loss, rasterization pipeline, and exported `.ply` format completely unchanged.

![Framework](docs/figures/framework.jpg)

*Left: the standard 3DGS densification bottleneck for small targets versus the TGD criterion. Right: the normalized spatial weight curve for the default configuration ($s_0 = 3.0$, $r_s = 8.0$).*

---

## Environment

- Python 3.9+
- PyTorch 2.4.1+cu124
- `gsplat==1.5.3`
- See `requirements.txt` for full dependencies.

```bash
pip install -r requirements.txt
```

A CUDA-capable GPU is required (`gsplat` rasterization). Training and export use a single GPU; no multi-GPU launcher is needed.

---

## Data Preparation

Each scene is a single directory in COLMAP **text** format:

```text
/path/to/scene/
├── images/                 # undistorted images referenced by images.txt
├── sparse/0/
│   ├── cameras.txt
│   ├── images.txt
│   └── points3D.txt
└── images_raw/             # optional: original DJI images carrying XMP flight altitude
```

- `--data_dir` points at `/path/to/scene`; the loader looks for `sparse/0/` (falling back to `sparse/`).
- `--factor` downsamples images and scales the intrinsics accordingly (e.g., `4` = quarter resolution).
- `images_raw/` is only read by `train_tgd.py` / `train_roi_grow.py` when altitude-based metric scaling is enabled; it can be omitted otherwise.

The paper reports four scenes (`stump`, `rubble`, `counter`, `bonsai`) at `--factor 4`, three random seeds each. A scene exported from a Litchi (荔枝) flight-planning mission already has this layout, so no extra COLMAP conversion step is needed.

---

## Quick Start

All scale and radius parameters (`--salience_radius_m`, `--r_unit`) are defined in **normalized scene units** after camera similarity normalization and PCA principal-axis alignment.

### 1. Train Standard 3DGS Baseline (`DefaultStrategy`, 3.0M Export Cap)

```bash
python mini_train.py \
  --data_dir /path/to/scene \
  --factor 4 \
  --max_steps 30000 \
  --sh_degree 2 \
  --refine_stop 12000 \
  --max_gaussians 3000000 \
  --seed 0 \
  --out results/baseline_s0
```

### 2. Target Coordinate Localization (COLMAP Text Model)

```bash
python locate_target_generic.py \
  --sparse /path/to/scene/sparse/0 \
  --image <reference_train_image_name> \
  --uv <u_px>,<v_px> \
  --out results/target_h3.json
```

### 3. Train TGD

- **Default Configuration** ($s_0 = 3.0$, $r_s = 8.0$):

```bash
python train_tgd.py \
  --data_dir /path/to/scene \
  --factor 4 \
  --max_steps 30000 \
  --sh_degree 2 \
  --refine_stop 12000 \
  --max_gaussians 3000000 \
  --salience_strength 3.0 \
  --salience_radius_m 8.0 \
  --seed 0 \
  --out results/tgd_default_s0
```

- **Compact-Boosted Configuration** ($s_0 = 5.0$, $r_s = 4.0$): set `--salience_strength 5.0 --salience_radius_m 4.0`.

### 4. Strict-Protocol Evaluation (Full-Image + Geometric-In-Frame ROI Metrics)

```bash
python eval_roi_strict.py \
  --data_dir /path/to/scene \
  --ply results/tgd_default_s0/mini_trained.ply \
  --factor 4 \
  --h3 x,y,z \
  --r_unit 0.06 \
  --tag tgd_s0 \
  --out results/eval_tgd_s0.json
```

### 5. Ablations

- **Hard-Domain Local Amplification (`ROI-Grow`)**:

```bash
python train_roi_grow.py --data_dir /path/to/scene --factor 4 --max_steps 30000 --max_gaussians 3000000 --seed 0 --out results/roi_grow_s0
```

- **Fixed-Topology Deficit Recovery**:

```bash
python make_deficit.py --ply results/baseline_s0/mini_trained.ply --h3 x,y,z --r_unit 0.06 --frac 0.9 --out results/deficit_90.ply
python train_freeze.py --data_dir /path/to/scene --resume_ply results/deficit_90.ply --steps 5000 --loss_mode roi --h3 x,y,z --r_unit 0.06 --out results/freeze_roi_s0
```

---

## Results

Strict-protocol evaluation with a 3.0M-primitive export budget (`--factor 4`), averaged over 3 random seeds. **ROI-PSNR is measured only inside the circular target window with the target always in frame**, so it isolates small-target quality instead of being averaged away by the full-image background.

| Scene | 3DGS ROI-PSNR | TGD ROI-PSNR | ΔROI | ΔFULL | ROI-PSNR wins | ROI Gaussians |
|---|---|---|---|---|---|---|
| stump | 22.62 | 24.77 | **+2.15** | +1.00 | 27/27 | 2.41–2.59× |
| rubble | 25.02 | 26.55 | **+1.53** | +0.18 | 42/57 | 1.93–2.31× |
| counter | 23.68 | 24.17 | **+0.49** | −0.07 | 42/48 | 1.55–2.21× |
| bonsai | 29.27 | 29.64 | **+0.37** | −0.03 | 66/90 | 2.01–2.55× |
| **Mean** | — | — | **+1.14** | — | **177/222 (79.7%)** | 1.55–2.59× |

- ΔROI / ΔFULL are in dB against the matched baseline run; "wins" counts evaluated views where TGD beats the baseline on ROI-PSNR.
- ROI Gaussian count rises 1.55–2.59× **without raising the 3.0M export budget**: primitives are reallocated from the far field to the target, not added on top.
- Full-image quality is essentially preserved (ΔFULL between −0.07 and +1.00 dB); the photometric loss and the exported `.ply` format are untouched.
- The gain is largest on aerial scenes with sparse view coverage (stump: +2.15 dB) and smallest on indoor scenes where the target sits in dense nearby geometry (counter, bonsai).

Raw per-seed numbers (ΔROI, 95% CI, p-value, ROI Gaussian ratio) are in [`docs/data/Fig4_5_Table2_main_4scenes_3seeds.csv`](docs/data/Fig4_5_Table2_main_4scenes_3seeds.csv); the other figure CSVs (criterion curves, external comparison, sensitivity, public-scene ROI gains) are in the same folder.

---

## Repository Structure

```text
TGD-3DGS/
├── mini_train.py              # Standard 3DGS baseline trainer (DefaultStrategy, 3.0M export cap)
├── train_tgd.py               # Main TGD trainer (SalienceStrategy with global-mean normalization)
├── train_roi_grow.py          # Hard-domain local amplification ablation (ROI-Grow)
├── make_deficit.py            # Controlled ROI primitive removal for deficit recovery ablation
├── train_freeze.py            # Fixed-topology fine-tuning ablation (uniform L1 vs. ROI-weighted L1)
├── locate_target_generic.py   # Pixel-to-3D target localization on COLMAP text models
├── eval_roi_strict.py         # Strict-protocol full-image and circular ROI evaluation
├── ply_utils.py               # Binary PLY splat loader and single-view renderer
├── h3_util.py                 # Vertical-axis inference and metric scale helpers
├── read_altitude.py           # Optional DJI XMP flight altitude reader
├── ref/
│   └── normalize.py           # Camera similarity & PCA principal-axis normalization
├── docs/figures/              # Teaser and framework figures used in this README
├── docs/data/                 # Per-seed result CSVs behind the tables and figures
├── requirements.txt
├── LICENSE
└── README.md
```

---

## Citation

If you find this code useful in your research, please cite:

```bibtex
@misc{wu2026tgd3dgs,
  title  = {Small-Target Degradation Analysis and Target-Guided Densification
            in Large-Scale 3D Gaussian Splatting},
  author = {Wu, Chen and Wu, Lin and Rao, Zhibo and Guo, Zilong and Jiang, Bo},
  year   = {2026},
  note   = {Manuscript},
  url    = {https://github.com/chen-wu-129/TGD-3DGS}
}
```

The BibTeX entry will be updated with the final venue and DOI once the manuscript is accepted. See `CITATION.cff` for the machine-readable version.

---

## Acknowledgements

This work was supported by the Natural Science Foundation of Jiangxi Province (Grant No. 20263BAC280001).

This implementation builds on [3D Gaussian Splatting](https://github.com/graphdeco-inria/gaussian-splatting) and [gsplat](https://github.com/nerfstudio-project/gsplat).

## License

MIT License. See `LICENSE` for details.