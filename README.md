# TGD-3DGS: Target-Guided Densification for Small Targets in Large-Scale 3D Gaussian Splatting

Official PyTorch / `gsplat` implementation of **"大场景三维高斯溅射中的小目标退化分析与目标引导致密化"** (*Small-Target Degradation Analysis and Target-Guided Densification in Large-Scale 3D Gaussian Splatting*).

**Authors:** Chen Wu<sup>1</sup>, Lin Wu<sup>1*</sup>, Zhibo Rao<sup>2</sup>, Zilong Guo<sup>1</sup>, Bo Jiang<sup>1</sup>  
<sup>1</sup> Jiangxi Flight University, Nanchang, Jiangxi, China  
<sup>2</sup> Nanchang Hangkong University, Nanchang, Jiangxi, China (`raoxi36@foxmail.com`)  
<sup>*</sup> Corresponding Author: Lin Wu

---

## Overview

When reconstructing large-scale scenes with 3D Gaussian Splatting (3DGS) under a capped exported primitive budget (e.g., 3.0M Gaussians), small targets occupying a tiny screen area (typically 0.38%–1.45% of image pixels) often suffer from blurred boundaries, local holes, and background color bleeding.

**Target-Guided Densification (TGD)** introduces a lightweight, single-model densification criterion adjustment:
1. Requires only a 3D target center $\mathbf{h} \in \mathbb{R}^3$ (no per-frame 2D masks).
2. Computes smooth Gaussian-kernel spatial weights from the horizontal projection distance $d_i$ between each Gaussian center and $\mathbf{h}$.
3. Applies global-mean normalization ($s_i = N\tilde{s}_i / \sum_j \tilde{s}_j$) so the average weight across all primitives remains $1$ at every densification step.
4. Scales the normalized densification criterion to $s_i \cdot q_i > 1$ while keeping the photometric loss, rasterization pipeline, and exported `.ply` format completely unchanged.

---

## Environment

- Python 3.9+
- PyTorch 2.4.1+cu124
- `gsplat==1.5.3`
- See `requirements.txt` for full dependencies.

```bash
pip install -r requirements.txt
```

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
- **Default Configuration** ($s_0 = 3.0, r_s = 8.0$):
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
- **Compact-Boosted Configuration** ($s_0 = 5.0, r_s = 4.0$): set `--salience_strength 5.0 --salience_radius_m 4.0`.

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
├── requirements.txt
├── LICENSE
└── README.md
```

---

## Acknowledgements

This work was supported by the Natural Science Foundation of Jiangxi Province (Grant No. 20263BAC280001).

## License

MIT License. See `LICENSE` for details.
