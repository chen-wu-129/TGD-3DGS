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

*Paper Fig. 9 (compact-boosted configuration, $s_0 = 5.0$, $r_s = 4.0$): under the same 3.0M-primitive export cap, standard 3DGS leaves the target ROI with blurred contours and local holes (red boxes), while TGD restores the stump surface, the valve body, the metal vessel and the dense petal boundaries (cyan boxes). Left column marks the target position; then ground truth, standard 3DGS and TGD.*

---

## Overview

Reconstructing a large scene with 3D Gaussian Splatting (3DGS) under a capped exported primitive budget (3.0M Gaussians here) degrades small targets: regions occupying only 0.38%–1.45% of the image pixels show blurred contours, local holes and background color bleeding, while full-image metrics stay high.

Because the photometric loss is averaged over all pixels, a target covering 0.6% of the frame contributes little to it, and the primitives covering it accumulate screen gradients more slowly than the large background. In a `stump` probe run, the fraction of large-scale primitives crossing the densification threshold was **5.58% inside the target ROI vs. 7.05% over the whole window in the background group**, and after the 3.0M opacity truncation only **1,407 of the 4,735** ROI primitives survived (29.7% retention).

**Target-Guided Densification (TGD)** changes only the densification criterion:

1. Input is a single 3D target anchor $\mathbf{h} \in \mathbb{R}^3$ — no per-frame 2D masks, no extra model, no changed loss.
2. An unnormalized spatial weight $\tilde{s}_i$ follows a smooth Gaussian kernel over the horizontal projection distance $d_i$ between each Gaussian center and $\mathbf{h}$.
3. Weights are normalized to a global mean of 1 ($s_i = N\tilde{s}_i / \sum_j \tilde{s}_j$) at every densification step.
4. The criterion becomes $s_i \cdot q_i > 1$, so ROI primitives reach the trigger at lower screen gradient while the rasterization pipeline and the exported `.ply` format stay untouched.

![Framework](docs/figures/framework.jpg)

*Paper Fig. 2: the standard 3DGS densification bottleneck for small targets versus the TGD criterion (left), and the normalized spatial weight curve for the default configuration $s_0 = 3.0$, $r_s = 8.0$ (right).*

---

## Environment

- Python 3.9+, PyTorch 2.4.1+cu124, `gsplat==1.5.3`
- All reported experiments were run on a single **RTX 4070 12GB**, one process at a time

```bash
pip install -r requirements.txt
```

---

## Data Preparation

Each scene is one directory in COLMAP **text** format:

```text
/path/to/scene/
├── images/                 # undistorted images referenced by images.txt
├── sparse/0/
│   ├── cameras.txt
│   ├── images.txt
│   └── points3D.txt
└── images_raw/             # optional: original images carrying XMP flight altitude
```

- `--data_dir` points at `/path/to/scene`; the loader reads `sparse/0/` (falling back to `sparse/`).
- `--factor` downsamples the images and scales the intrinsics (the paper uses `4` throughout).
- `images_raw/` is only read to fit the metric scale from DJI XMP altitude. Public datasets ship no XMP: the scripts detect that and fall back to `h3_util.estimate_h3_public` (vertical axis from camera up-vectors, ground height from the local point-cloud peak), so nothing has to be hand-tuned.
- Scene-specific view subsets (e.g. the 186 Mill 19 views where the target is visible) go in a text file, one file name per line, passed as `--views_file` to training and evaluation. It is applied before `--max_images` subsampling, so both sides get the same list.
- The target anchor of each scene lives in `targets/<scene>.json`; see [`targets/README.md`](targets/README.md).

**Scenes used in the paper**

| Scene | Dataset | Setting |
|---|---|---|
| `stump` | Mip-NeRF 360 | factor 4, 125 views |
| `counter` | Mip-NeRF 360 | factor 4, 240 views |
| `bonsai` | Mip-NeRF 360 | factor 4, 292 views |
| `rubble` | Mill 19 (Mega-NeRF) | factor 4; 186 views where the target ROI is visible (163 train / 23 held-out); target = red engineering valve |

The seven exploratory scenes (`flowers`, `nyc`, `alameda`, `garden`, `zip_london`, `bicycle`, `treehill`) come from Mip-NeRF 360 and Zip-NeRF. All datasets are public and available from the original publications.

---

## Protocol

- 30,000 training steps, densification stops at step 12,000, SH degree 2.
- Export: sort by opacity and keep the first **3.0M** primitives — identical for every method compared.
- ROI: the target is a 3D sphere (center $\mathbf{h}$, evaluation radius $r_{unit}$); its image footprint is the analytic circular pinhole projection, sampled with a circular mask.
- The two metric families have different denominators, on purpose. **Full-image** PSNR/SSIM/LPIPS are averaged over *every* held-out view that survives the stage-2 gate, whether or not the target is inside that frame — that is the denominator behind the Δ full columns. **ROI** metrics are averaged only over views where the disc passes stage 1, because a disc that leaves the frame has no ROI to score. The result JSON exposes `n_views_full` and `n_views` for the two counts, `full_rows` for every view and `rows` for the ROI subset, plus `roi_screen` recording the rpx / 2 px margin / inside-fraction thresholds that were actually applied.
- Held-out view filtering has two stages, both inside `eval_roi_strict.py`. Stage 1 is geometric: the ROI disc (plus a 2 px margin) must fall fully inside the frame and cover ≥97% of its own area. Stage 2 is a quality gate: a view is dropped when the **baseline** ROI PSNR falls below `--gate_min_psnr` (default 15 dB), which is what removes severely under-reconstructed views (e.g. `bonsai` #103 at 8.34 dB in the ROI). The list is generated **once per scene** from one baseline pass and written to `gate.json`; every seed and every method then reads that same file, so all three seeds are scored on an identical view set. Re-running with an existing `gate.json` reuses it instead of re-selecting.

---

## Quick Start

All scale and radius parameters (`--salience_radius_m`, `--r_unit`) are in normalized scene units, after camera similarity normalization and PCA principal-axis alignment.

### 1. Train the standard 3DGS baseline (`DefaultStrategy`, 3.0M export cap)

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

### 2. Locate the target (COLMAP text model)

```bash
python locate_target_generic.py \
  --sparse /path/to/scene/sparse/0 \
  --image <reference_train_image_name> \
  --uv <u_px>,<v_px> \
  --out results/target_h3.json
```

### 3. Train TGD

- **Default configuration** ($s_0 = 3.0$, $r_s = 8.0$):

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
  --target_json results/target_h3.json \
  --seed 0 \
  --out results/tgd_default_s0
```

`--target_json` takes the raw COLMAP center from step 2 and maps it through the same `T1/T2` normalization the loader applies, so the anchor lands in training coordinates. A manually normalized center is still accepted via `--h3_override x,y,z`. Every run writes `split.json` (train/held-out names) next to the checkpoint.

- **Compact-boosted configuration** ($s_0 = 5.0$, $r_s = 4.0$): set `--salience_strength 5.0 --salience_radius_m 4.0`.

### 4. Strict-protocol evaluation (baseline and TGD on the same held-out views)

```bash
# 4a. baseline pass: this JSON is the ungated reference, and --gate_out writes the
#     stage-2 view list once per scene (ROI PSNR < 15 dB)
python eval_roi_strict.py \
  --data_dir /path/to/scene --ply results/baseline_s0/mini_trained.ply \
  --factor 4 --target_json targets/stump.json --r_unit 0.06 \
  --split_json results/tgd_s0/split.json \
  --gate_out results/gate.json --gate_min_psnr 15 \
  --tag baseline_raw --out results/eval_baseline_raw.json

# 4b. both methods, one shared gate file, same view set
python eval_roi_strict.py \
  --data_dir /path/to/scene --ply results/baseline_s0/mini_trained.ply \
  --factor 4 --target_json targets/stump.json --r_unit 0.06 \
  --split_json results/tgd_s0/split.json \
  --gate_json results/gate.json \
  --tag baseline_s0 --out results/eval_baseline_s0.json

python eval_roi_strict.py \
  --data_dir /path/to/scene --ply results/tgd_s0/mini_trained.ply \
  --factor 4 --target_json targets/stump.json --r_unit 0.06 \
  --split_json results/tgd_s0/split.json \
  --gate_json results/gate.json \
  --tag tgd_s0 --out results/eval_tgd_s0.json
```

Seeds 1 and 2 repeat 4b verbatim, pointing `--ply`/`--split_json` at their own runs and reusing the same `results/gate.json` — the view list is a property of the scene, not of the seed.

Each result JSON stores `split`, `val_names`, `gate.removed`, `gate.shared`, `factor`, `r_unit` and per-view rows, so a table row can be traced back to an exact view set. LPIPS (`--lpips_net alex`, ROI = bounding box of the disc) is computed by default and silently skipped if the package is missing.

### 5. Ablations

- **Hard-domain local guidance (`ROI-Grow`)**:

```bash
python train_roi_grow.py --data_dir /path/to/scene --factor 4 --max_steps 30000 --max_gaussians 3000000 --roi_grow_gain 3.0 --h_radius_m 6.0 --target_json results/target_h3.json --seed 0 --out results/roi_grow_s0
```

- **Fixed-topology deficit recovery**:

```bash
python make_deficit.py --ply results/baseline_s0/mini_trained.ply --h3 x,y,z --r_unit 0.06 --frac 0.9 --out results/deficit_90.ply
python train_freeze.py --data_dir /path/to/scene --resume_ply results/deficit_90.ply --steps 5000 --target_json results/target_h3.json --r_unit 0.06 --out results/freeze_s0
```

`make_deficit.py` works on the exported PLY, so its `--h3` is in the same normalized coordinates as `eval_roi_strict.py`; the target JSON from step 2 prints the normalized center when it runs.

### 6. One-command reproduction

```bash
python scripts/reproduce_scene.py --scene stump --data_dir /path/to/scene --factor 4 \
  --target_json results/target_h3.json --r_unit 0.06 --seeds 0 1 2 --out_root results/stump
```

It chains baseline → TGD → evaluation for every seed, reuses one `split.json` for both methods, prints the $\Delta$PSNR table, and writes `run_manifest.json` (git commit, package versions, exact command lines, per-seed numbers).

---

## Results

### Main experiment (Table 2, default config, 4 scenes × 3 seeds)

| Scene (views: total → in-frame → final) | Method | ROI PSNR ↑ | ΔROI PSNR (±SD) | ROI SSIM ↑ | ROI LPIPS ↓ | Δ full PSNR |
|---|---|---|---|---|---|---|
| stump (15 → 9 → 9) | 3DGS | 22.621 | — | 0.6576 | 0.1697 | — |
| | TGD | 24.768 | **+2.146 ± 0.467** | 0.7365 | 0.1163 | +1.000 |
| rubble (23 → 19 → 19) | 3DGS | 25.017 | — | 0.8389 | 0.1211 | — |
| | TGD | 26.548 | **+1.530 ± 0.941** | 0.8606 | 0.0947 | +0.181 |
| counter (30 → 16 → 16) | 3DGS | 23.676 | — | 0.7775 | 0.1311 | — |
| | TGD | 24.167 | **+0.491 ± 0.107** | 0.7887 | 0.1227 | −0.065 |
| bonsai (36 → 31 → 30) | 3DGS | 29.270 | — | 0.9157 | 0.0267 | — |
| | TGD | 29.641 | **+0.372 ± 0.149** | 0.9173 | 0.0254 | −0.030 |

Per-seed ROI PSNR gain: stump +1.945 / +2.680 / +1.813, rubble +0.768 / +1.242 / +2.582, counter +0.552 / +0.554 / +0.368, bonsai +0.381 / +0.218 / +0.516 dB.

Raw table dumps live in [`docs/data/`](docs/data/), and [`docs/data/RUNS.md`](docs/data/RUNS.md) records the scene, seed, held-out rule and command behind every row.

In short: ROI PSNR rises by **0.372–2.146 dB**, while full-image PSNR moves between **−0.065 and +1.000 dB**. On `stump` (Seed 0) the ROI primitive count grows 2.33× before export (11,017 vs. 4,735) and 2.59× in the exported model (3,642 vs. 1,407); averaged over 3 seeds the exported ROI count rises from 1,438 to 3,566 on `stump` and from 2,134 to 4,490 on `rubble`.

### Against other densification strategies (Table 3)

Paired gains over each method's own same-seed, same-view baseline, under the shared 30,000-step / SH = 2 / 3.0M-cap protocol:

| Method (implementation and seeds) | stump ΔROI | stump Δfull | rubble ΔROI | rubble Δfull |
|---|---|---|---|---|
| gsplat 2D antialiasing (2D AA, 3 seeds) | −2.497 | −1.995 | +1.106 | +0.639 |
| Pixel-GS (self-implemented, Seed 0) | −2.659 | −1.017 | −8.737 | −8.638 |
| ConeGS (official, s1 / s2) | +1.894 | −0.349 | −0.551 | −1.389 |
| **TGD (default, 3 seeds)** | **+2.146** | **+1.000** | **+1.530** | **+0.181** |

### Smooth normalized guidance vs. hard-domain local guidance (Table 5, stump Seed 0, 9 views)

| Configuration | ΔROI PSNR | 95% CI | Cohen's d | Views improved | Δ full | ROI Gaussian ratio |
|---|---|---|---|---|---|---|
| ROI-Grow (hard domain, no global normalization) | −1.237 | [−1.64, −0.83] | −2.33 | 0/9 | −0.214 | 3.37× |
| TGD default (smooth kernel + global-mean normalization) | **+1.945** | [+1.23, +2.67] | +2.08 | 9/9 | +0.935 | 2.59× |

### Robustness and efficiency

- Shifting the guidance anchor by +0.5 r and +1.0 r along the horizontal axis (evaluation circle kept at the true target center) still gives **+2.037** and **+1.854 dB**.
- Training throughput on `stump`: 13.0 it/s (baseline, ~38.5 min) vs. 13.7 it/s (TGD, ~36.5 min) — no added cost.
- Single-frame inference: 6.11 → 6.56 ms (+7.4%) on `stump`, 7.69 → 7.83 ms (+1.8%) on `rubble`; both stay above 125 FPS.

### Scope (Table 9, 11 public scenes)

Beyond the 4 main scenes, 7 exploratory single-seed scenes are reported: six of them have a computable ROI metric, with ROI PSNR changes from **−0.524 to +0.256 dB**. Gains are near zero on `nyc`, `alameda` and `garden`, negative on `zip_london` and `bicycle` (both with very few valid views), and `treehill` has no held-out view passing the ROI screening at all — so the method is not a universal win, and the paper treats these as exploratory rather than as main validation.

All numbers above are transcribed from the manuscript tables; the CSVs live in [`docs/data`](docs/data) — see [`docs/data/README.md`](docs/data/README.md) for the table-by-table mapping.

---

## Repository Structure

```text
TGD-3DGS/
├── mini_train.py              # Standard 3DGS baseline trainer (DefaultStrategy, 3.0M export cap)
├── train_tgd.py               # Main TGD trainer (salience-weighted densification criterion)
├── train_roi_grow.py          # Hard-domain local guidance ablation (ROI-Grow)
├── make_deficit.py            # Controlled ROI primitive removal for the recovery ablation
├── train_freeze.py            # Fixed-topology fine-tuning ablation
├── locate_target_generic.py   # Pixel-to-3D target localization on COLMAP text models
├── eval_roi_strict.py         # Strict-protocol full-image and circular ROI evaluation
├── ply_utils.py               # Binary PLY splat loader and single-view renderer
├── h3_util.py                 # Target-center estimation (XMP fit / public-data fallback) and target-JSON mapping
├── read_altitude.py           # Optional DJI XMP flight altitude reader
├── scripts/
│   ├── reproduce_scene.py     # End-to-end baseline -> TGD -> same-split, same-gate evaluation + run manifest
│   └── make_target.py         # Pixel -> target JSON with a per-view projection audit
├── targets/
│   ├── README.md              # Target-file schema and usage
│   └── template.json
├── ref/
│   └── normalize.py           # Camera similarity & PCA principal-axis normalization
├── docs/
│   ├── figures/               # Teaser and framework figures used in this README
│   └── data/                  # Manuscript tables as CSV, plus run provenance
├── requirements.txt
├── CITATION.cff
├── LICENSE
└── README.md
```

---

## Citation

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

`CITATION.cff` holds the machine-readable version; the entry will be updated with the venue and DOI on acceptance.

---

## Data and code availability

All datasets used are public: Mip-NeRF 360, Mill 19 (Mega-NeRF) and Zip-NeRF, each obtainable from its original publication.

## Acknowledgements

Supported by the Natural Science Foundation of Jiangxi Province (Grant No. 20263BAC280001). This implementation builds on [3D Gaussian Splatting](https://github.com/graphdeco-inria/gaussian-splatting) and [gsplat](https://github.com/nerfstudio-project/gsplat).

## License

MIT License. See [`LICENSE`](LICENSE).