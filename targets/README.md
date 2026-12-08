# Target definitions

Every experiment needs one thing the datasets cannot provide: **which point in the scene is "the target"**. Each scene gets one JSON here, so training and evaluation read the same anchor instead of a hand-typed `--h3 x,y,z`.

## What is already fixed

The reference pixel of all four main scenes is recorded from the figure package (`TGD_paper_figs_EN_2026-12-07/all_meta.json`, the `roi-1x` crop of the compact-configuration figure):

| Scene | Reference image | Pixel (u, v) | `roi-1x` box | Native size | Seed / view |
|---|---|---|---|---|---|
| stump | `_DSC9252.JPG` | 713, 444 | 636,367,790,521 | 1245×825 | s1 / 39 |
| rubble | `001652.jpg` | 2819, 548 | 2593,322,3045,774 | 4591×3436 | s2 / 167 |
| counter | `DSCF5984.JPG` | 1338, 573 | 1250,485,1426,661 | 1558×1038 | s0 / 127 |
| bonsai | `DSCF5750.JPG` | 1005, 458 | 924,377,1086,539 | 1559×1039 | s2 / 159 |

These are pixel coordinates in the full-resolution images, so the target is no longer ambiguous: it is the object centred in that box.

What is still open is turning a pixel into the normalized 3D centre, which needs the scene's COLMAP model. That is one command per scene:

```bash
python scripts/make_target.py --resolve targets/stump.json \
  --data_dir /path/to/stump --out targets/stump.json
```

It scales the reference pixel from `ref_width` to the model's actual image size, back-projects it, maps it through the same `T1/T2` the loader applies, derives `r_unit` from the `roi-1x` half-width and the depth of that view, then writes `normalized_h3`, `r_unit` and a per-view audit into the file.

## Resolving by hand (optional)

```bash
python scripts/make_target.py --scene stump --data_dir /path/to/stump \
  --image _DSC9252.JPG --uv 713,444 --factor 4 --max_images 125 --out targets/stump.json
```

## Generating a view subset

`--views_out` writes the names of every view where the ROI disc stays fully in frame:

```bash
python scripts/make_target.py --resolve targets/rubble.json \
  --data_dir /path/to/rubble --views_out targets/rubble_views.txt
```

That is how a scene view subset should be pinned: generate it once, commit the text file, and pass it as `--views_file` to training and evaluation. For rubble the manuscript reports 186 such views; if the generated list lands on a different count, the difference is in the screening threshold (`rpx ≥ 4`, `frac ≥ 0.97`), not in the data.

## Schema

```json
{
  "scene": "stump",
  "factor": 4,
  "max_images": 125,
  "views_file": null,
  "normalized_h3": [x, y, z],
  "r_unit": 0.06,
  "reference": { "image": "_DSC9252.JPG", "uv": [713, 444], "crop_box": [636,367,790,521], "ref_width": 1245 },
  "resolution_required": false,
  "views": [ { "name": "_DSC9252.JPG", "visible": true, "u": 713.0, "v": 444.0, "r_px": 18.4, "area_pct": 0.31 } ]
}
```

- `normalized_h3` is in **training coordinates** (after similarity + PCA normalization); that is what the trainers and `eval_roi_strict.py` consume.
- `factor` / `max_images` / `views_file` in the file must match the run that uses it — the normalization depends on the camera subset, and `scripts/reproduce_scene.py` refuses to start if they disagree.
- `resolution_required: true` marks a file whose pixel is known but whose 3D centre has not been resolved yet.

## Using one

```bash
python train_tgd.py ... --target_json targets/stump.json
python eval_roi_strict.py ... --target_json targets/stump.json --r_unit 0.06
```