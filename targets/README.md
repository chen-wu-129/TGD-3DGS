# Target definitions

Every experiment needs one thing the datasets cannot provide: **which point in the scene is "the target"**. It is fixed here as one JSON per scene, so training and evaluation read the same anchor instead of a hand-typed `--h3 x,y,z`.

## Schema

```json
{
  "scene": "stump",
  "factor": 4,
  "max_images": 125,
  "views_file": null,
  "normalized_h3": [0.0, 0.0, 0.0],
  "r_unit": 0.06,
  "vax": 2,
  "n_views": 125,
  "n_views_inframe": 15,
  "reference": { "image": "00042.jpg", "uv": [812, 455] },
  "views": [ { "name": "00042.jpg", "visible": true, "u": 812.0, "v": 455.0, "r_px": 18.4, "area_pct": 0.31 } ]
}
```

- `normalized_h3` is in **training coordinates** (after the loader's similarity + PCA normalization), because that is what the trainers and `eval_roi_strict.py` consume.
- `r_unit` is the evaluation radius in the same normalized units.
- `views` is the per-view projection audit: it is how you can tell at a glance whether the anchor actually sits on the object in every held-out view.

## Producing one

```bash
python scripts/make_target.py --scene stump --data_dir /path/to/stump \
  --image 00042.jpg --uv 812,455 --r_unit 0.06 --out targets/stump.json
```

Pick a held-out-visible image, click the target centre, pass the pixel. The script back-projects with `locate_target_generic.py`, maps the centre through `T1/T2`, prints how many views keep the ROI fully in frame, and writes the JSON. Re-checking an existing file is:

```bash
python scripts/make_target.py --scene stump --data_dir /path/to/stump \
  --target_json targets/stump.json --check_only
```

## Using one

```bash
python train_tgd.py ... --target_json targets/stump.json
python eval_roi_strict.py ... --target_json targets/stump.json --r_unit 0.06
```

## What is in this directory

| File | Status |
|---|---|
| `template.json` | schema only, all values to be filled |
| `stump.json`, `counter.json`, `bonsai.json`, `rubble.json` | to be added per scene with the command above |

The four main scenes are identified in the README, but their exact pixel coordinates are scene-specific clicks made during the experiments and are not recoverable from the manuscript text. Each file takes one click; a missing file is a missing click, not a missing feature.