# Boundary-aware loss weighting for glacier calving-front delineation

A small, fully reproducible pipeline for delineating marine-terminating glacier calving fronts
from optical satellite imagery, used to study whether a **boundary-aware loss weighting** improves
front delineation under **cross-glacier generalisation**.

Every reported number is produced by the scripts below on **public** data — nothing is hard-coded.

## What it does

1. Download public **TermPicks** Greenland terminus labels (Goliber et al., 2022).
2. Export the matching **Sentinel-2 L2A** scenes via Google Earth Engine.
3. Rasterise each front to a mask and a distance-decaying boundary weight
   `w(x) = exp(-d(x,front)^2 / 2σ^2)`.
4. Tile into patches with a **glacier-disjoint** train/val/test split.
5. Train a U-Net (or SegFormer) with vs. without the boundary weighting.
6. Evaluate front-band IoU, F1, and front-position MAE with bootstrap confidence intervals,
   plus a stratified (season / latitude) comparison.

## Key result

On a glacier-disjoint held-out set (82 fronts, 24 unseen Greenland glaciers):

| Method | Front-band IoU | F1 | Front MAE (m) |
|---|---|---|---|
| U-Net, uniform weight | 0.289 | 0.385 | 199 |
| **U-Net, boundary weight** | 0.296 | 0.392 | **127** |
| SegFormer (MiT-B1), boundary weight | 0.303 | 0.403 | 193 |

The boundary weighting leaves overlap unchanged (paired ΔIoU not significant) but **significantly
reduces front-position error** (paired ΔMAE = 36 m, 95% CI excludes 0). A stronger SegFormer backbone
gives marginally higher overlap but worse localisation, so the gain is not a backbone-capacity effect.

## Pipeline

```
scripts/
  01_download_termpicks.py   # fetch TermPicks labels from Zenodo
  03_export_imagery_gee.py    # export matching Sentinel-2 scenes (needs GEE auth)
  04_rasterize_fronts.py      # front mask + boundary-distance weight
  05_make_patches.py          # glacier-disjoint patch splits
  06_train.py                 # U-Net / SegFormer, boundary-weighted vs uniform
  07_eval.py                  # IoU / F1 / front-MAE + bootstrap CIs
  08_stratified.py            # paired gain by season / latitude
```

## Quick start

```bash
pip install -r requirements.txt
python scripts/01_download_termpicks.py --out data/termpicks
earthengine authenticate                       # one-time
python scripts/03_export_imagery_gee.py --project YOUR_GEE_PROJECT --limit 300
python scripts/04_rasterize_fronts.py --scenes data/scenes --shp data/termpicks/TermPicks_V2.shp
python scripts/05_make_patches.py --scenes data/scenes --out data/patches
python scripts/06_train.py --data data/patches --out runs/unet_bw
python scripts/06_train.py --data data/patches --out runs/unet_uniform --no-boundary-weight
python scripts/07_eval.py  --data data/patches --model runs/unet_bw/model.pt
```


## Data sources

- **TermPicks** terminus labels — Zenodo `10.5281/zenodo.6557981` (Goliber et al., 2022, *The Cryosphere*).
- **Sentinel-2 L2A** imagery — Copernicus / Google Earth Engine.

## License

MIT (see `LICENSE`).
