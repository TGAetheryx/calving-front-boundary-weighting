#!/usr/bin/env python3
"""
Step 4 — Rasterise TermPicks fronts onto the exported scenes (batch).

Reads the manifest.csv produced by step 3 and, for each scene, burns the matching
TermPicks front (matched by GlacierID + Date) into:
  - <scene>_mask.npy   : binary front raster (1 on the calving-front line)
  - <scene>_weight.npy : boundary-aware weight w(x)=exp(-d(x,front)^2 / (2 sigma^2))

Real-data details baked in (verified 2026-06-22):
  - TermPicks geometry CRS is NSIDC Polar Stereographic North (EPSG:3413),
    NOT lon/lat. We reproject from the shapefile's own .prj to each scene's CRS.
  - Matching is by (GlacierID, Date); TermPicks ImageID is unreliable (can be 0).

No results are produced — only training targets aligned to real imagery.

Usage:
    python 04_rasterize_fronts.py --scenes data/scenes --shp data/termpicks/TermPicks_V2.shp --sigma-m 50
"""
import argparse
import csv
import os

import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenes", default="data/scenes")
    ap.add_argument("--shp", default="data/termpicks/TermPicks_V2.shp")
    ap.add_argument("--sigma-m", type=float, default=50.0)
    a = ap.parse_args()

    import geopandas as gpd
    import rasterio
    from rasterio.features import rasterize
    from scipy.ndimage import distance_transform_edt

    fronts = gpd.read_file(a.shp)  # CRS (EPSG:3413) read automatically from .prj
    manifest = os.path.join(a.scenes, "manifest.csv")
    rows = list(csv.DictReader(open(manifest)))
    print(f"{len(rows)} scenes in manifest; fronts CRS = {fronts.crs}")

    done = 0
    for row in rows:
        scene = os.path.join(a.scenes, row["scene_file"])
        if not os.path.exists(scene):
            continue
        sel = fronts[(fronts["GlacierID"].astype(int) == int(row["GlacierID"]))
                     & (fronts["Date"].astype(str) == row["Date"])]
        if len(sel) == 0:
            print(f"  ! no front for g{row['GlacierID']} {row['Date']}")
            continue
        with rasterio.open(scene) as s:
            H, W, transform, crs, res = s.height, s.width, s.transform, s.crs, abs(s.transform.a)
        gp = sel.to_crs(crs)
        mask = rasterize([(g, 1) for g in gp.geometry], out_shape=(H, W),
                         transform=transform, fill=0, dtype="uint8", all_touched=True)
        if mask.sum() == 0:
            print(f"  ! front outside scene extent: g{row['GlacierID']} {row['Date']}")
            continue
        dist_m = distance_transform_edt(mask == 0) * res
        weight = np.exp(-(dist_m ** 2) / (2.0 * a.sigma_m ** 2)).astype("float32")
        base = scene[:-4]
        np.save(base + "_mask.npy", mask)
        np.save(base + "_weight.npy", weight)
        done += 1
        print(f"  ok {row['scene_file']}: front_px={int(mask.sum())}")
    print(f"\nRasterised {done}/{len(rows)} scenes.")


if __name__ == "__main__":
    main()
