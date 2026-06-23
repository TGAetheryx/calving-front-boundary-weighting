#!/usr/bin/env python3
"""
Step 5 — Tile scenes into training patches with a GLACIER-DISJOINT split.

Reads each scene (6-band S2 GeoTIFF) + its _mask.npy + _weight.npy (from step 4),
tiles into PxP patches, keeps patches that contain a front (plus a capped number of
negatives), and writes train/val/test .npz files split BY GLACIER so no glacier
appears in two splits (so test glaciers are unseen during training).

Outputs: data/patches/{train,val,test}.npz  with arrays X(N,6,P,P) Y(N,P,P) W(N,P,P)
and per-patch glacier ids.

Usage:
    python 05_make_patches.py --scenes data/scenes --out data/patches --patch 256
"""
import argparse
import csv
import os

import numpy as np


def split_glaciers(glaciers, seed=0):
    g = sorted(glaciers)
    rng = np.random.default_rng(seed)
    rng.shuffle(g)
    n = len(g)
    n_test = max(1, round(0.15 * n))
    n_val = max(1, round(0.15 * n))
    test, val, train = set(g[:n_test]), set(g[n_test:n_test + n_val]), set(g[n_test + n_val:])
    return train, val, test


def tile(img, mask, weight, P, neg_per_scene, rng):
    C, H, W = img.shape
    pos, neg = [], []
    for y in range(0, H - P + 1, P):
        for x in range(0, W - P + 1, P):
            m = mask[y:y + P, x:x + P]
            rec = (img[:, y:y + P, x:x + P], m, weight[y:y + P, x:x + P])
            (pos if m.sum() > 0 else neg).append(rec)
    if neg_per_scene < len(neg):
        idx = rng.choice(len(neg), neg_per_scene, replace=False)
        neg = [neg[i] for i in idx]
    return pos + neg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenes", default="data/scenes")
    ap.add_argument("--out", default="data/patches")
    ap.add_argument("--patch", type=int, default=256)
    ap.add_argument("--neg-per-scene", type=int, default=1)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    import rasterio
    from pyproj import Transformer
    os.makedirs(a.out, exist_ok=True)
    rows = list(csv.DictReader(open(os.path.join(a.scenes, "manifest.csv"))))
    rows = [r for r in rows if os.path.exists(os.path.join(a.scenes, r["scene_file"][:-4] + "_mask.npy"))]
    glaciers = {int(r["GlacierID"]) for r in rows}
    train, val, test = split_glaciers(glaciers, a.seed)
    print(f"{len(rows)} labelled scenes, {len(glaciers)} glaciers "
          f"-> train {len(train)} / val {len(val)} / test {len(test)} glaciers")

    buckets = {"train": [], "val": [], "test": []}
    which = lambda g: "train" if g in train else ("val" if g in val else "test")
    rng = np.random.default_rng(a.seed)
    for r in rows:
        base = os.path.join(a.scenes, r["scene_file"][:-4])
        with rasterio.open(base + ".tif") as s:
            img = s.read().astype("float32") / 10000.0          # S2 SR scale -> reflectance
            b = s.bounds
            lon, lat = Transformer.from_crs(s.crs, "EPSG:4326", always_xy=True).transform(
                (b.left + b.right) / 2, (b.bottom + b.top) / 2)
        mask = np.load(base + "_mask.npy").astype("uint8")
        weight = np.load(base + "_weight.npy").astype("float32")
        if img.shape[1:] != mask.shape:                          # guard size mismatch
            continue
        yr, mo = int(r["Date"][:4]), int(r["Date"][5:7])
        for X, Y, Wt in tile(img, mask, weight, a.patch, a.neg_per_scene, rng):
            buckets[which(int(r["GlacierID"]))].append(
                (X, Y, Wt, int(r["GlacierID"]), yr, mo, round(lat, 4), round(lon, 4)))

    for name, items in buckets.items():
        if not items:
            print(f"  {name}: 0 patches"); continue
        X = np.stack([i[0] for i in items]).astype("float16")   # half size; loader upcasts
        Y = np.stack([i[1] for i in items]).astype("uint8")     # 1-px front line
        G = np.array([i[3] for i in items])                     # W dropped: recomputed from Y in loader
        meta = {"year": np.array([i[4] for i in items]), "month": np.array([i[5] for i in items]),
                "lat": np.array([i[6] for i in items]), "lon": np.array([i[7] for i in items])}
        np.savez_compressed(os.path.join(a.out, name + ".npz"), X=X, Y=Y, glacier=G, **meta)
        print(f"  {name}: {len(items)} patches  ({sum(p[1].sum()>0 for p in items)} with front)")


if __name__ == "__main__":
    main()
