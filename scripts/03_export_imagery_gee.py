#!/usr/bin/env python3
"""
Step 3 — Export optical imagery for TermPicks fronts via Google Earth Engine.

For each selected TermPicks trace we use its (Center_X, Center_Y, Date) to pull the
matching Sentinel-2 L2A scene, clip a box around the front, and download a real
GeoTIFF. A manifest.csv links each trace to its exported image (matched downstream
by GlacierID + Date). NO results are produced — only real input imagery.

Selection spreads across many glaciers (round-robin, capped per glacier) so the
dataset supports glacier-disjoint train/val/test splits.

One-time auth (you, in a terminal):   earthengine authenticate
Then run, e.g.:
    python 03_export_imagery_gee.py --project YOUR_GEE_PROJECT \
        --year-min 2016 --year-max 2020 --per-glacier 6 --max-glaciers 60 --limit 300
"""
import argparse
import csv
import io
import os
import urllib.request
import zipfile
from collections import defaultdict

import shapefile  # pyshp

S2_BANDS = ["B2", "B3", "B4", "B8", "B11", "B12"]  # ice/water + NDSI inputs


def select_traces(shp_path, qual, year_min, year_max, per_glacier, max_glaciers, limit):
    r = shapefile.Reader(shp_path)
    flds = [f[0] for f in r.fields if f[0] != "DeletionFlag"]
    by_gl = defaultdict(list)
    for rec in r.iterRecords():
        d = dict(zip(flds, rec))
        if "Landsat" not in str(d["Satellite"]) and "Sentinel 2" not in str(d["Satellite"]):
            continue
        if int(d["Month"]) < 1 or int(d["Day"]) < 1:          # skip imprecise dates
            continue
        if not (year_min <= int(d["Year"]) <= year_max):
            continue
        if qual and str(d["QualFlag"]) != qual:
            continue
        by_gl[int(d["GlacierID"])].append(d)
    # cap per glacier, keep most glaciers, round-robin for diversity
    gls = sorted(by_gl)[:max_glaciers] if max_glaciers else sorted(by_gl)
    capped = {g: by_gl[g][:per_glacier] for g in gls}
    picked, i = [], 0
    while any(len(v) > i for v in capped.values()):
        for g in gls:
            if len(capped[g]) > i:
                picked.append(capped[g][i])
                if limit and len(picked) >= limit:
                    return picked
        i += 1
    return picked


def export_one(ee, d, box_km, out_dir, window_days=3):
    lon, lat = float(d["Center_X"]), float(d["Center_Y"])
    pt = ee.Geometry.Point([lon, lat])
    img = (ee.ImageCollection("COPERNICUS/S2_SR_HARMONIZED")
           .filterBounds(pt)
           .filterDate(ee.Date(d["Date"]).advance(-window_days, "day"),
                       ee.Date(d["Date"]).advance(window_days, "day"))
           .sort("CLOUDY_PIXEL_PERCENTAGE").first())
    if img.getInfo() is None:
        return None
    aoi = pt.buffer(box_km * 500).bounds()
    url = img.select(S2_BANDS).getDownloadURL(
        {"scale": 10, "region": aoi, "format": "GEO_TIFF", "filePerBand": False})
    name = f"g{int(d['GlacierID'])}_{d['Date']}_s2.tif"
    path = os.path.join(out_dir, name)
    blob = urllib.request.urlopen(url).read()
    if blob[:2] == b"PK":
        with zipfile.ZipFile(io.BytesIO(blob)) as z:
            tif = [n for n in z.namelist() if n.endswith(".tif")][0]
            open(path, "wb").write(z.read(tif))
    else:
        open(path, "wb").write(blob)
    return name


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--project", required=True)
    ap.add_argument("--shp", default="data/termpicks/TermPicks_V2.shp")
    ap.add_argument("--out", default="data/scenes")
    ap.add_argument("--qual", default="", help="QualFlag filter ('' = any)")
    ap.add_argument("--year-min", type=int, default=2016)
    ap.add_argument("--year-max", type=int, default=2020)
    ap.add_argument("--per-glacier", type=int, default=6)
    ap.add_argument("--max-glaciers", type=int, default=60)
    ap.add_argument("--box-km", type=float, default=5.0)
    ap.add_argument("--window-days", type=int, default=3, help="+/- days to find a clear S2 scene")
    ap.add_argument("--limit", type=int, default=300)
    a = ap.parse_args()

    import ee
    ee.Initialize(project=a.project)
    os.makedirs(a.out, exist_ok=True)

    traces = select_traces(a.shp, a.qual, a.year_min, a.year_max,
                           a.per_glacier, a.max_glaciers, a.limit)
    gls = sorted({int(t["GlacierID"]) for t in traces})
    print(f"Selected {len(traces)} traces across {len(gls)} glaciers. Exporting S2 clips ...")

    man = os.path.join(a.out, "manifest.csv")
    new = not os.path.exists(man)
    with open(man, "a", newline="") as fh:
        w = csv.writer(fh)
        if new:
            w.writerow(["GlacierID", "Date", "ImageID", "Satellite", "sensor", "scene_file"])
        ok = 0
        for j, d in enumerate(traces, 1):
            name = None
            scene = f"g{int(d['GlacierID'])}_{d['Date']}_s2.tif"
            if os.path.exists(os.path.join(a.out, scene)):
                continue  # already have it — incremental re-run, no duplicate
            try:
                name = export_one(ee, d, a.box_km, a.out, a.window_days)
            except Exception as e:
                print(f"  ! {d['GlacierID']} {d['Date']}: {str(e)[:80]}")
            if name:
                ok += 1
                w.writerow([d["GlacierID"], d["Date"], d["ImageID"], d["Satellite"], "s2", name])
                fh.flush()
            if j % 20 == 0:
                print(f"  ... {j}/{len(traces)} processed, {ok} exported")
    print(f"\nExported {ok}/{len(traces)} scenes -> {a.out}\nManifest: {man}")


if __name__ == "__main__":
    main()
