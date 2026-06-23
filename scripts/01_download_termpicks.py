#!/usr/bin/env python3
"""
Step 1 — Download and summarise the TermPicks terminus dataset from Zenodo.

Verified working 2026-06-22: fetches the real 39,060-trace Greenland dataset.
Produces NO results — only downloads real input data and prints its real structure.

Usage:
    python 01_download_termpicks.py --out data/termpicks
"""
import argparse
import io
import os
import urllib.request
import zipfile
from collections import Counter

ZENODO_RECORD = "6557981"
SHP_ZIP = "TermPicks_V2.zip"


def download(out_dir: str) -> str:
    os.makedirs(out_dir, exist_ok=True)
    url = f"https://zenodo.org/records/{ZENODO_RECORD}/files/{SHP_ZIP}?download=1"
    print(f"Downloading {SHP_ZIP} from Zenodo record {ZENODO_RECORD} ...")
    with urllib.request.urlopen(url) as r:
        blob = r.read()
    print(f"  got {len(blob)/1e6:.1f} MB")
    with zipfile.ZipFile(io.BytesIO(blob)) as z:
        z.extractall(out_dir)
    shp = os.path.join(out_dir, "TermPicks_V2.shp")
    assert os.path.exists(shp), "extraction failed"
    return shp


def summarise(shp_path: str) -> None:
    import shapefile  # pyshp
    r = shapefile.Reader(shp_path)
    flds = [f[0] for f in r.fields if f[0] != "DeletionFlag"]
    sat, year, qual, glaciers = Counter(), Counter(), Counter(), set()
    for rec in r.iterRecords():
        d = dict(zip(flds, rec))
        sat[str(d["Satellite"])] += 1
        year[d["Year"]] += 1
        qual[str(d["QualFlag"])] += 1
        glaciers.add(d["GlacierID"])
    print(f"\nReal TermPicks structure:")
    print(f"  traces           : {len(r):,}")
    print(f"  glaciers         : {len(glaciers)}")
    print(f"  year range       : {min(year)}–{max(year)}")
    print(f"  optical (L+S2)   : "
          f"{sum(v for k, v in sat.items() if 'Landsat' in k or 'Sentinel 2' in k):,}")
    print(f"  clean quality '00': {qual.get('00', 0):,}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/termpicks")
    args = ap.parse_args()
    shp = download(args.out)
    summarise(shp)
    print("\nDone. Real input data is in", args.out)
