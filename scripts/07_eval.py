#!/usr/bin/env python3
"""
Step 7 — Evaluate on the held-out (glacier-disjoint) test set.

Reports, per patch, then aggregated with 95% bootstrap CIs:
  - Front-band IoU and F1 (predicted band vs dilated GT band)
  - Front-position MAE (metres): symmetric mean distance between predicted front
    pixels and the GT front line.

All numbers are computed here from real predictions — nothing is asserted.

Colab:  !python 07_eval.py --data data/patches --model runs/unet_bw/model.pt
"""
import argparse
import os

import numpy as np


def boundary_metrics(pred, gt_line, res_m, band_px):
    from scipy.ndimage import binary_dilation, distance_transform_edt
    gt_band = binary_dilation(gt_line > 0, iterations=band_px)
    inter = np.logical_and(pred, gt_band).sum()
    union = np.logical_or(pred, gt_band).sum()
    iou = inter / union if union else np.nan
    f1 = (2 * inter) / (pred.sum() + gt_band.sum()) if (pred.sum() + gt_band.sum()) else np.nan
    mae = np.nan
    if pred.sum() > 0 and gt_line.sum() > 0:
        d_to_gt = distance_transform_edt(gt_line == 0) * res_m
        d_to_pred = distance_transform_edt(~pred) * res_m
        mae = 0.5 * (d_to_gt[pred].mean() + d_to_pred[gt_line > 0].mean())
    return iou, f1, mae


def boot_ci(x, n=2000, seed=0):
    x = np.asarray([v for v in x if not np.isnan(v)])
    if len(x) == 0:
        return (np.nan, np.nan, np.nan)
    rng = np.random.default_rng(seed)
    means = [rng.choice(x, len(x), replace=True).mean() for _ in range(n)]
    return float(x.mean()), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/patches")
    ap.add_argument("--model", default="runs/unet_bw/model.pt")
    ap.add_argument("--arch", default="unet")
    ap.add_argument("--encoder", default="resnet34")
    ap.add_argument("--band-px", type=int, default=3)
    ap.add_argument("--res-m", type=float, default=10.0)
    ap.add_argument("--thresh", type=float, default=0.5)
    a = ap.parse_args()

    import torch
    import segmentation_models_pytorch as smp

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    d = np.load(os.path.join(a.data, "test.npz"))
    X, Y, G = d["X"], d["Y"], d["glacier"]

    enc = "mit_b1" if (a.arch == "segformer" and a.encoder.startswith("resnet")) else a.encoder
    model = smp.create_model(a.arch, encoder_name=enc, in_channels=6, classes=1).to(dev)
    model.load_state_dict(torch.load(a.model, map_location=dev)); model.eval()

    ious, f1s, maes = [], [], []
    with torch.no_grad():
        for i in range(len(X)):
            if Y[i].sum() == 0:
                continue  # MAE undefined without a GT front in the patch
            logit = model(torch.tensor(X[i:i + 1], dtype=torch.float32).to(dev)).squeeze().cpu().numpy()
            pred = (1 / (1 + np.exp(-logit))) > a.thresh
            iou, f1, mae = boundary_metrics(pred, Y[i], a.res_m, a.band_px)
            ious.append(iou); f1s.append(f1); maes.append(mae)

    print(f"Test patches with a front: {len(ious)}  "
          f"(glaciers: {sorted(set(G.tolist()))})")
    for name, vals, unit in [("Front-band IoU", ious, ""), ("F1", f1s, ""),
                             ("Front MAE", maes, " m")]:
        m, lo, hi = boot_ci(vals)
        print(f"  {name:16s}: {m:.3f}{unit}  (95% CI {lo:.3f}–{hi:.3f})")


if __name__ == "__main__":
    main()
