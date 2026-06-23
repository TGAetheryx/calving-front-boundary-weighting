#!/usr/bin/env python3
"""
Step 8 — Stratified comparison: where (if anywhere) does boundary-weighting help?

Loads the held-out test set and BOTH trained models, computes per-patch metrics for
each, and reports the PAIRED gain (boundary-weighted − uniform) overall and within
strata (season, latitude band), each with a 95% bootstrap CI.

Reading: a stratum where the gain's CI excludes 0 is a real, conditional effect;
overlapping-zero CIs mean no evidence of benefit there. ALL strata are reported — no
cherry-picking. This is the heterogeneity analysis, not a search for a winning subset.

Colab:  !python 08_stratified.py --data data/patches \
            --bw runs/unet_bw/model.pt --uniform runs/unet_uniform/model.pt
"""
import argparse
import numpy as np


def metrics(pred, line, res=10.0, band=3):
    from scipy.ndimage import binary_dilation, distance_transform_edt
    gtb = binary_dilation(line > 0, iterations=band)
    inter = np.logical_and(pred, gtb).sum(); union = np.logical_or(pred, gtb).sum()
    iou = inter / union if union else np.nan
    mae = np.nan
    if pred.sum() > 0 and line.sum() > 0:
        dg = distance_transform_edt(line == 0) * res
        dp = distance_transform_edt(~pred) * res
        mae = 0.5 * (dg[pred].mean() + dp[line > 0].mean())
    return iou, mae


def boot_ci(x, n=2000, seed=0):
    x = np.asarray([v for v in x if not np.isnan(v)])
    if len(x) == 0:
        return (np.nan, np.nan, np.nan)
    rng = np.random.default_rng(seed)
    mu = [rng.choice(x, len(x), replace=True).mean() for _ in range(n)]
    return float(x.mean()), float(np.percentile(mu, 2.5)), float(np.percentile(mu, 97.5))


def predict_all(model_path, X, dev, arch="unet", encoder="resnet34"):
    import torch
    import segmentation_models_pytorch as smp
    enc = "mit_b1" if (arch == "segformer" and encoder.startswith("resnet")) else encoder
    m = smp.create_model(arch, encoder_name=enc, in_channels=6, classes=1).to(dev)
    m.load_state_dict(torch.load(model_path, map_location=dev)); m.eval()
    out = []
    with torch.no_grad():
        for i in range(len(X)):
            l = m(torch.tensor(X[i:i + 1], dtype=torch.float32).to(dev)).squeeze().cpu().numpy()
            out.append((1 / (1 + np.exp(-l))) > 0.5)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/patches")
    ap.add_argument("--bw", default="runs/unet_bw/model.pt")
    ap.add_argument("--uniform", default="runs/unet_uniform/model.pt")
    ap.add_argument("--arch", default="unet")
    a = ap.parse_args()

    import torch
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    d = np.load(a.data + "/test.npz")
    X, Y = d["X"], d["Y"]
    month, lat = d["month"], d["lat"]

    pbw, pun = predict_all(a.bw, X, dev, a.arch), predict_all(a.uniform, X, dev, a.arch)

    # per-patch paired gains (only patches with a GT front)
    idx, d_iou, d_mae = [], [], []
    for i in range(len(X)):
        if Y[i].sum() == 0:
            continue
        i_bw, m_bw = metrics(pbw[i], Y[i])
        i_un, m_un = metrics(pun[i], Y[i])
        idx.append(i); d_iou.append(i_bw - i_un); d_mae.append(m_un - m_bw)  # +ve = bw better
    idx = np.array(idx); d_iou = np.array(d_iou); d_mae = np.array(d_mae)

    def report(name, sel):
        if sel.sum() == 0:
            print(f"  {name:18s}: n=0"); return
        mi, li, hi = boot_ci(d_iou[sel]); mm, lm, hm = boot_ci(d_mae[sel])
        sig_i = "*" if (li > 0 or hi < 0) else " "
        sig_m = "*" if (lm > 0 or hm < 0) else " "
        print(f"  {name:18s}: n={int(sel.sum()):3d}  ΔIoU {mi:+.3f}[{li:+.3f},{hi:+.3f}]{sig_i}"
              f"  ΔMAE {mm:+.1f}m[{lm:+.1f},{hm:+.1f}]{sig_m}")

    mo = month[idx]; la = lat[idx]
    print("Paired gain  boundary-weighted − uniform  (+ve = boundary-weighting better; * = CI excludes 0)")
    report("ALL", np.ones(len(idx), bool))
    print(" by season:")
    report("summer (Jun-Sep)", np.isin(mo, [6, 7, 8, 9]))
    report("winter (Oct-May)", ~np.isin(mo, [6, 7, 8, 9]))
    print(" by latitude band:")
    report("south  (<69N)", la < 69)
    report("mid    (69-73N)", (la >= 69) & (la < 73))
    report("north  (>=73N)", la >= 73)


if __name__ == "__main__":
    main()
