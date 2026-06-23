#!/usr/bin/env python3
"""
Step 6 — Train the calving-front segmentation model (U-Net baseline + boundary weight).

Target: the front LINE dilated to a band (R px) — predicting a 1-px line is degenerate
(standard practice in CALFIN / CaFFe). The proposed contribution is the boundary-aware
loss weighting: per-pixel BCE weighted by w(x)=exp(-d^2/2σ^2) from step 4.

Includes geometric augmentation (flips, 90° rotations) + mild brightness jitter, and a
cosine LR schedule. Compare against --no-boundary-weight to isolate the contribution.

Colab:  !python 06_train.py --data data/patches --epochs 80
No numbers are hard-coded; metrics come from step 7 on the held-out glaciers.
"""
import argparse
import os

import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/patches")
    ap.add_argument("--out", default="runs/unet_bw")
    ap.add_argument("--epochs", type=int, default=80)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--band-px", type=int, default=3)
    ap.add_argument("--no-boundary-weight", action="store_true", help="ablation: uniform weight")
    ap.add_argument("--no-aug", action="store_true")
    ap.add_argument("--arch", default="unet", help="unet | segformer (Transformer baseline)")
    ap.add_argument("--encoder", default="resnet34")
    a = ap.parse_args()

    import torch
    import torch.nn as nn
    from torch.utils.data import Dataset, DataLoader
    import segmentation_models_pytorch as smp
    from scipy.ndimage import binary_dilation, distance_transform_edt

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    print("device:", dev)
    os.makedirs(a.out, exist_ok=True)

    class Patches(Dataset):
        def __init__(self, split, bw, aug):
            d = np.load(os.path.join(a.data, split + ".npz"))
            self.X = torch.tensor(d["X"], dtype=torch.float32)
            band = np.stack([binary_dilation(y > 0, iterations=a.band_px) for y in d["Y"]])
            self.Y = torch.tensor(band.astype("float32"))
            if bw:   # boundary weight w(x)=exp(-d^2/2σ^2), recomputed from the front line
                Wn = np.stack([np.exp(-(distance_transform_edt(y == 0) * 10.0) ** 2 / (2 * 50.0 ** 2))
                               for y in d["Y"]]).astype("float32")
                self.W = torch.tensor(Wn)
            else:
                self.W = torch.ones_like(self.Y)
            self.aug = aug

        def __len__(self):
            return len(self.X)

        def __getitem__(self, i):
            x, y, w = self.X[i].clone(), self.Y[i].clone(), self.W[i].clone()
            if self.aug:
                if torch.rand(1) < 0.5:
                    x, y, w = torch.flip(x, [-1]), torch.flip(y, [-1]), torch.flip(w, [-1])
                if torch.rand(1) < 0.5:
                    x, y, w = torch.flip(x, [-2]), torch.flip(y, [-2]), torch.flip(w, [-2])
                k = int(torch.randint(0, 4, (1,)))
                if k:
                    x = torch.rot90(x, k, [-2, -1]); y = torch.rot90(y, k, [-2, -1]); w = torch.rot90(w, k, [-2, -1])
                x = x * (0.9 + 0.2 * float(torch.rand(1)))     # mild brightness jitter
            return x, y, w

    bw = not a.no_boundary_weight
    tr = DataLoader(Patches("train", bw, not a.no_aug), batch_size=a.batch, shuffle=True)
    va = DataLoader(Patches("val", bw, False), batch_size=a.batch)

    enc = "mit_b1" if (a.arch == "segformer" and a.encoder.startswith("resnet")) else a.encoder
    model = smp.create_model(a.arch, encoder_name=enc, encoder_weights="imagenet",
                             in_channels=6, classes=1).to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=a.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=a.epochs)
    bce = nn.BCEWithLogitsLoss(reduction="none")

    def dice(l, y):
        p = torch.sigmoid(l); return 1 - (2 * (p * y).sum() + 1) / (p.sum() + y.sum() + 1)

    best = 1e9
    for ep in range(1, a.epochs + 1):
        model.train()
        for X, Y, W in tr:
            X, Y, W = X.to(dev), Y.to(dev), W.to(dev)
            l = model(X).squeeze(1)
            loss = (bce(l, Y) * (1.0 + 5.0 * W)).mean() + dice(l, Y)
            opt.zero_grad(); loss.backward(); opt.step()
        sched.step()
        model.eval(); vl = 0.0; n = 0
        with torch.no_grad():
            for X, Y, W in va:
                X, Y = X.to(dev), Y.to(dev); l = model(X).squeeze(1)
                vl += (bce(l, Y).mean() + dice(l, Y)).item(); n += 1
        vl /= max(n, 1)
        if ep % 10 == 0 or ep == 1:
            print(f"epoch {ep:3d}  val_loss {vl:.4f}")
        if vl < best:
            best = vl; torch.save(model.state_dict(), os.path.join(a.out, "model.pt"))
    print(f"done. best val_loss {best:.4f} -> {a.out}/model.pt")


if __name__ == "__main__":
    main()
