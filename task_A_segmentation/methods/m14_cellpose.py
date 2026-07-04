"""M14 · Cellpose flow-field (Stringer 2021)
不直接回归 mask，而是回归每个体素指向"实例中心"的 3D 向量场 + objectness。
推理时对预测流场做梯度追踪合并像素到中心 → 实例分割。这里做简化 semantic 版：
只监督 flow 方向 + 前景概率，评估时用前景概率阈值化。
"""
from __future__ import annotations
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from common.metrics import all_metrics
from common.synth import SynthDataset, DEFAULT_VOL, make_flow_field
from common.train import MethodResult


NAME = "Cellpose3D"
FAMILY = "classical"
NOTES = "回归指向实例中心的 3D 向量场（Stringer 2021）。跟踪流场合并像素。"


def cb(ci, co):
    return nn.Sequential(
        nn.Conv3d(ci, co, 3, padding=1), nn.GroupNorm(min(8, co), co), nn.ReLU(True),
        nn.Conv3d(co, co, 3, padding=1), nn.GroupNorm(min(8, co), co), nn.ReLU(True),
    )


class Cellpose3D(nn.Module):
    """双头 U-Net：3-D flow (3 通道) + object prob (1 通道)。"""

    def __init__(self, base=16):
        super().__init__()
        self.enc1 = cb(1, base)
        self.enc2 = cb(base, base * 2)
        self.enc3 = cb(base * 2, base * 4)
        self.pool = nn.MaxPool3d(2)
        self.up3 = nn.ConvTranspose3d(base * 4, base * 2, 2, 2)
        self.dec2 = cb(base * 4, base * 2)
        self.up2 = nn.ConvTranspose3d(base * 2, base, 2, 2)
        self.dec1 = cb(base * 2, base)
        self.head_flow = nn.Conv3d(base, 3, 1)
        self.head_prob = nn.Conv3d(base, 1, 1)

    def forward(self, x):
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        d2 = self.dec2(torch.cat([self.up3(e3), e2], 1))
        d1 = self.dec1(torch.cat([self.up2(d2), e1], 1))
        return self.head_flow(d1), self.head_prob(d1)


def cellpose_train_and_eval(vol_shape=DEFAULT_VOL, epochs=2, n_train=8, n_val=4,
                             batch=2, lr=1e-3, device=None) -> MethodResult:
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    tr = SynthDataset(n_train, vol_shape, base_seed=0)
    va = SynthDataset(n_val, vol_shape, base_seed=100)

    def with_flow(ds):
        out = []
        for i in range(len(ds)):
            x, y = ds[i]
            f = torch.from_numpy(make_flow_field(y[0].numpy())).float()
            out.append((x, y, f))
        return out

    trs = with_flow(tr); vas = with_flow(va)

    torch.manual_seed(0)
    model = Cellpose3D().to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    n_params = sum(p.numel() for p in model.parameters())

    t0 = time.perf_counter()
    for ep in range(epochs):
        model.train()
        idx = np.random.permutation(len(trs))
        losses = []
        for start in range(0, len(idx), batch):
            xs, ys, fs = zip(*[trs[i] for i in idx[start:start + batch]])
            x = torch.stack(xs).to(device)
            y = torch.stack(ys).to(device)
            f = torch.stack(fs).to(device)
            flow, prob = model(x)
            loss_p = F.binary_cross_entropy_with_logits(prob, y)
            # flow 只在前景处监督
            mask = y.expand_as(flow)
            loss_f = ((flow - f) ** 2 * mask).sum() / (mask.sum() + 1e-6)
            loss = loss_p + 0.5 * loss_f
            opt.zero_grad(); loss.backward(); opt.step()
            losses.append(loss.item())
        print(f"    [{NAME}] epoch {ep+1}/{epochs}  loss={np.mean(losses):.4f}")
    train_time = time.perf_counter() - t0

    model.eval()
    all_m = []; t_i = time.perf_counter(); n_inf = 0
    with torch.no_grad():
        for x, y, _ in vas:
            xg = x.unsqueeze(0).to(device); yg = y.unsqueeze(0).to(device)
            _, prob = model(xg)
            pred = torch.sigmoid(prob)[0, 0]
            all_m.append(all_metrics(pred, yg[0, 0]))
            n_inf += 1
    infer_time = (time.perf_counter() - t_i) / max(n_inf, 1)
    agg = {k: float(np.mean([m[k] for m in all_m if not np.isnan(m[k])]))
           for k in all_m[0]}
    return MethodResult(NAME, FAMILY, n_params / 1e6, train_time, infer_time,
                        agg, epochs, NOTES)


def build_model(**kw):
    class _Wrap(nn.Module):
        def __init__(self):
            super().__init__()
            self.core = Cellpose3D(**kw)

        def forward(self, x):
            _, prob = self.core(x)
            return prob

    return _Wrap()


def main():
    res = cellpose_train_and_eval()
    print(res.to_row())


if __name__ == "__main__":
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
    main()
