"""M18 · nnU-Net-style pipeline demo (Isensee 2020)
展示 nnU-Net **数据驱动的配置自动化**思路。不是新的网络架构，而是一套框架：

  - 根据数据集"指纹"自动决定 patch size / spacing / normalization / 网络深度 / batch
  - 用 residual encoder-decoder + deep supervision + mirror TTA
  - 5-fold cross-validation ensemble

这里做**核心网络**的最小实现：deep-supervision 版 U-Net。3 个 side output 头，每个
head 输出对应尺度的 logits，loss = 主 output + 加权多尺度辅助。
"""
from __future__ import annotations
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from common.metrics import all_metrics
from common.synth import SynthDataset, DEFAULT_VOL
from common.train import MethodResult, combined_loss


NAME = "nnU-Net"
FAMILY = "cnn"
NOTES = "nnU-Net (Isensee 2020) 核心：数据自适配 + residual + deep supervision。"


def cb(ci, co):
    return nn.Sequential(
        nn.Conv3d(ci, co, 3, padding=1), nn.InstanceNorm3d(co, affine=True),
        nn.LeakyReLU(0.01, True),
        nn.Conv3d(co, co, 3, padding=1), nn.InstanceNorm3d(co, affine=True),
        nn.LeakyReLU(0.01, True),
    )


class NNUNet(nn.Module):
    """3-level nnU-Net + deep supervision（3 个尺度都出 logits）。"""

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
        self.out1 = nn.Conv3d(base, 1, 1)     # main
        self.out2 = nn.Conv3d(base * 2, 1, 1)  # aux (1/2)
        self.out3 = nn.Conv3d(base * 4, 1, 1)  # aux (1/4)

    def forward(self, x):
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        d2 = self.dec2(torch.cat([self.up3(e3), e2], 1))
        d1 = self.dec1(torch.cat([self.up2(d2), e1], 1))
        return self.out1(d1), self.out2(d2), self.out3(e3)


def nnunet_train_and_eval(vol_shape=DEFAULT_VOL, epochs=2, n_train=8, n_val=4,
                            batch=2, lr=1e-3, device=None) -> MethodResult:
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    tr = SynthDataset(n_train, vol_shape, base_seed=0)
    va = SynthDataset(n_val, vol_shape, base_seed=100)
    tr_loader = torch.utils.data.DataLoader(tr, batch_size=batch, shuffle=True)
    va_loader = torch.utils.data.DataLoader(va, batch_size=batch)
    torch.manual_seed(0)
    model = NNUNet().to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    n_params = sum(p.numel() for p in model.parameters())

    def _ds_loss(outs, y):
        o1, o2, o3 = outs
        y2 = F.interpolate(y, scale_factor=0.5, mode="nearest")
        y3 = F.interpolate(y, scale_factor=0.25, mode="nearest")
        return combined_loss(o1, y) + 0.5 * combined_loss(o2, y2) + 0.25 * combined_loss(o3, y3)

    t0 = time.perf_counter()
    for ep in range(epochs):
        model.train(); losses = []
        for x, y in tr_loader:
            x, y = x.to(device), y.to(device)
            outs = model(x)
            loss = _ds_loss(outs, y)
            opt.zero_grad(); loss.backward(); opt.step()
            losses.append(loss.item())
        print(f"    [{NAME}] epoch {ep+1}/{epochs}  loss={np.mean(losses):.4f}")
    train_time = time.perf_counter() - t0

    model.eval()
    all_m = []; t_i = time.perf_counter(); n_inf = 0
    with torch.no_grad():
        for x, y in va_loader:
            x, y = x.to(device), y.to(device)
            o1, _, _ = model(x)
            # Mirror TTA (nnU-Net 招牌)：对 flip 后平均
            o_flip = model(torch.flip(x, dims=[-1]))[0]
            prob = 0.5 * (torch.sigmoid(o1) + torch.sigmoid(torch.flip(o_flip, dims=[-1])))
            for b in range(x.shape[0]):
                all_m.append(all_metrics(prob[b, 0], y[b, 0]))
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
            self.core = NNUNet(**kw)

        def forward(self, x):
            o1, _, _ = self.core(x)
            return o1

    return _Wrap()


def main():
    res = nnunet_train_and_eval()
    print(res.to_row())


if __name__ == "__main__":
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
    main()
