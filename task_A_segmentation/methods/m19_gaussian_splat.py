"""M19 · Gaussian Splatting segmentation (2024+)
思路：把 3D 分割表达为 **N 个可学习的 3D Gaussian**（中心 μ、协方差 Σ、logit α），
渲染到体素网格得到概率图。前向：Σ Gaussians → volumetric occupancy。反向：用
BCE+Dice 监督。适合稀疏、blob 状目标（如细胞核）。

这里做最小可跑版：固定 N=32 个 Gaussian，可微地把它们 splat 到 (Z,Y,X) 网格。
"""
from __future__ import annotations
import time

import numpy as np
import torch
import torch.nn as nn

from common.metrics import all_metrics
from common.synth import SynthDataset, DEFAULT_VOL
from common.train import MethodResult, combined_loss


NAME = "GaussianSplat"
FAMILY = "hybrid"
NOTES = "把分割 mask 参数化为 N 个 3D Gaussian，可微渲染到体素网格。适合 blob。"


class GaussianField(nn.Module):
    """一层图像编码 → 若干 Gaussian 参数 → splat 到 (Z, Y, X)。"""

    def __init__(self, n_gaussians=32, vol_shape=DEFAULT_VOL, feat=32):
        super().__init__()
        self.N = n_gaussians
        self.Z, self.Y, self.X = vol_shape
        self.enc = nn.Sequential(
            nn.Conv3d(1, feat, 3, padding=1), nn.GroupNorm(8, feat), nn.ReLU(True),
            nn.Conv3d(feat, feat, 3, padding=1), nn.GroupNorm(8, feat), nn.ReLU(True),
            nn.AdaptiveAvgPool3d(1), nn.Flatten(),
        )
        # 每个 Gaussian 7 个参数：μ(3) + log_σ(3) + logit_α(1)
        self.head = nn.Linear(feat, n_gaussians * 7)
        # 预先建好网格
        zz, yy, xx = torch.meshgrid(
            torch.arange(self.Z), torch.arange(self.Y), torch.arange(self.X),
            indexing="ij")
        grid = torch.stack([zz, yy, xx], dim=-1).float()  # (Z, Y, X, 3)
        self.register_buffer("grid", grid)

    def forward(self, x):
        # x: (B, 1, Z, Y, X) → per-sample gaussians → splat
        feat = self.enc(x)
        params = self.head(feat).view(x.shape[0], self.N, 7)
        # μ 用 sigmoid → [0, dim]
        mu_z = torch.sigmoid(params[..., 0]) * self.Z
        mu_y = torch.sigmoid(params[..., 1]) * self.Y
        mu_x = torch.sigmoid(params[..., 2]) * self.X
        mu = torch.stack([mu_z, mu_y, mu_x], dim=-1)      # (B, N, 3)
        # σ 用 softplus + clamp，保证正定且不发散
        sigma = torch.nn.functional.softplus(params[..., 3:6]).clamp(min=0.8, max=8.0)
        alpha = torch.sigmoid(params[..., 6])              # (B, N)

        # (B, N, 1, 1, 1, 3) - (Z, Y, X, 3) → (B, N, Z, Y, X, 3)
        diff = self.grid.unsqueeze(0).unsqueeze(0) - mu.view(x.shape[0], self.N, 1, 1, 1, 3)
        sig = sigma.view(x.shape[0], self.N, 1, 1, 1, 3)
        d2 = (diff / sig).pow(2).sum(-1)                    # (B, N, Z, Y, X)
        gauss = torch.exp(-0.5 * d2) * alpha.view(x.shape[0], self.N, 1, 1, 1)
        # OR-合成：occupancy = 1 - Π(1 - gᵢ)
        # 数值稳定用 log(1-g) 累加
        log_free = torch.log1p(-gauss.clamp(max=1 - 1e-4)).sum(dim=1)  # (B, Z, Y, X)
        occ = 1 - torch.exp(log_free)
        # 转回 logits 供 BCEwithLogits
        logits = torch.log(occ.clamp(min=1e-4)) - torch.log((1 - occ).clamp(min=1e-4))
        return logits.unsqueeze(1)


def build_model(**kw):
    return GaussianField(**kw)


def gsplat_train_and_eval(vol_shape=DEFAULT_VOL, epochs=2, n_train=8, n_val=4,
                          batch=2, lr=3e-3, device=None) -> MethodResult:
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    tr = torch.utils.data.DataLoader(SynthDataset(n_train, vol_shape, 0),
                                     batch_size=batch, shuffle=True)
    va = torch.utils.data.DataLoader(SynthDataset(n_val, vol_shape, 100),
                                     batch_size=batch)
    torch.manual_seed(0)
    model = GaussianField(vol_shape=vol_shape).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    n_params = sum(p.numel() for p in model.parameters())
    t0 = time.perf_counter()
    for ep in range(epochs):
        model.train(); losses = []
        for x, y in tr:
            x, y = x.to(device), y.to(device)
            logits = model(x)
            loss = combined_loss(logits, y)
            opt.zero_grad(); loss.backward(); opt.step()
            losses.append(loss.item())
        print(f"    [{NAME}] epoch {ep+1}/{epochs}  loss={np.mean(losses):.4f}")
    train_time = time.perf_counter() - t0
    model.eval(); all_m = []; t_i = time.perf_counter(); n_inf = 0
    with torch.no_grad():
        for x, y in va:
            x, y = x.to(device), y.to(device)
            p = torch.sigmoid(model(x))
            for b in range(x.shape[0]):
                all_m.append(all_metrics(p[b, 0], y[b, 0]))
                n_inf += 1
    infer_time = (time.perf_counter() - t_i) / max(n_inf, 1)
    agg = {k: float(np.mean([m[k] for m in all_m if not np.isnan(m[k])]))
           for k in all_m[0]}
    return MethodResult(NAME, FAMILY, n_params / 1e6, train_time, infer_time,
                        agg, epochs, NOTES)


def main():
    res = gsplat_train_and_eval()
    print(res.to_row())


if __name__ == "__main__":
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
    main()
