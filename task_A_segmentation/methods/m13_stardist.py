"""M13 · StarDist-3D (Weigert 2020)
"star-convex polyhedra" 分割：每个前景体素回归 (a) 到最近背景的**距离**（object
prob）和 (b) 沿若干**射线方向**到边界的距离。推理时把每个高置信度中心的射线
包络合并成实例 mask。

这里做 semantic 版本简化：只训练"到最近背景的距离图"回归 + 阈值。
"""
from __future__ import annotations
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from common.metrics import all_metrics
from common.synth import SynthDataset, DEFAULT_VOL, make_distance_map
from common.train import MethodResult, combined_loss


NAME = "StarDist3D"
FAMILY = "classical"
NOTES = "对每个体素回归'到最近背景的距离'（简化：不含 rays）。分水岭思路的可微版。"


def cb(ci, co):
    return nn.Sequential(
        nn.Conv3d(ci, co, 3, padding=1), nn.GroupNorm(min(8, co), co), nn.ReLU(True),
        nn.Conv3d(co, co, 3, padding=1), nn.GroupNorm(min(8, co), co), nn.ReLU(True),
    )


class StarDist3D(nn.Module):
    """双头：object prob + distance regression。用 U-Net backbone。"""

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
        self.head_prob = nn.Conv3d(base, 1, 1)   # sigmoid → objectness
        self.head_dist = nn.Conv3d(base, 1, 1)   # softplus → 距离

    def forward(self, x):
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        d2 = self.dec2(torch.cat([self.up3(e3), e2], 1))
        d1 = self.dec1(torch.cat([self.up2(d2), e1], 1))
        return self.head_prob(d1), F.softplus(self.head_dist(d1))


def stardist_train_and_eval(vol_shape=DEFAULT_VOL, epochs=2, n_train=8, n_val=4,
                             batch=2, lr=1e-3, device=None) -> MethodResult:
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    tr = SynthDataset(n_train, vol_shape, base_seed=0)
    va = SynthDataset(n_val, vol_shape, base_seed=100)

    # 预生成距离图
    def with_dist(ds):
        out = []
        for i in range(len(ds)):
            x, y = ds[i]
            d = torch.from_numpy(make_distance_map(y[0].numpy()))[None].float()
            out.append((x, y, d))
        return out

    trs = with_dist(tr)
    vas = with_dist(va)
    torch.manual_seed(0)
    model = StarDist3D().to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    n_params = sum(p.numel() for p in model.parameters())

    t0 = time.perf_counter()
    for ep in range(epochs):
        model.train()
        # 简易 batching
        idx = np.random.permutation(len(trs))
        losses = []
        for start in range(0, len(idx), batch):
            xs, ys, ds = zip(*[trs[i] for i in idx[start:start + batch]])
            x = torch.stack(xs).to(device)
            y = torch.stack(ys).to(device)
            d = torch.stack(ds).to(device)
            prob, dist = model(x)
            loss_p = F.binary_cross_entropy_with_logits(prob, y)
            loss_d = F.smooth_l1_loss(dist * y, d * y)  # 只在前景回归
            loss = loss_p + 0.5 * loss_d
            opt.zero_grad(); loss.backward(); opt.step()
            losses.append(loss.item())
        print(f"    [{NAME}] epoch {ep+1}/{epochs}  loss={np.mean(losses):.4f}")
    train_time = time.perf_counter() - t0

    model.eval()
    all_m = []; t_i = time.perf_counter(); n_inf = 0
    with torch.no_grad():
        for x, y, d in vas:
            xg = x.unsqueeze(0).to(device); yg = y.unsqueeze(0).to(device)
            prob, dist = model(xg)
            # StarDist 推理简化：objectness sigmoid 阈值化，再与 distance>0.5 相与
            pred = (torch.sigmoid(prob)[0, 0] > 0.5) & (dist[0, 0] > 0.5)
            all_m.append(all_metrics(pred.float(), yg[0, 0]))
            n_inf += 1
    infer_time = (time.perf_counter() - t_i) / max(n_inf, 1)
    agg = {k: float(np.mean([m[k] for m in all_m if not np.isnan(m[k])]))
           for k in all_m[0]}
    return MethodResult(NAME, FAMILY, n_params / 1e6, train_time, infer_time,
                        agg, epochs, NOTES)


def build_model(**kw):
    """暴露一个 wrapper：forward 只返 prob head 的 logits，以便 registry
    的通用 pipeline 也能跑。"""

    class _Wrap(nn.Module):
        def __init__(self):
            super().__init__()
            self.core = StarDist3D(**kw)

        def forward(self, x):
            prob, _ = self.core(x)
            return prob

    return _Wrap()


def main():
    res = stardist_train_and_eval()
    print(res.to_row())


if __name__ == "__main__":
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
    main()
