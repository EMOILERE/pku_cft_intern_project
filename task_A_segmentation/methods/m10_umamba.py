"""M10 · U-Mamba (Ma 2024)
把 Mamba (SSM) 塞进 U-Net 的编码 bottleneck。核心洞见：SSM 有线性复杂度 O(N)，
比 self-attention 的 O(N^2) 更适合大 3D 体。这里做最小版：CNN encoder + 瓶颈
Bi-Mamba + CNN decoder。
"""
from __future__ import annotations
import torch
import torch.nn as nn

from ._mamba_blocks import BiMambaBlock, flatten_grid, unflatten_grid

NAME = "U-Mamba"
FAMILY = "mamba"
NOTES = "U-Net + 瓶颈 Bi-Mamba (Ma 2024)。线性复杂度替代 attention。"


def cb(ci, co):
    return nn.Sequential(
        nn.Conv3d(ci, co, 3, padding=1), nn.GroupNorm(min(8, co), co), nn.ReLU(True),
        nn.Conv3d(co, co, 3, padding=1), nn.GroupNorm(min(8, co), co), nn.ReLU(True),
    )


class UMamba(nn.Module):
    def __init__(self, base=16, mamba_depth=2, d_state=8):
        super().__init__()
        self.enc1 = cb(1, base)
        self.enc2 = cb(base, base * 2)
        self.enc3 = cb(base * 2, base * 4)
        self.pool = nn.MaxPool3d(2)

        # 瓶颈把体积展平成 1D 序列走双向 Mamba
        self.mamba = nn.Sequential(*[BiMambaBlock(base * 4, d_state=d_state)
                                     for _ in range(mamba_depth)])

        self.up3 = nn.ConvTranspose3d(base * 4, base * 2, 2, 2)
        self.dec2 = cb(base * 4, base * 2)
        self.up2 = nn.ConvTranspose3d(base * 2, base, 2, 2)
        self.dec1 = cb(base * 2, base)
        self.out = nn.Conv3d(base, 1, 1)

    def forward(self, x):
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        # 展平 → Mamba → 还原
        tokens, grid = flatten_grid(e3)
        tokens = self.mamba(tokens)
        h = unflatten_grid(tokens, grid, e3.shape[1])
        d2 = self.dec2(torch.cat([self.up3(h), e2], 1))
        d1 = self.dec1(torch.cat([self.up2(d2), e1], 1))
        return self.out(d1)


def build_model(**kw):
    # 显式降低 mamba_depth 到 1 以在 CPU/小 GPU 下 2 epoch 内跑完
    return UMamba(mamba_depth=1, **kw)


def main():
    from common.train import train_one_method
    res = train_one_method(build_model, NAME, FAMILY, notes=NOTES)
    print(res.to_row())


if __name__ == "__main__":
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
    main()
