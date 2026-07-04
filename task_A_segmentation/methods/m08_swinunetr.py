"""M08 · Swin UNETR (Hatamizadeh 2022)
Swin Transformer encoder：window-attention 把二次复杂度降到线性，shift 让窗口之间
交换信息。3-stage 层级下采，配 CNN decoder。BraTS/HeCK 榜单强 baseline。
"""
from __future__ import annotations
import torch
import torch.nn as nn

from ._tf_blocks import SwinBlock

NAME = "SwinUNETR"
FAMILY = "transformer"
NOTES = "Swin 层级 encoder（window + shifted-window attention）+ CNN decoder。"


def cb(ci, co):
    return nn.Sequential(
        nn.Conv3d(ci, co, 3, padding=1), nn.GroupNorm(min(8, co), co), nn.ReLU(True),
    )


class Downsample(nn.Module):
    """3D patch merging: 2x2x2 → 1，通道翻倍。"""

    def __init__(self, dim):
        super().__init__()
        self.reduce = nn.Conv3d(dim, dim * 2, 2, 2)
        self.norm = nn.GroupNorm(min(8, dim * 2), dim * 2)

    def forward(self, x):
        return self.norm(self.reduce(x))


class SwinStage(nn.Module):
    def __init__(self, dim, ws, depth=2):
        super().__init__()
        self.blocks = nn.ModuleList([
            SwinBlock(dim, ws=ws, n_heads=2, shift=(i % 2 == 1))
            for i in range(depth)
        ])

    def forward(self, x):
        for blk in self.blocks:
            x = blk(x, x.shape[-3:])
        return x


class SwinUNETR(nn.Module):
    def __init__(self, base=16, ws=2):
        super().__init__()
        # 输入先 3x3x3 conv 到 base 通道；windows 需能整除
        self.stem = cb(1, base)
        self.stage1 = SwinStage(base, ws=ws, depth=2)
        self.down1 = Downsample(base)
        self.stage2 = SwinStage(base * 2, ws=ws, depth=2)
        self.down2 = Downsample(base * 2)
        self.stage3 = SwinStage(base * 4, ws=ws, depth=2)

        self.up2 = nn.ConvTranspose3d(base * 4, base * 2, 2, 2)
        self.dec2 = cb(base * 4, base * 2)
        self.up1 = nn.ConvTranspose3d(base * 2, base, 2, 2)
        self.dec1 = cb(base * 2, base)
        self.out = nn.Conv3d(base, 1, 1)

    def forward(self, x):
        e1 = self.stage1(self.stem(x))          # base
        e2 = self.stage2(self.down1(e1))        # base*2
        e3 = self.stage3(self.down2(e2))        # base*4
        d2 = self.dec2(torch.cat([self.up2(e3), e2], 1))
        d1 = self.dec1(torch.cat([self.up1(d2), e1], 1))
        return self.out(d1)


def build_model(**kw):
    return SwinUNETR(**kw)


def main():
    from common.train import train_one_method
    res = train_one_method(build_model, NAME, FAMILY, notes=NOTES)
    print(res.to_row())


if __name__ == "__main__":
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
    main()
