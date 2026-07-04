"""M17 · MedNeXt (Roy 2023)
用 ConvNeXt block 替换 U-Net 内部的 conv：depth-wise conv + inverted bottleneck
+ GRN。参数少但对 3D 医学分割性能强。这里做最小 3-level 版。
"""
from __future__ import annotations
import torch
import torch.nn as nn

NAME = "MedNeXt"
FAMILY = "cnn"
NOTES = "ConvNeXt-in-3D + inverted bottleneck (Roy 2023)。参数少 / 表达强。"


class ConvNeXt3DBlock(nn.Module):
    def __init__(self, dim, expand=2):
        super().__init__()
        self.dw = nn.Conv3d(dim, dim, 7, padding=3, groups=dim)
        self.norm = nn.GroupNorm(min(8, dim), dim)
        self.pw1 = nn.Conv3d(dim, dim * expand, 1)
        self.act = nn.GELU()
        self.pw2 = nn.Conv3d(dim * expand, dim, 1)

    def forward(self, x):
        r = x
        h = self.dw(x)
        h = self.norm(h)
        h = self.pw1(h)
        h = self.act(h)
        h = self.pw2(h)
        return r + h


class MedNeXt(nn.Module):
    def __init__(self, base=16):
        super().__init__()
        self.stem = nn.Conv3d(1, base, 3, padding=1)
        self.enc1 = ConvNeXt3DBlock(base)
        self.down1 = nn.Conv3d(base, base * 2, 2, 2)
        self.enc2 = ConvNeXt3DBlock(base * 2)
        self.down2 = nn.Conv3d(base * 2, base * 4, 2, 2)
        self.enc3 = ConvNeXt3DBlock(base * 4)
        self.up3 = nn.ConvTranspose3d(base * 4, base * 2, 2, 2)
        self.dec2 = ConvNeXt3DBlock(base * 2)
        self.up2 = nn.ConvTranspose3d(base * 2, base, 2, 2)
        self.dec1 = ConvNeXt3DBlock(base)
        self.out = nn.Conv3d(base, 1, 1)

    def forward(self, x):
        e1 = self.enc1(self.stem(x))
        e2 = self.enc2(self.down1(e1))
        e3 = self.enc3(self.down2(e2))
        d2 = self.dec2(self.up3(e3) + e2)   # 加法 skip (ConvNeXt 风格)
        d1 = self.dec1(self.up2(d2) + e1)
        return self.out(d1)


def build_model(**kw):
    return MedNeXt(**kw)


def main():
    from common.train import train_one_method
    res = train_one_method(build_model, NAME, FAMILY, notes=NOTES)
    print(res.to_row())


if __name__ == "__main__":
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
    main()
