"""M03 · Residual U-Net (nnU-Net style)
nnU-Net 里默认用的 residual encoder：conv block 内部加 residual，避免梯度衰减，
在深/大 patch 下更稳定。这里做个 3-level 版本，编码块换成 ResBlock。
"""
from __future__ import annotations
import torch
import torch.nn as nn

NAME = "ResidualUNet"
FAMILY = "cnn"
NOTES = "nnU-Net 风格 residual encoder-decoder。conv 内加 shortcut。"


class ResBlock(nn.Module):
    def __init__(self, ci, co):
        super().__init__()
        self.conv1 = nn.Conv3d(ci, co, 3, padding=1)
        self.n1 = nn.GroupNorm(min(8, co), co)
        self.conv2 = nn.Conv3d(co, co, 3, padding=1)
        self.n2 = nn.GroupNorm(min(8, co), co)
        self.short = nn.Conv3d(ci, co, 1) if ci != co else nn.Identity()
        self.act = nn.ReLU(True)

    def forward(self, x):
        r = self.short(x)
        h = self.act(self.n1(self.conv1(x)))
        h = self.n2(self.conv2(h))
        return self.act(h + r)


class ResidualUNet3D(nn.Module):
    def __init__(self, base=16):
        super().__init__()
        self.enc1 = ResBlock(1, base)
        self.enc2 = ResBlock(base, base * 2)
        self.enc3 = ResBlock(base * 2, base * 4)
        self.pool = nn.MaxPool3d(2)
        self.up3 = nn.ConvTranspose3d(base * 4, base * 2, 2, 2)
        self.dec2 = ResBlock(base * 4, base * 2)
        self.up2 = nn.ConvTranspose3d(base * 2, base, 2, 2)
        self.dec1 = ResBlock(base * 2, base)
        self.out = nn.Conv3d(base, 1, 1)

    def forward(self, x):
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        d2 = self.dec2(torch.cat([self.up3(e3), e2], 1))
        d1 = self.dec1(torch.cat([self.up2(d2), e1], 1))
        return self.out(d1)


def build_model(**kw):
    return ResidualUNet3D(**kw)


def main():
    from common.train import train_one_method
    res = train_one_method(build_model, NAME, FAMILY, notes=NOTES)
    print(res.to_row())


if __name__ == "__main__":
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
    main()
