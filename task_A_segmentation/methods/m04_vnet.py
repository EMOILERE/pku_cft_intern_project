"""M04 · V-Net (Milletari 2016)
类似 U-Net 但每一 level 内的 conv 之间也带 residual；解码用反卷积上采样。
原文用 PReLU + Dice loss，这里保留 PReLU，loss 用公共 BCE+Dice。
"""
from __future__ import annotations
import torch
import torch.nn as nn

NAME = "VNet"
FAMILY = "cnn"
NOTES = "V-Net (Milletari 2016)。level 内 residual，PReLU 激活。"


def _stage(ci, co, n_convs):
    layers = []
    for i in range(n_convs):
        c_in = ci if i == 0 else co
        layers += [nn.Conv3d(c_in, co, 5, padding=2),
                   nn.GroupNorm(min(8, co), co),
                   nn.PReLU()]
    return nn.Sequential(*layers)


class VNetStage(nn.Module):
    """带残差的一 level。"""

    def __init__(self, ci, co, n_convs):
        super().__init__()
        self.body = _stage(ci, co, n_convs)
        self.short = nn.Conv3d(ci, co, 1) if ci != co else nn.Identity()

    def forward(self, x):
        return self.body(x) + self.short(x)


class VNet(nn.Module):
    def __init__(self, base=16):
        super().__init__()
        self.enc1 = VNetStage(1, base, 1)
        self.down1 = nn.Sequential(nn.Conv3d(base, base * 2, 2, 2), nn.PReLU())
        self.enc2 = VNetStage(base * 2, base * 2, 2)
        self.down2 = nn.Sequential(nn.Conv3d(base * 2, base * 4, 2, 2), nn.PReLU())
        self.enc3 = VNetStage(base * 4, base * 4, 2)

        self.up3 = nn.Sequential(nn.ConvTranspose3d(base * 4, base * 2, 2, 2), nn.PReLU())
        self.dec2 = VNetStage(base * 4, base * 2, 2)
        self.up2 = nn.Sequential(nn.ConvTranspose3d(base * 2, base, 2, 2), nn.PReLU())
        self.dec1 = VNetStage(base * 2, base, 1)
        self.out = nn.Conv3d(base, 1, 1)

    def forward(self, x):
        e1 = self.enc1(x)
        e2 = self.enc2(self.down1(e1))
        e3 = self.enc3(self.down2(e2))
        d2 = self.dec2(torch.cat([self.up3(e3), e2], 1))
        d1 = self.dec1(torch.cat([self.up2(d2), e1], 1))
        return self.out(d1)


def build_model(**kw):
    return VNet(**kw)


def main():
    from common.train import train_one_method
    res = train_one_method(build_model, NAME, FAMILY, notes=NOTES)
    print(res.to_row())


if __name__ == "__main__":
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
    main()
