"""M01 · UNet3D
经典 3D U-Net：3 层 encoder-decoder，双 3x3x3 conv + GroupNorm。是所有 3D 医学
分割的 baseline，Cicek 2016。
"""
from __future__ import annotations
import torch.nn as nn
import torch
import torch.nn.functional as F

NAME = "UNet3D"
FAMILY = "cnn"
NOTES = "经典3D U-Net (Cicek 2016)。3层encoder-decoder + skip。"


def conv_block(ci, co):
    return nn.Sequential(
        nn.Conv3d(ci, co, 3, padding=1),
        nn.GroupNorm(min(8, co), co),
        nn.ReLU(inplace=True),
        nn.Conv3d(co, co, 3, padding=1),
        nn.GroupNorm(min(8, co), co),
        nn.ReLU(inplace=True),
    )


class UNet3D(nn.Module):
    def __init__(self, base=16, in_ch=1, out_ch=1):
        super().__init__()
        self.enc1 = conv_block(in_ch, base)
        self.enc2 = conv_block(base, base * 2)
        self.enc3 = conv_block(base * 2, base * 4)
        self.pool = nn.MaxPool3d(2)
        self.up3 = nn.ConvTranspose3d(base * 4, base * 2, 2, 2)
        self.dec2 = conv_block(base * 4, base * 2)
        self.up2 = nn.ConvTranspose3d(base * 2, base, 2, 2)
        self.dec1 = conv_block(base * 2, base)
        self.out = nn.Conv3d(base, out_ch, 1)

    def forward(self, x):
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        d2 = self.dec2(torch.cat([self.up3(e3), e2], 1))
        d1 = self.dec1(torch.cat([self.up2(d2), e1], 1))
        return self.out(d1)


def build_model(**kw):
    return UNet3D(**kw)


def main():
    from common.train import train_one_method
    res = train_one_method(build_model, NAME, FAMILY, notes=NOTES)
    print(res.to_row())


if __name__ == "__main__":
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
    main()
