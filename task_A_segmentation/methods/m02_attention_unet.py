"""M02 · Attention U-Net (Oktay 2018)
在 skip connection 上加 attention gate：解码端把 encoder 特征逐通道加权，抑制
背景响应。对小病灶/纤细结构友好。
"""
from __future__ import annotations
import torch
import torch.nn as nn

NAME = "AttentionUNet"
FAMILY = "cnn"
NOTES = "U-Net + attention gate on skip (Oktay 2018)。对小病灶友好。"


def cb(ci, co):
    return nn.Sequential(
        nn.Conv3d(ci, co, 3, padding=1), nn.GroupNorm(min(8, co), co), nn.ReLU(True),
        nn.Conv3d(co, co, 3, padding=1), nn.GroupNorm(min(8, co), co), nn.ReLU(True),
    )


class AttentionGate(nn.Module):
    """标准 additive attention gate：Wg(gate) + Wx(skip) → ψ → sigmoid → 与 skip 相乘。"""

    def __init__(self, g_ch, x_ch, inter):
        super().__init__()
        self.Wg = nn.Conv3d(g_ch, inter, 1)
        self.Wx = nn.Conv3d(x_ch, inter, 1)
        self.psi = nn.Sequential(nn.Conv3d(inter, 1, 1), nn.Sigmoid())

    def forward(self, g, x):
        gy = self.Wg(g); xy = self.Wx(x)
        att = self.psi(torch.relu(gy + xy))
        return x * att


class AttentionUNet3D(nn.Module):
    def __init__(self, base=16):
        super().__init__()
        self.enc1 = cb(1, base)
        self.enc2 = cb(base, base * 2)
        self.enc3 = cb(base * 2, base * 4)
        self.pool = nn.MaxPool3d(2)
        self.up3 = nn.ConvTranspose3d(base * 4, base * 2, 2, 2)
        self.att3 = AttentionGate(base * 2, base * 2, base)
        self.dec2 = cb(base * 4, base * 2)
        self.up2 = nn.ConvTranspose3d(base * 2, base, 2, 2)
        self.att2 = AttentionGate(base, base, base // 2)
        self.dec1 = cb(base * 2, base)
        self.out = nn.Conv3d(base, 1, 1)

    def forward(self, x):
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        u3 = self.up3(e3)
        e2a = self.att3(u3, e2)
        d2 = self.dec2(torch.cat([u3, e2a], 1))
        u2 = self.up2(d2)
        e1a = self.att2(u2, e1)
        d1 = self.dec1(torch.cat([u2, e1a], 1))
        return self.out(d1)


def build_model(**kw):
    return AttentionUNet3D(**kw)


def main():
    from common.train import train_one_method
    res = train_one_method(build_model, NAME, FAMILY, notes=NOTES)
    print(res.to_row())


if __name__ == "__main__":
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
    main()
