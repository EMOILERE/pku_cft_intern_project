"""M11 · SegMamba (Xing 2024)
在编码器每一层的 conv block 之间都插入 Tri-orientated Mamba (TOM)：把体积
按 axial / coronal / sagittal 三个方向分别展平走 Bi-Mamba 再融合，专门为 3D
医学体量身设计。这里为速度做减法：只在两个更粗的尺度插 TOM。
"""
from __future__ import annotations
import torch
import torch.nn as nn

from ._mamba_blocks import BiMambaBlock

NAME = "SegMamba"
FAMILY = "mamba"
NOTES = "多尺度 encoder + Tri-orientated Mamba (TOM)。3D 专属方向融合。"


def cb(ci, co):
    return nn.Sequential(
        nn.Conv3d(ci, co, 3, padding=1), nn.GroupNorm(min(8, co), co), nn.ReLU(True),
    )


class TOM(nn.Module):
    """三向 Mamba：沿 Z、Y、X 分别 flatten → Bi-Mamba → 相加。"""

    def __init__(self, dim, d_state=8):
        super().__init__()
        self.m_z = BiMambaBlock(dim, d_state=d_state)
        self.m_y = BiMambaBlock(dim, d_state=d_state)
        self.m_x = BiMambaBlock(dim, d_state=d_state)
        self.fuse = nn.Conv3d(dim, dim, 1)

    def forward(self, x):
        # x: (B, C, Z, Y, X)
        B, C, Z, Y, X = x.shape
        # 沿 Z：把每个 (y,x) 位置当作 batch，Z 作序列
        z_seq = x.permute(0, 3, 4, 2, 1).reshape(B * Y * X, Z, C)
        z_seq = self.m_z(z_seq).reshape(B, Y, X, Z, C).permute(0, 4, 3, 1, 2)
        # 沿 Y
        y_seq = x.permute(0, 2, 4, 3, 1).reshape(B * Z * X, Y, C)
        y_seq = self.m_y(y_seq).reshape(B, Z, X, Y, C).permute(0, 4, 1, 3, 2)
        # 沿 X
        x_seq = x.permute(0, 2, 3, 4, 1).reshape(B * Z * Y, X, C)
        x_seq = self.m_x(x_seq).reshape(B, Z, Y, X, C).permute(0, 4, 1, 2, 3)
        return self.fuse(z_seq + y_seq + x_seq) + x


class SegMamba(nn.Module):
    def __init__(self, base=16, d_state=8):
        super().__init__()
        self.enc1 = cb(1, base)
        self.enc2 = nn.Sequential(cb(base, base * 2), TOM(base * 2, d_state))
        self.enc3 = nn.Sequential(cb(base * 2, base * 4), TOM(base * 4, d_state))
        self.pool = nn.MaxPool3d(2)

        self.up3 = nn.ConvTranspose3d(base * 4, base * 2, 2, 2)
        self.dec2 = cb(base * 4, base * 2)
        self.up2 = nn.ConvTranspose3d(base * 2, base, 2, 2)
        self.dec1 = cb(base * 2, base)
        self.out = nn.Conv3d(base, 1, 1)

    def forward(self, x):
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        d2 = self.dec2(torch.cat([self.up3(e3), e2], 1))
        d1 = self.dec1(torch.cat([self.up2(d2), e1], 1))
        return self.out(d1)


def build_model(**kw):
    return SegMamba(**kw)


def main():
    from common.train import train_one_method
    res = train_one_method(build_model, NAME, FAMILY, notes=NOTES)
    print(res.to_row())


if __name__ == "__main__":
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
    main()
