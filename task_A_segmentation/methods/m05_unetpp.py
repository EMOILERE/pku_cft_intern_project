"""M05 · UNet++ (Zhou 2018)
Nested / dense skip：把 encoder-decoder 之间的每一层都填满 conv block，形成
一个稠密的 skip 拓扑。桥接语义 gap，同时便于 deep supervision（这里不加 DS 头
以保持公平对比）。
"""
from __future__ import annotations
import torch
import torch.nn as nn
import torch.nn.functional as F

NAME = "UNet++"
FAMILY = "cnn"
NOTES = "UNet++ (Zhou 2018) 嵌套 dense skip。桥接编解码语义 gap。"


def cb(ci, co):
    return nn.Sequential(
        nn.Conv3d(ci, co, 3, padding=1), nn.GroupNorm(min(8, co), co), nn.ReLU(True),
        nn.Conv3d(co, co, 3, padding=1), nn.GroupNorm(min(8, co), co), nn.ReLU(True),
    )


class UNetPP3D(nn.Module):
    """3-level 版本，稠密 skip: X[i,j] = conv(cat(X[i,0..j-1], up(X[i+1, j-1])))"""

    def __init__(self, base=16):
        super().__init__()
        b = base
        # 主干 encoder 3 层
        self.x00 = cb(1, b)
        self.x10 = cb(b, b * 2)
        self.x20 = cb(b * 2, b * 4)
        self.pool = nn.MaxPool3d(2)
        # 嵌套 nodes
        self.x01 = cb(b + b * 2, b)          # X01 <- X00, up(X10)
        self.x11 = cb(b * 2 + b * 4, b * 2)  # X11 <- X10, up(X20)
        self.x02 = cb(b + b + b * 2, b)      # X02 <- X00, X01, up(X11)
        self.out = nn.Conv3d(b, 1, 1)

    def _up(self, x, ref):
        return F.interpolate(x, size=ref.shape[-3:], mode="trilinear", align_corners=False)

    def forward(self, x):
        x00 = self.x00(x)
        x10 = self.x10(self.pool(x00))
        x20 = self.x20(self.pool(x10))
        x01 = self.x01(torch.cat([x00, self._up(x10, x00)], 1))
        x11 = self.x11(torch.cat([x10, self._up(x20, x10)], 1))
        x02 = self.x02(torch.cat([x00, x01, self._up(x11, x00)], 1))
        return self.out(x02)


def build_model(**kw):
    return UNetPP3D(**kw)


def main():
    from common.train import train_one_method
    res = train_one_method(build_model, NAME, FAMILY, notes=NOTES)
    print(res.to_row())


if __name__ == "__main__":
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
    main()
