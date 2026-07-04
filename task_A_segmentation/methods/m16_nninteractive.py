"""M16 · nnInteractive click-based (Isensee 2025, arXiv 2503.08373)
交互式分割：接受"点击点"作为 prompt。核心思路——每一步用户点击一个位置，
系统更新一个"点击图" (前景点 + 背景点)，与图像和上一步 prediction 一起送入
网络，输出新的 mask。这里做**一步交互**的简化版：只支持"1 个前景点击"。

数据接口：从 GT 里采一个前景中心的 Gaussian 作为 point prompt channel。
"""
from __future__ import annotations
import torch
import torch.nn as nn

NAME = "nnInteractive"
FAMILY = "prompt"
NOTES = "点击式交互分割（Isensee 2025）。输入 image + click Gaussian channel。"


def cb(ci, co):
    return nn.Sequential(
        nn.Conv3d(ci, co, 3, padding=1), nn.GroupNorm(min(8, co), co), nn.ReLU(True),
        nn.Conv3d(co, co, 3, padding=1), nn.GroupNorm(min(8, co), co), nn.ReLU(True),
    )


class NNInteractive3D(nn.Module):
    """输入 2 通道 (image + click Gaussian)，输出前景 mask。

    以 residual U-Net 为 backbone（对应论文里 "nnU-Net + interaction encoder"）。
    """

    def __init__(self, base=16):
        super().__init__()
        self.enc1 = cb(2, base)
        self.enc2 = cb(base, base * 2)
        self.enc3 = cb(base * 2, base * 4)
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
    return NNInteractive3D(**kw)


def main():
    from common.train import train_one_method
    res = train_one_method(build_model, NAME, FAMILY, notes=NOTES,
                            prompt_mode="point")
    print(res.to_row())


if __name__ == "__main__":
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
    main()
