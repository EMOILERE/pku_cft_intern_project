"""M06 · TransUNet 3D (Chen 2021)
CNN encoder 走完低层特征，在瓶颈处插入若干 ViT block 做全局建模，然后 CNN
decoder 上采样并 skip connect 到高分辨编码特征。混合范式，全局-局部兼顾。
"""
from __future__ import annotations
import torch
import torch.nn as nn

from ._tf_blocks import PatchEmbed3D, TxBlock, tokens_to_grid, upsample_to

NAME = "TransUNet3D"
FAMILY = "transformer"
NOTES = "CNN 编码 + 瓶颈 ViT + CNN 解码。局部特征做完 patch 化后跑 self-attn。"


def cb(ci, co):
    return nn.Sequential(
        nn.Conv3d(ci, co, 3, padding=1), nn.GroupNorm(min(8, co), co), nn.ReLU(True),
        nn.Conv3d(co, co, 3, padding=1), nn.GroupNorm(min(8, co), co), nn.ReLU(True),
    )


class TransUNet3D(nn.Module):
    def __init__(self, base=16, tx_dim=64, tx_depth=2):
        super().__init__()
        self.enc1 = cb(1, base)
        self.enc2 = cb(base, base * 2)
        self.enc3 = cb(base * 2, base * 4)
        self.pool = nn.MaxPool3d(2)

        self.patch = PatchEmbed3D(base * 4, tx_dim, patch=(1, 2, 2))
        self.tx = nn.Sequential(*[TxBlock(tx_dim, n_heads=2) for _ in range(tx_depth)])
        self.tx_out = nn.Conv3d(tx_dim, base * 4, 1)

        self.up3 = nn.ConvTranspose3d(base * 4, base * 2, 2, 2)
        self.dec2 = cb(base * 4, base * 2)
        self.up2 = nn.ConvTranspose3d(base * 2, base, 2, 2)
        self.dec1 = cb(base * 2, base)
        self.out = nn.Conv3d(base, 1, 1)

    def forward(self, x):
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        # 瓶颈 transformer
        tokens, grid = self.patch(e3)
        tokens = self.tx(tokens)
        h = tokens_to_grid(tokens, grid, tokens.shape[-1])
        h = upsample_to(self.tx_out(h), e3) + e3
        # decoder
        d2 = self.dec2(torch.cat([self.up3(h), e2], 1))
        d1 = self.dec1(torch.cat([self.up2(d2), e1], 1))
        return self.out(d1)


def build_model(**kw):
    return TransUNet3D(**kw)


def main():
    from common.train import train_one_method
    res = train_one_method(build_model, NAME, FAMILY, notes=NOTES)
    print(res.to_row())


if __name__ == "__main__":
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
    main()
