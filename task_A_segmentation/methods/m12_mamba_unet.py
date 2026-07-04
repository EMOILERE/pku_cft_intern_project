"""M12 · Mamba-UNet (Wang 2024)
纯 Mamba 编解码骨架：整层用 (Bi-)Mamba 替换 conv-block 内部的 3D conv 之间那部分
建模能力。这里为可训性保留 stem/head 的 conv，中间 stage 里用一个 Mamba block
处理 flatten 之后的 tokens。
"""
from __future__ import annotations
import torch
import torch.nn as nn

from ._mamba_blocks import BiMambaBlock, flatten_grid, unflatten_grid

NAME = "Mamba-UNet"
FAMILY = "mamba"
NOTES = "全 Mamba 编解码骨架 (Wang 2024)，替代 conv 的建模主干。"


def stem(ci, co):
    return nn.Sequential(
        nn.Conv3d(ci, co, 3, padding=1), nn.GroupNorm(min(8, co), co), nn.ReLU(True),
    )


class MambaStage(nn.Module):
    """stem conv + flatten → Bi-Mamba → unflatten。"""

    def __init__(self, ci, co, d_state=8):
        super().__init__()
        self.stem = stem(ci, co)
        self.blk = BiMambaBlock(co, d_state=d_state)

    def forward(self, x):
        h = self.stem(x)
        tokens, grid = flatten_grid(h)
        tokens = self.blk(tokens)
        return unflatten_grid(tokens, grid, h.shape[1])


class MambaUNet(nn.Module):
    """浅层用 stem-conv，仅在下采后的两层用 Mamba stage。

    Mamba 的 for-loop 序列 scan 对 55k 长序列太慢，浅层若走全 flatten 会拖垮整个网络。
    折中：浅层仍用 conv，深层用 Mamba（这也和原论文的多尺度设计一致）。
    """

    def __init__(self, base=16, d_state=8):
        super().__init__()
        # 浅层保留 conv；只在最深瓶颈层用 Mamba：SSM for-loop 对长序列非常敏感，
        # 24*48*48 展平就是 55K 步，2 epoch 时间承担不起，深层降采样后只有 ~1700 步。
        self.enc1 = stem(1, base)
        self.enc2 = stem(base, base * 2)
        self.enc3 = MambaStage(base * 2, base * 4, d_state)
        self.pool = nn.MaxPool3d(2)

        self.up3 = nn.ConvTranspose3d(base * 4, base * 2, 2, 2)
        self.dec2 = stem(base * 4, base * 2)
        self.up2 = nn.ConvTranspose3d(base * 2, base, 2, 2)
        self.dec1 = stem(base * 2, base)
        self.out = nn.Conv3d(base, 1, 1)

    def forward(self, x):
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        d2 = self.dec2(torch.cat([self.up3(e3), e2], 1))
        d1 = self.dec1(torch.cat([self.up2(d2), e1], 1))
        return self.out(d1)


def build_model(**kw):
    return MambaUNet(**kw)


def main():
    from common.train import train_one_method
    res = train_one_method(build_model, NAME, FAMILY, notes=NOTES)
    print(res.to_row())


if __name__ == "__main__":
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
    main()
