"""M07 · UNETR (Hatamizadeh 2022)
纯 ViT 做 3D 图像 encoder。整个体积切成 patch 后一路 transformer，在若干指定
层抽出中间 token 作为 U-Net 风格的 skip；CNN decoder 依次上采融合。
"""
from __future__ import annotations
import torch
import torch.nn as nn

from ._tf_blocks import PatchEmbed3D, TxBlock, tokens_to_grid, upsample_to

NAME = "UNETR"
FAMILY = "transformer"
NOTES = "纯 ViT encoder + 多层 skip；CNN decoder 融合。MONAI 主打模型。"


def deconv(ci, co):
    return nn.Sequential(
        nn.ConvTranspose3d(ci, co, 2, 2),
        nn.GroupNorm(min(8, co), co), nn.ReLU(True),
        nn.Conv3d(co, co, 3, padding=1),
        nn.GroupNorm(min(8, co), co), nn.ReLU(True),
    )


def project(dim, co):
    return nn.Sequential(
        nn.Conv3d(dim, co, 3, padding=1),
        nn.GroupNorm(min(8, co), co), nn.ReLU(True),
    )


class UNETR(nn.Module):
    def __init__(self, dim=48, depth=6, base=16, patch=(2, 4, 4)):
        super().__init__()
        self.patch_size = patch
        self.dim = dim
        self.patch_embed = PatchEmbed3D(1, dim, patch=patch)
        self.blocks = nn.ModuleList([TxBlock(dim, n_heads=2) for _ in range(depth)])
        self.skip_layers = [1, 3, 5]  # 抽 3 个中间层做 skip

        # 每个 skip 投影到对应 decoder 通道
        self.skip_proj = nn.ModuleList([project(dim, base * (2 ** i))
                                        for i in range(3)])
        self.bottleneck = project(dim, base * 8)

        self.up3 = deconv(base * 8, base * 4)
        self.mix3 = nn.Sequential(nn.Conv3d(base * 8, base * 4, 3, padding=1),
                                  nn.GroupNorm(8, base * 4), nn.ReLU(True))
        self.up2 = deconv(base * 4, base * 2)
        self.mix2 = nn.Sequential(nn.Conv3d(base * 4, base * 2, 3, padding=1),
                                  nn.GroupNorm(8, base * 2), nn.ReLU(True))
        self.up1 = deconv(base * 2, base)
        self.mix1 = nn.Sequential(nn.Conv3d(base * 2, base, 3, padding=1),
                                  nn.GroupNorm(min(8, base), base), nn.ReLU(True))
        self.out = nn.Sequential(nn.ConvTranspose3d(base, base, patch, patch),
                                 nn.Conv3d(base, 1, 1))

    def forward(self, x):
        tokens, grid = self.patch_embed(x)
        skips = []
        for i, blk in enumerate(self.blocks):
            tokens = blk(tokens)
            if i in self.skip_layers:
                g = tokens_to_grid(tokens, grid, self.dim)
                skips.append(g)
        bott = tokens_to_grid(tokens, grid, self.dim)
        z_s = [self.skip_proj[i](s) for i, s in enumerate(skips)]  # [s1,s2,s3]
        b = self.bottleneck(bott)

        h = self.up3(b)
        s3 = upsample_to(z_s[2], h)
        h = self.mix3(torch.cat([h, s3], 1))
        h = self.up2(h)
        s2 = upsample_to(z_s[1], h)
        h = self.mix2(torch.cat([h, s2], 1))
        h = self.up1(h)
        s1 = upsample_to(z_s[0], h)
        h = self.mix1(torch.cat([h, s1], 1))
        y = self.out(h)
        # 恢复到输入分辨率
        return upsample_to(y, x)


def build_model(**kw):
    return UNETR(**kw)


def main():
    from common.train import train_one_method
    res = train_one_method(build_model, NAME, FAMILY, notes=NOTES)
    print(res.to_row())


if __name__ == "__main__":
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
    main()
