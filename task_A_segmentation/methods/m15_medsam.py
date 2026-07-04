"""M15 · MedSAM-3D adapter (Ma 2024)
思路：把 SAM 的 image encoder 视作一个能吃多通道 (image + prompt) 的骨干；
prompt 用 bbox mask 通道注入。这里用一个简化的 3D CNN 编码器 + 交叉注入 prompt
的 head 来模拟 SAM 的 "prompt-conditioned" 分割。

关键设计：模型输入 (image 1 ch + prompt 1 ch)，2-channel。common.train 的
prompt_mode='bbox' 会自动把 GT bbox 灌进 prompt 通道。
"""
from __future__ import annotations
import torch
import torch.nn as nn

from ._tf_blocks import PatchEmbed3D, TxBlock, tokens_to_grid, upsample_to

NAME = "MedSAM-3D"
FAMILY = "prompt"
NOTES = "SAM 风格：ViT encoder + prompt(bbox) 通道；prompt-conditioned mask 解码。"


def cb(ci, co):
    return nn.Sequential(
        nn.Conv3d(ci, co, 3, padding=1), nn.GroupNorm(min(8, co), co), nn.ReLU(True),
    )


class MedSAM3D(nn.Module):
    def __init__(self, dim=48, depth=4, base=16, patch=(2, 4, 4)):
        super().__init__()
        # 输入 2 通道：image + prompt (bbox)
        self.patch_embed = PatchEmbed3D(2, dim, patch=patch)
        self.blocks = nn.ModuleList([TxBlock(dim, n_heads=2) for _ in range(depth)])
        # 一个 prompt token（把 prompt channel 池化成向量）作为 [CLS]
        self.prompt_proj = nn.Conv3d(1, dim, kernel_size=patch, stride=patch)
        # mask decoder: 2 层 upconv
        self.up1 = nn.Sequential(nn.ConvTranspose3d(dim, base * 2, 2, 2),
                                 nn.GroupNorm(8, base * 2), nn.ReLU(True))
        self.up2 = nn.Sequential(nn.ConvTranspose3d(base * 2, base, 2, 2),
                                 nn.GroupNorm(min(8, base), base), nn.ReLU(True))
        self.head = nn.Sequential(nn.ConvTranspose3d(base, base, patch, patch),
                                  nn.Conv3d(base, 1, 1))

    def forward(self, x):
        # x: (B, 2, Z, Y, X)  channel0=image, channel1=prompt
        tokens, grid = self.patch_embed(x)  # (B, N, D)
        # prompt-conditioning：把 prompt 特征加到所有 token 上（简化的 prompt token）
        prompt_feat = self.prompt_proj(x[:, 1:2])            # (B, D, z, y, xw)
        prompt_pool = prompt_feat.mean(dim=(2, 3, 4))         # (B, D)
        tokens = tokens + prompt_pool.unsqueeze(1)
        for blk in self.blocks:
            tokens = blk(tokens)
        h = tokens_to_grid(tokens, grid, tokens.shape[-1])
        h = self.up1(h); h = self.up2(h)
        y = self.head(h)
        return upsample_to(y, x)


def build_model(**kw):
    return MedSAM3D(**kw)


def main():
    from common.train import train_one_method
    res = train_one_method(build_model, NAME, FAMILY, notes=NOTES,
                            prompt_mode="bbox")
    print(res.to_row())


if __name__ == "__main__":
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
    main()
