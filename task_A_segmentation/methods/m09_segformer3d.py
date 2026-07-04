"""M09 · SegFormer 3D (Xie 2021, 3D 版本)
层级 Transformer encoder (Mix-Transformer) + 全 MLP decoder。特点：
- overlapping patch embed（3D 版：stride < kernel 的 conv）
- efficient self-attention (spatial reduction)
- decoder 不用 skip，只把各 stage 特征上采到同分辨率后 concat → MLP → out
"""
from __future__ import annotations
import torch
import torch.nn as nn
import torch.nn.functional as F


NAME = "SegFormer3D"
FAMILY = "transformer"
NOTES = "MiT 层级 + 全 MLP decoder。SR-attention 降复杂度。"


class OverlapPatchEmbed3D(nn.Module):
    def __init__(self, ci, co, kernel=3, stride=2):
        super().__init__()
        self.proj = nn.Conv3d(ci, co, kernel, stride, padding=kernel // 2)
        self.norm = nn.GroupNorm(min(8, co), co)

    def forward(self, x):
        return self.norm(self.proj(x))


class SRAttention(nn.Module):
    """spatial-reduction attention: key/value 先下采后再算 attn。"""

    def __init__(self, dim, n_heads=2, sr=2):
        super().__init__()
        self.n_heads = n_heads
        self.q = nn.Linear(dim, dim)
        self.kv = nn.Linear(dim, dim * 2)
        self.proj = nn.Linear(dim, dim)
        self.sr = nn.Conv3d(dim, dim, sr, sr) if sr > 1 else nn.Identity()
        self.sr_norm = nn.LayerNorm(dim) if sr > 1 else nn.Identity()
        self.scale = (dim // n_heads) ** -0.5

    def forward(self, x, grid):
        B, N, D = x.shape
        z, y, xw = grid
        q = self.q(x).reshape(B, N, self.n_heads, D // self.n_heads).transpose(1, 2)
        if isinstance(self.sr, nn.Conv3d):
            x_s = x.transpose(1, 2).reshape(B, D, z, y, xw)
            x_s = self.sr(x_s).flatten(2).transpose(1, 2)
            x_s = self.sr_norm(x_s)
        else:
            x_s = x
        kv = self.kv(x_s).reshape(x_s.shape[0], x_s.shape[1], 2, self.n_heads, D // self.n_heads)
        k, v = kv.permute(2, 0, 3, 1, 4)
        att = (q @ k.transpose(-2, -1)) * self.scale
        att = att.softmax(-1)
        out = (att @ v).transpose(1, 2).reshape(B, N, D)
        return self.proj(out)


class MiTBlock(nn.Module):
    def __init__(self, dim, sr=2, n_heads=2, mlp_ratio=2.0):
        super().__init__()
        self.n1 = nn.LayerNorm(dim)
        self.attn = SRAttention(dim, n_heads, sr)
        self.n2 = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(
            nn.Linear(dim, int(dim * mlp_ratio)), nn.GELU(),
            nn.Linear(int(dim * mlp_ratio), dim),
        )

    def forward(self, x_bdhw, grid):
        B, D, z, y, xw = x_bdhw.shape
        x = x_bdhw.flatten(2).transpose(1, 2)
        x = x + self.attn(self.n1(x), grid)
        x = x + self.mlp(self.n2(x))
        return x.transpose(1, 2).reshape(B, D, z, y, xw)


class SegFormer3D(nn.Module):
    def __init__(self, dims=(16, 32, 48), sr=(2, 2, 1), depth=(1, 1, 1)):
        super().__init__()
        self.pe1 = OverlapPatchEmbed3D(1, dims[0], kernel=3, stride=2)
        self.blk1 = nn.ModuleList([MiTBlock(dims[0], sr=sr[0]) for _ in range(depth[0])])

        self.pe2 = OverlapPatchEmbed3D(dims[0], dims[1], kernel=3, stride=2)
        self.blk2 = nn.ModuleList([MiTBlock(dims[1], sr=sr[1]) for _ in range(depth[1])])

        self.pe3 = OverlapPatchEmbed3D(dims[1], dims[2], kernel=3, stride=2)
        self.blk3 = nn.ModuleList([MiTBlock(dims[2], sr=sr[2]) for _ in range(depth[2])])

        # 全 MLP decoder：把三个 stage 上采到最粗一级、拼起来、MLP → out
        self.proj1 = nn.Conv3d(dims[0], 32, 1)
        self.proj2 = nn.Conv3d(dims[1], 32, 1)
        self.proj3 = nn.Conv3d(dims[2], 32, 1)
        self.fuse = nn.Sequential(nn.Conv3d(96, 32, 1), nn.GroupNorm(8, 32), nn.ReLU(True))
        self.out = nn.Conv3d(32, 1, 1)

    def _run(self, x, pe, blocks):
        h = pe(x)
        grid = h.shape[-3:]
        for blk in blocks:
            h = blk(h, grid)
        return h

    def forward(self, x):
        f1 = self._run(x, self.pe1, self.blk1)
        f2 = self._run(f1, self.pe2, self.blk2)
        f3 = self._run(f2, self.pe3, self.blk3)
        ref = f1
        p1 = self.proj1(f1)
        p2 = F.interpolate(self.proj2(f2), size=ref.shape[-3:], mode="trilinear", align_corners=False)
        p3 = F.interpolate(self.proj3(f3), size=ref.shape[-3:], mode="trilinear", align_corners=False)
        h = self.fuse(torch.cat([p1, p2, p3], 1))
        h = F.interpolate(h, size=x.shape[-3:], mode="trilinear", align_corners=False)
        return self.out(h)


def build_model(**kw):
    return SegFormer3D(**kw)


def main():
    from common.train import train_one_method
    res = train_one_method(build_model, NAME, FAMILY, notes=NOTES)
    print(res.to_row())


if __name__ == "__main__":
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
    main()
