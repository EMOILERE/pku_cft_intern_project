"""3D Transformer 公共 block：patch embedding + 标准 MHSA + Swin window MHSA。

保持轻量（32 dim / 2 head），2 epoch 内能训练。
"""
from __future__ import annotations
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class PatchEmbed3D(nn.Module):
    def __init__(self, in_ch: int, dim: int, patch=(2, 4, 4)):
        super().__init__()
        self.patch = patch
        self.proj = nn.Conv3d(in_ch, dim, kernel_size=patch, stride=patch)
        self.norm = nn.LayerNorm(dim)

    def forward(self, x):
        # x: (B, C, Z, Y, X) → (B, N, D), grid shape
        h = self.proj(x)
        B, D, z, y, xw = h.shape
        h = h.flatten(2).transpose(1, 2)  # (B, N, D)
        h = self.norm(h)
        return h, (z, y, xw)


class MHSA(nn.Module):
    def __init__(self, dim, n_heads=2, dropout=0.0):
        super().__init__()
        self.n_heads = n_heads
        self.qkv = nn.Linear(dim, dim * 3)
        self.proj = nn.Linear(dim, dim)
        self.scale = (dim // n_heads) ** -0.5

    def forward(self, x):
        B, N, D = x.shape
        qkv = self.qkv(x).reshape(B, N, 3, self.n_heads, D // self.n_heads)
        q, k, v = qkv.permute(2, 0, 3, 1, 4)
        att = (q @ k.transpose(-2, -1)) * self.scale
        att = att.softmax(-1)
        out = (att @ v).transpose(1, 2).reshape(B, N, D)
        return self.proj(out)


class TxBlock(nn.Module):
    def __init__(self, dim, n_heads=2, mlp_ratio=2.0):
        super().__init__()
        self.n1 = nn.LayerNorm(dim)
        self.attn = MHSA(dim, n_heads)
        self.n2 = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(
            nn.Linear(dim, int(dim * mlp_ratio)), nn.GELU(),
            nn.Linear(int(dim * mlp_ratio), dim),
        )

    def forward(self, x):
        x = x + self.attn(self.n1(x))
        x = x + self.mlp(self.n2(x))
        return x


def window_partition(x, ws):
    """x: (B, D, Z, Y, X) → (B*nWin, ws^3, D)"""
    B, D, Z, Y, X = x.shape
    x = x.view(B, D, Z // ws, ws, Y // ws, ws, X // ws, ws)
    x = x.permute(0, 2, 4, 6, 3, 5, 7, 1).contiguous()
    x = x.view(-1, ws ** 3, D)
    return x


def window_unpartition(x, ws, D, grid):
    """x: (B*nWin, ws^3, D) → (B, D, Z, Y, X)"""
    Z, Y, X = grid
    B = x.shape[0] // ((Z // ws) * (Y // ws) * (X // ws))
    x = x.view(B, Z // ws, Y // ws, X // ws, ws, ws, ws, D)
    x = x.permute(0, 7, 1, 4, 2, 5, 3, 6).contiguous()
    return x.view(B, D, Z, Y, X)


class SwinBlock(nn.Module):
    def __init__(self, dim, ws=2, n_heads=2, mlp_ratio=2.0, shift=False):
        super().__init__()
        self.ws = ws
        self.shift = shift
        self.n1 = nn.LayerNorm(dim)
        self.attn = MHSA(dim, n_heads)
        self.n2 = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(
            nn.Linear(dim, int(dim * mlp_ratio)), nn.GELU(),
            nn.Linear(int(dim * mlp_ratio), dim),
        )

    def forward(self, x_bdhwd, grid):
        # x_bdhwd: (B, D, Z, Y, X)
        B, D, Z, Y, X = x_bdhwd.shape
        h = x_bdhwd
        if self.shift:
            h = torch.roll(h, shifts=(-1, -1, -1), dims=(2, 3, 4))
        tokens = window_partition(h, self.ws)  # (B*nWin, ws^3, D)
        tokens = tokens + self.attn(self.n1(tokens))
        tokens = tokens + self.mlp(self.n2(tokens))
        h = window_unpartition(tokens, self.ws, D, (Z, Y, X))
        if self.shift:
            h = torch.roll(h, shifts=(1, 1, 1), dims=(2, 3, 4))
        return h


def tokens_to_grid(tokens, grid, dim):
    B = tokens.shape[0]
    z, y, x = grid
    return tokens.transpose(1, 2).reshape(B, dim, z, y, x)


def upsample_to(x, ref):
    return F.interpolate(x, size=ref.shape[-3:], mode="trilinear", align_corners=False)
