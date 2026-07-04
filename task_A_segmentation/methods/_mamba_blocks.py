"""简化版 Mamba (SSM / selective scan) block。

为了避免依赖 mamba-ssm CUDA kernel，这里用 PyTorch 手写一个 diagonal-state
S6-like selective scan。跟原版比：
    - 单向、单层 (方向性由外层组合成 4-向或 8-向)
    - 状态维度 d_state 默认 8
    - Δ, A, B, C 都是 input-dependent (selective)
    - 用 for-loop 沿序列递推 (慢但可微，只跑 2 epoch 足够)

对外接口：SelectiveSSM(dim=d) forward(x): x (B, N, D) → (B, N, D)
Bi-SSM 是简单地 flip 一次再叠加。
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class SelectiveSSM(nn.Module):
    """单向 diagonal S6-like scan（Mamba 的核心）。"""

    def __init__(self, dim, d_state=8, expand=1.0):
        super().__init__()
        self.dim = dim
        self.d_state = d_state
        inner = int(dim * expand)
        self.inner = inner
        self.in_proj = nn.Linear(dim, inner * 2)   # x, gate
        # A 是可学的负值对角
        self.A_log = nn.Parameter(torch.log(torch.arange(1, d_state + 1, dtype=torch.float32))
                                   .unsqueeze(0).expand(inner, -1).clone())
        # B, C, Δ 由输入投影（selective）
        self.x_proj = nn.Linear(inner, d_state * 2 + 1)  # → B (d), C (d), Δ (1)
        self.dt_bias = nn.Parameter(torch.zeros(inner))
        self.D = nn.Parameter(torch.ones(inner))
        self.out_proj = nn.Linear(inner, dim)

    def forward(self, x):
        # x: (B, N, D)
        B, N, D = x.shape
        xz = self.in_proj(x)  # (B, N, 2*inner)
        x_in, z = xz.chunk(2, dim=-1)  # each (B, N, inner)
        x_in = F.silu(x_in)

        params = self.x_proj(x_in)  # (B, N, 2*d_state + 1)
        Bp, Cp, dt = params.split([self.d_state, self.d_state, 1], dim=-1)
        dt = F.softplus(dt + self.dt_bias.mean())  # (B, N, 1) → broadcast

        A = -torch.exp(self.A_log)  # (inner, d_state)  <0

        # Simplified: 让所有 inner 通道共享 same Δ_t，减少 tensor 维度
        # h_t = exp(dt * A) * h_{t-1} + dt * B_t * x_t
        # y_t = C_t · h_t + D * x_t
        h = torch.zeros(B, self.inner, self.d_state, device=x.device, dtype=x.dtype)
        outs = []
        for t in range(N):
            dt_t = dt[:, t, 0].view(B, 1, 1)             # (B,1,1)
            A_t = torch.exp(dt_t * A.unsqueeze(0))       # (B, inner, d_state)
            B_t = Bp[:, t, :].unsqueeze(1)                # (B, 1, d_state)
            C_t = Cp[:, t, :].unsqueeze(1)                # (B, 1, d_state)
            x_t = x_in[:, t, :].unsqueeze(-1)             # (B, inner, 1)
            h = A_t * h + dt_t * B_t * x_t                # (B, inner, d_state)
            y_t = (h * C_t).sum(-1) + self.D * x_in[:, t, :]  # (B, inner)
            outs.append(y_t)
        y = torch.stack(outs, dim=1)                     # (B, N, inner)
        y = y * F.silu(z)                                 # gating
        return self.out_proj(y)


class MambaBlock(nn.Module):
    """LN + SSM + residual。"""

    def __init__(self, dim, d_state=8):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.ssm = SelectiveSSM(dim, d_state=d_state)

    def forward(self, x):
        return x + self.ssm(self.norm(x))


class BiMambaBlock(nn.Module):
    """双向：正向 + 反向。对 3D 显微图像展平序列后能建长程依赖。"""

    def __init__(self, dim, d_state=8):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.fwd = SelectiveSSM(dim, d_state=d_state)
        self.bwd = SelectiveSSM(dim, d_state=d_state)

    def forward(self, x):
        h = self.norm(x)
        y = self.fwd(h) + self.bwd(h.flip(1)).flip(1)
        return x + y


def flatten_grid(x):
    """(B, D, Z, Y, X) → (B, N, D), 记住 grid。"""
    B, D, z, y, xw = x.shape
    return x.flatten(2).transpose(1, 2), (z, y, xw)


def unflatten_grid(tokens, grid, D):
    z, y, xw = grid
    B = tokens.shape[0]
    return tokens.transpose(1, 2).reshape(B, D, z, y, xw)
