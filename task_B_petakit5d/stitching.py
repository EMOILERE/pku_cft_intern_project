"""3D tile stitching：MIST-风格的位姿粗对齐 + 邻接对细优化 + 融合。

pipeline：
  1. 每个 tile 有一个粗糙的名义坐标（motor stage 记录，含误差）
  2. 对每对重叠邻居：在重叠区做 3D phase correlation → 得到 (dz, dy, dx) 偏移
  3. 用最小二乘全局优化：min Σ ||T_i - T_j - offset_ij||²，把成对偏移转为绝对位姿
  4. 融合：cosine blending 在重叠区做加权平均

数据规模保持很小（4 个 tile），演示核心思路而非高性能。
"""
from __future__ import annotations
from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np
from scipy.fft import fftn, ifftn


@dataclass
class Tile:
    tid: int
    data: np.ndarray               # (Z, Y, X)
    nominal_pos: np.ndarray        # (3,) 粗糙位姿（stage 记录，可能有 ±3 px 误差）
    refined_pos: np.ndarray = None  # (3,) 优化后


def phase_correlate(a: np.ndarray, b: np.ndarray) -> Tuple[np.ndarray, float]:
    """3D phase correlation。返回 (offset, confidence)。offset = a 相对 b 的位移。"""
    A = fftn(a); B = fftn(b)
    R = A * np.conj(B); R /= (np.abs(R) + 1e-9)
    r = np.real(ifftn(R))
    peak = np.unravel_index(np.argmax(r), r.shape)
    off = np.array(peak, dtype=float)
    # 折叠到 [-N/2, N/2)
    for k in range(3):
        if off[k] > r.shape[k] / 2:
            off[k] -= r.shape[k]
    conf = float(r.max())
    return off, conf


def overlap_region(t1: Tile, t2: Tile) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """把 t1, t2 按 nominal_pos crop 出重叠区。返回 (crop1, crop2, off_hint)。

    简化：只支持相同 shape 的 tile，取 bbox 交集。
    """
    d = t2.nominal_pos - t1.nominal_pos  # (dz, dy, dx)
    # t1 中 crop：从 max(0, d) 开始，长度为 min(shape - |d|)
    s1 = np.maximum(0, d).astype(int)
    s2 = np.maximum(0, -d).astype(int)
    length = np.minimum(t1.data.shape, t2.data.shape) - np.abs(d).astype(int)
    length = np.maximum(length, 0)
    if np.any(length <= 4):
        return None, None, None
    c1 = t1.data[s1[0]:s1[0] + length[0],
                 s1[1]:s1[1] + length[1],
                 s1[2]:s1[2] + length[2]]
    c2 = t2.data[s2[0]:s2[0] + length[0],
                 s2[1]:s2[1] + length[1],
                 s2[2]:s2[2] + length[2]]
    return c1, c2, d


def refine_pairwise(tiles: List[Tile]) -> Dict[Tuple[int, int], np.ndarray]:
    """对每对有重叠的 tile 跑 phase correlation。"""
    pair_offsets = {}
    for i, ti in enumerate(tiles):
        for j, tj in enumerate(tiles):
            if j <= i:
                continue
            c1, c2, hint = overlap_region(ti, tj)
            if c1 is None:
                continue
            corr_off, conf = phase_correlate(c1, c2)
            # tj 相对 ti 的偏移 = hint + corr_off
            pair_offsets[(i, j)] = (hint + corr_off, conf)
    return pair_offsets


def solve_global_positions(tiles: List[Tile],
                            pair_offsets: Dict[Tuple[int, int], np.ndarray]
                            ) -> np.ndarray:
    """最小二乘：min Σ ||p_j - p_i - off_ij||²，固定 p_0 = tiles[0].nominal_pos。"""
    n = len(tiles)
    # 为每个 tile 3 个坐标各写一个方程组
    # 建 A x = b, x 是 3n 维（先按坐标分维再解）
    positions = np.zeros((n, 3), dtype=np.float32)
    for axis in range(3):
        rows_A, rows_b = [], []
        # 锚定 tile 0
        A0 = np.zeros(n); A0[0] = 1
        rows_A.append(A0); rows_b.append(tiles[0].nominal_pos[axis])
        for (i, j), (off, conf) in pair_offsets.items():
            r = np.zeros(n); r[j] = 1; r[i] = -1
            rows_A.append(r); rows_b.append(off[axis])
        A = np.stack(rows_A); b = np.array(rows_b, dtype=np.float32)
        x, *_ = np.linalg.lstsq(A, b, rcond=None)
        positions[:, axis] = x
    for t, p in zip(tiles, positions):
        t.refined_pos = p
    return positions


def cosine_blend_weight(shape: Tuple[int, int, int]) -> np.ndarray:
    """一个 tile 的边缘平滑权重：三方向 raised-cosine。"""
    def _w(n):
        x = np.arange(n)
        return 0.5 * (1 - np.cos(2 * np.pi * (x + 0.5) / n))
    Z, Y, X = shape
    w = _w(Z)[:, None, None] * _w(Y)[None, :, None] * _w(X)[None, None, :]
    return w.astype(np.float32)


def fuse(tiles: List[Tile], canvas_shape: Tuple[int, int, int]) -> np.ndarray:
    """按 refined_pos 融合。canvas 已 pre-computed；返回 float32 图。"""
    canvas = np.zeros(canvas_shape, dtype=np.float32)
    wsum = np.zeros(canvas_shape, dtype=np.float32)
    w = cosine_blend_weight(tiles[0].data.shape)
    for t in tiles:
        p = np.round(t.refined_pos).astype(int)
        p = np.maximum(p, 0)
        Z, Y, X = t.data.shape
        z0, y0, x0 = p
        z1 = min(z0 + Z, canvas_shape[0])
        y1 = min(y0 + Y, canvas_shape[1])
        x1 = min(x0 + X, canvas_shape[2])
        dz, dy, dx = z1 - z0, y1 - y0, x1 - x0
        canvas[z0:z1, y0:y1, x0:x1] += t.data[:dz, :dy, :dx] * w[:dz, :dy, :dx]
        wsum[z0:z1, y0:y1, x0:x1] += w[:dz, :dy, :dx]
    return canvas / np.maximum(wsum, 1e-6)
