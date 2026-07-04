"""合成 3D 显微成像数据。

模拟胞体 (blob) + 神经/血管样纤维 (curved filaments)，前向叠加 PSF 模糊、
低频背景不均匀、Poisson-Gaussian 噪声。可作为 15 种分割方法共同的 benchmark。
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import numpy as np
import torch
from scipy.ndimage import gaussian_filter, distance_transform_edt

DEFAULT_VOL: Tuple[int, int, int] = (24, 48, 48)  # (Z, Y, X), 小规模便于 2 epoch 跑通


def _random_fiber(mask: np.ndarray, rng: np.random.Generator) -> None:
    Z, Y, X = mask.shape
    p = np.array([rng.integers(3, Z - 3),
                  rng.integers(3, Y - 3),
                  rng.integers(3, X - 3)], dtype=np.float32)
    v = rng.normal(size=3)
    v /= np.linalg.norm(v) + 1e-6
    for _ in range(70):
        p = p + v * 0.6 + rng.normal(scale=0.18, size=3)
        v = v + rng.normal(scale=0.12, size=3)
        v /= np.linalg.norm(v) + 1e-6
        zi, yi, xi = int(p[0]), int(p[1]), int(p[2])
        if 0 <= zi < Z and 0 <= yi < Y and 0 <= xi < X:
            mask[zi, yi, xi] = 1.0


def _random_blob(mask: np.ndarray, rng: np.random.Generator) -> Tuple[int, int, int]:
    Z, Y, X = mask.shape
    cz = int(rng.integers(5, Z - 5))
    cy = int(rng.integers(6, Y - 6))
    cx = int(rng.integers(6, X - 6))
    rz = rng.uniform(2.0, 3.5)
    ry = rng.uniform(3.5, 5.5)
    rx = rng.uniform(3.5, 5.5)
    zz, yy, xx = np.indices(mask.shape, dtype=np.float32)
    ell = ((zz - cz) ** 2 / rz ** 2
           + (yy - cy) ** 2 / ry ** 2
           + (xx - cx) ** 2 / rx ** 2) < 1.0
    mask[ell] = 1.0
    return cz, cy, cx


def synth_microscopy_sample(
    vol_shape: Tuple[int, int, int] = DEFAULT_VOL,
    seed: int | None = None,
    return_instances: bool = False,
):
    """一个 (image, mask) 样本。

    Args:
        vol_shape: (Z, Y, X)
        seed: None 时用全局随机，否则可复现。
        return_instances: True 时额外返回胞体中心列表（供 StarDist/Cellpose/prompt 用）。

    Returns:
        image: float32 [0,1]  (Z, Y, X)
        mask:  float32 {0,1}  (Z, Y, X)  语义前景 mask
        （可选）centers: List[(cz, cy, cx)]
    """
    rng = np.random.default_rng(seed)
    m = np.zeros(vol_shape, dtype=np.float32)

    for _ in range(int(rng.integers(3, 6))):
        _random_fiber(m, rng)

    centers = []
    for _ in range(int(rng.integers(1, 4))):
        centers.append(_random_blob(m, rng))

    label = (m > 0.5).astype(np.float32)
    signal = gaussian_filter(m, sigma=(0.9, 1.1, 1.1))
    bg = gaussian_filter(rng.uniform(size=vol_shape), sigma=6) * 0.3
    signal = signal * rng.uniform(0.75, 1.25) + bg
    noisy = np.clip(signal + rng.normal(0, 0.06, vol_shape), 0, None).astype(np.float32)
    noisy = (noisy - noisy.min()) / (noisy.max() - noisy.min() + 1e-6)
    if return_instances:
        return noisy, label, centers
    return noisy, label


class SynthDataset(torch.utils.data.Dataset):
    """PyTorch Dataset：预生成一批样本缓存在内存。"""

    def __init__(self, n: int, vol_shape: Tuple[int, int, int] = DEFAULT_VOL,
                 base_seed: int = 0):
        self.samples = [
            synth_microscopy_sample(vol_shape=vol_shape, seed=base_seed + i)
            for i in range(n)
        ]

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, i):
        x, y = self.samples[i]
        # C=1, Z, Y, X
        return (torch.from_numpy(x)[None].float(),
                torch.from_numpy(y)[None].float())


def make_distance_map(mask: np.ndarray) -> np.ndarray:
    """StarDist 用：每个前景体素到最近背景的欧氏距离。"""
    return distance_transform_edt(mask > 0.5).astype(np.float32)


def make_flow_field(mask: np.ndarray) -> np.ndarray:
    """Cellpose 用：从每个前景像素指向"实例中心"的向量场。

    简化：整个前景视作一个实例，中心 = 质心；返回 (3, Z, Y, X) 的单位向量。
    """
    if mask.sum() < 1:
        return np.zeros((3,) + mask.shape, dtype=np.float32)
    zz, yy, xx = np.indices(mask.shape, dtype=np.float32)
    m = mask > 0.5
    cz = zz[m].mean(); cy = yy[m].mean(); cx = xx[m].mean()
    fz = (cz - zz) * m
    fy = (cy - yy) * m
    fx = (cx - xx) * m
    norm = np.sqrt(fz ** 2 + fy ** 2 + fx ** 2) + 1e-6
    return np.stack([fz / norm, fy / norm, fx / norm], axis=0).astype(np.float32)
