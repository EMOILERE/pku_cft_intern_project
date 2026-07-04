"""大规模 5D I/O：分块 Zarr 存储。

PetaKit5D 用 Zarr / Bio-Formats 5D array 作为工作格式：
    shape = (T, C, Z, Y, X)
    chunk = (1, 1, cz, cy, cx)   -- 每块可独立读写
适合 PB 级数据，因为：
  - 每个 chunk 单独放硬盘一个文件，任意 (t, c, z-block, y-block, x-block) 都能 O(1) 访问
  - 多进程/多机可以并行写不同 chunk
  - 支持透明压缩 (blosc/zstd)

本模块用 zarr v2 API 演示这一切。如果环境没有 zarr，则退化到 numpy .npz。
"""
from __future__ import annotations
import os
from pathlib import Path
from typing import Tuple

import numpy as np

try:
    import zarr
    HAS_ZARR = True
except ImportError:
    HAS_ZARR = False


def create_5d_store(path: str, shape=(1, 1, 128, 512, 512),
                    chunk=(1, 1, 64, 256, 256), dtype="float32"):
    """创建 5D (T, C, Z, Y, X) chunked store。"""
    if HAS_ZARR:
        store = zarr.open(path, mode="w", shape=shape, chunks=chunk, dtype=dtype)
        return store
    # 退化：整块 npy 内存
    return np.zeros(shape, dtype=dtype)


def write_tile(store, tile: np.ndarray, t: int, c: int,
               z_off: int, y_off: int, x_off: int):
    """把一个 tile 写入指定位置。"""
    Z, Y, X = tile.shape
    if HAS_ZARR and hasattr(store, "shape"):  # zarr
        store[t, c, z_off:z_off + Z, y_off:y_off + Y, x_off:x_off + X] = tile
    else:  # numpy
        store[t, c, z_off:z_off + Z, y_off:y_off + Y, x_off:x_off + X] = tile


def read_chunk(store, t: int, c: int, z_range, y_range, x_range) -> np.ndarray:
    zs, ze = z_range; ys, ye = y_range; xs, xe = x_range
    return np.asarray(store[t, c, zs:ze, ys:ye, xs:xe])


def storage_info(path: str) -> dict:
    """报告磁盘占用（zarr 目录里每个 chunk 是一个文件）。"""
    p = Path(path)
    if not p.exists():
        return {"exists": False}
    n_files = 0
    total = 0
    for f in p.rglob("*"):
        if f.is_file():
            n_files += 1
            total += f.stat().st_size
    return {"exists": True, "n_files": n_files, "total_MB": total / 1e6}
