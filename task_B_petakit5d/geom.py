"""几何重建：PetaKit5D 最核心的 combined deskew + rotate。

单次仿射 T = R · S · H：
    H 剪切：把 raw stack 的斜排布消掉
    S 各向异性缩放：把 z 采样步换算到 x-pixel 单位
    R 旋转：绕 y 轴转 -θ° 让样品坐标系对齐显微镜采集坐标系

关键设计：
    - 一次 pull-based resample，不产生任何中间体
    - 8-顶点法预算输出 AABB，避免 padding 浪费
    - 支持三种模式：two_step(参照) / combined / livelattice(swap-axis 变体)
"""
from __future__ import annotations
from dataclasses import dataclass

import numpy as np
from scipy.ndimage import affine_transform


@dataclass
class LLSMGeometry:
    theta_deg: float = 30.8
    dz_um: float = 0.4       # stage step
    dx_um: float = 0.104     # camera pixel

    @property
    def theta(self):
        return np.deg2rad(self.theta_deg)

    @property
    def shear_px(self):
        return self.dz_um * np.cos(self.theta) / self.dx_um

    @property
    def dz_per_slice_px(self):
        return self.dz_um * np.sin(self.theta) / self.dx_um


def orthogonal_to_raw(gt: np.ndarray, geo: LLSMGeometry, n_frames: int) -> np.ndarray:
    """前向：把正交 GT 体积变成 LLSM raw sheared stack (n_frames, Y, Xs)。"""
    Z, Y, X = gt.shape
    shear = geo.shear_px
    dz_px = geo.dz_per_slice_px
    out_x = X + int(np.ceil((n_frames - 1) * shear)) + 4
    raw = np.zeros((n_frames, Y, out_x), dtype=np.float32)
    yy, xx = np.indices((Y, out_x), dtype=np.float32)
    for s in range(n_frames):
        z_ortho = s * dz_px
        if not (0 <= z_ortho < Z - 1):
            continue
        z0 = int(np.floor(z_ortho)); w = z_ortho - z0
        plane = (1 - w) * gt[z0] + w * gt[z0 + 1]
        x_off = s * shear
        src_x = xx - x_off
        valid = (src_x >= 0) & (src_x < X - 1)
        sx0 = np.clip(src_x.astype(np.int32), 0, X - 2)
        sxw = np.clip(src_x - sx0, 0, 1)
        yi = yy.astype(np.int32)
        vals = ((1 - sxw) * plane[yi, sx0]
                + sxw * plane[yi, np.clip(sx0 + 1, 0, X - 1)])
        raw[s] = np.where(valid, vals, 0.0)
    return raw


def deskew_only(raw: np.ndarray, geo: LLSMGeometry) -> np.ndarray:
    """A. 传统两步的第一步：单纯 shear 消斜（有中间膨胀体积）。"""
    Nf, Y, Xs = raw.shape
    shear = geo.shear_px
    out_x = Xs + int(np.ceil((Nf - 1) * shear))
    out = np.zeros((Nf, Y, out_x), dtype=np.float32)
    for s in range(Nf):
        out[s] = affine_transform(
            raw[s], np.eye(2, dtype=np.float32),
            offset=np.array([0.0, -s * shear], dtype=np.float32),
            output_shape=(Y, out_x), order=1, mode="constant", cval=0.0,
        )
    return out


def two_step_reconstruct(raw: np.ndarray, geo: LLSMGeometry) -> np.ndarray:
    """A. 传统两步：deskew → rotate/scale。"""
    interm = deskew_only(raw, geo)
    Nf = raw.shape[0]
    dz_px = geo.dz_per_slice_px
    Nz_out = int(np.ceil(Nf * dz_px))
    M_inv = np.diag([1.0 / dz_px, 1.0, 1.0])
    return affine_transform(
        interm, M_inv, offset=(0, 0, 0),
        output_shape=(Nz_out, interm.shape[1], interm.shape[2]),
        order=1, mode="constant", cval=0.0,
    )


def combined_reconstruct(raw: np.ndarray, geo: LLSMGeometry) -> np.ndarray:
    """B. PetaKit5D 合并仿射 T = R · S · H：单次 pull-based resample。

    输出 AABB 用 8-顶点法计算；无中间体。
    """
    Nf, Y, Xs = raw.shape
    shear = geo.shear_px
    dz_px = geo.dz_per_slice_px
    # dst 坐标 → src 坐标：s = z/dz_px, y = y, x = x + (shear/dz_px)*z
    M_inv = np.array([
        [1.0 / dz_px, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [shear / dz_px, 0.0, 1.0],
    ], dtype=np.float32)
    # 8 顶点 → dst AABB
    corners_src = np.array([[s, y, x] for s in (0, Nf - 1)
                            for y in (0, Y - 1) for x in (0, Xs - 1)],
                           dtype=np.float32)
    dst = np.stack([corners_src[:, 0] * dz_px,
                    corners_src[:, 1],
                    corners_src[:, 2] + corners_src[:, 0] * shear], axis=1)
    lo = np.floor(dst.min(0)).astype(int)
    hi = np.ceil(dst.max(0)).astype(int) + 1
    out_shape = tuple((hi - lo).tolist())
    offset = M_inv @ lo.astype(np.float32)
    return affine_transform(
        raw, M_inv, offset=offset,
        output_shape=out_shape, order=1, mode="constant", cval=0.0,
    )


def livelattice_reconstruct(raw: np.ndarray, geo: LLSMGeometry) -> np.ndarray:
    """C. LiveLattice 变体：先做零成本 axis-swap，再走 combined。"""
    swapped = np.swapaxes(raw, 0, 2)
    return combined_reconstruct(np.swapaxes(swapped, 0, 2), geo)
