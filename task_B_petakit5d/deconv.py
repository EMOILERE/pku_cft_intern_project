"""反卷积模块：Wiener → RL → WB backprojector → OMW（阮雄涛 2024）。

RL 迭代通式：
    f_{k+1} = f_k · [ p_back  ⊛  g / (p_forward ⊛ f_k) ]

反投影器决定"这属于哪一代"：
    经典 RL:  p_back̂ = conj(H)                          (Poisson MLE)
    Wiener:  p_back̂ = conj(H) / (|H|² + α)             (Guo 2020 backproj)
    OMW:     p_back̂ = conj(H) / (|H|² + α) · M_hull    (Ruan 2024)

M_hull 是 OTF 支撑的软 mask，对 lattice light-sheet 的多瓣 OTF 才显得贵。
"""
from __future__ import annotations

import numpy as np
from scipy.fft import fftn, ifftn, fftshift


def anisotropic_psf(shape=(48, 96, 96), sig_z=6.0, sig_xy=2.2):
    """典型 LLSM PSF：轴向拉长（雪茄）+ 横向紧。"""
    zz, yy, xx = np.indices(shape, dtype=np.float32)
    Z, Y, X = shape
    p = np.exp(-((zz - Z / 2) ** 2 / (2 * sig_z ** 2)
                 + (yy - Y / 2) ** 2 / (2 * sig_xy ** 2)
                 + (xx - X / 2) ** 2 / (2 * sig_xy ** 2)))
    return p / p.sum()


def psf_to_otf(psf: np.ndarray) -> np.ndarray:
    """把 PSF 转换成中心对齐的 OTF。"""
    return fftn(fftshift(psf))


def wiener(g, H, alpha=1e-2):
    W = np.conj(H) / (np.abs(H) ** 2 + alpha)
    return np.real(ifftn(fftn(g) * W))


def rl_classic(g, H, n_iters=30):
    f = np.full_like(g, g.mean(), dtype=np.float32)
    Hc = np.conj(H)
    for _ in range(n_iters):
        blur = np.maximum(np.real(ifftn(fftn(f) * H)), 1e-6)
        ratio = g / blur
        f = f * np.maximum(np.real(ifftn(fftn(ratio) * Hc)), 0)
    return f


def rl_with_backprojector(g, H, B, n_iters=3):
    f = np.full_like(g, g.mean(), dtype=np.float32)
    for _ in range(n_iters):
        blur = np.maximum(np.real(ifftn(fftn(f) * H)), 1e-6)
        ratio = g / blur
        upd = np.real(ifftn(fftn(ratio) * B))
        f = f * np.maximum(upd, 0)
    return f


def wb_backprojector(H, alpha=1e-2, n=8, wc=0.85):
    """Wiener-Butterworth backprojector (Guo 2020)。"""
    Z, Y, X = H.shape
    kz = np.fft.fftfreq(Z)[:, None, None]
    ky = np.fft.fftfreq(Y)[None, :, None]
    kx = np.fft.fftfreq(X)[None, None, :]
    k = np.sqrt(kz ** 2 + ky ** 2 + kx ** 2) / 0.5
    bw = 1.0 / np.sqrt(1.0 + (k / wc) ** (2 * n))
    W = np.conj(H) / (np.abs(H) ** 2 + alpha)
    return W * bw


def omw_backprojector(H, alpha=1e-2, thresh_ratio=1e-3, softness=6.0):
    """OMW backprojector (Ruan 2024)。返回 (B, M_hull) 两个数组。"""
    mag = np.abs(H) / (np.abs(H).max() + 1e-12)
    M_hull = 1.0 / (1.0 + np.exp(-(mag - thresh_ratio) * (200.0 / softness)))
    W = np.conj(H) / (np.abs(H) ** 2 + alpha)
    return W * M_hull, M_hull


def deconvolve(g, psf, method="omw", **kw):
    """统一入口。method ∈ {'wiener', 'rl', 'wb', 'omw'}"""
    H = psf_to_otf(psf)
    if method == "wiener":
        return wiener(g, H, alpha=kw.get("alpha", 1e-2))
    if method == "rl":
        return rl_classic(g, H, n_iters=kw.get("n_iters", 30))
    if method == "wb":
        B = wb_backprojector(H, alpha=kw.get("alpha", 5e-4),
                             n=kw.get("n", 8), wc=kw.get("wc", 0.9))
        return rl_with_backprojector(g, H, B, n_iters=kw.get("n_iters", 3))
    if method == "omw":
        B, _ = omw_backprojector(H, alpha=kw.get("alpha", 5e-4),
                                 thresh_ratio=kw.get("thresh_ratio", 1e-3))
        return rl_with_backprojector(g, H, B, n_iters=kw.get("n_iters", 3))
    raise ValueError(f"unknown method: {method}")
