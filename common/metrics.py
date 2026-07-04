"""分割评估指标：Dice, IoU, HD95, boundary-F1。全部支持 (N,1,Z,Y,X) tensor / ndarray。"""
from __future__ import annotations

import numpy as np
import torch
from scipy.ndimage import binary_erosion, distance_transform_edt


def _to_np(a):
    if isinstance(a, torch.Tensor):
        return a.detach().cpu().numpy()
    return a


def dice_score(pred, y, eps: float = 1e-6) -> float:
    """pred, y: 二值或概率图。pred 会自动阈值化 (>0.5)。"""
    p = _to_np(pred); q = _to_np(y)
    p = (p > 0.5).astype(np.float32)
    q = (q > 0.5).astype(np.float32)
    inter = (p * q).sum()
    denom = p.sum() + q.sum()
    return float((2 * inter + eps) / (denom + eps))


def iou_score(pred, y, eps: float = 1e-6) -> float:
    p = (_to_np(pred) > 0.5).astype(np.float32)
    q = (_to_np(y) > 0.5).astype(np.float32)
    inter = (p * q).sum()
    union = p.sum() + q.sum() - inter
    return float((inter + eps) / (union + eps))


def _surface(mask: np.ndarray) -> np.ndarray:
    m = mask > 0.5
    if m.sum() == 0:
        return m
    er = binary_erosion(m)
    return m & ~er


def hd95(pred, y) -> float:
    """95% 分位的双向 Hausdorff 距离，单位为体素。"""
    p = _to_np(pred) > 0.5
    q = _to_np(y) > 0.5
    if p.sum() == 0 or q.sum() == 0:
        return float("nan")
    d_pq = distance_transform_edt(~q)[p]
    d_qp = distance_transform_edt(~p)[q]
    return float(max(np.percentile(d_pq, 95), np.percentile(d_qp, 95)))


def boundary_f1(pred, y, tol: int = 1, eps: float = 1e-6) -> float:
    """boundary F1：预测边界与GT边界，在 tol 体素容忍下的 F1。"""
    p_surf = _surface(_to_np(pred))
    q_surf = _surface(_to_np(y))
    if p_surf.sum() == 0 or q_surf.sum() == 0:
        return 0.0
    d_p_to_q = distance_transform_edt(~q_surf)
    d_q_to_p = distance_transform_edt(~p_surf)
    prec = (d_p_to_q[p_surf] <= tol).mean()
    rec = (d_q_to_p[q_surf] <= tol).mean()
    return float(2 * prec * rec / (prec + rec + eps))


def all_metrics(pred, y) -> dict:
    return {
        "dice": dice_score(pred, y),
        "iou": iou_score(pred, y),
        "boundary_f1": boundary_f1(pred, y, tol=1),
        "hd95": hd95(pred, y),
    }
