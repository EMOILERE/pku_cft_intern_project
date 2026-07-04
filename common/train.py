"""通用的 2-epoch 训练/评估循环，被所有方法复用。

设计目标：
- 只跑 2 epoch，快速对比 15+ 种方法
- 统一 loss (BCE + soft-Dice)
- 记录参数量、单次训练时间、单次推理时间、val Dice/IoU/HD95/BF1
- 返回 MethodResult 结构给后续 comparison 表格用
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field, asdict
from typing import Callable, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .metrics import all_metrics
from .synth import SynthDataset, DEFAULT_VOL


def combined_loss(logits: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    p = torch.sigmoid(logits)
    inter = (p * y).sum(dim=(1, 2, 3, 4))
    denom = p.sum(dim=(1, 2, 3, 4)) + y.sum(dim=(1, 2, 3, 4))
    soft_dice = 1 - ((2 * inter + 1e-6) / (denom + 1e-6)).mean()
    bce = F.binary_cross_entropy_with_logits(logits, y)
    return 0.5 * bce + 0.5 * soft_dice


@dataclass
class MethodResult:
    name: str
    family: str            # cnn / transformer / mamba / classical / prompt / hybrid
    params_M: float
    train_time_s: float
    infer_time_s: float
    metrics: dict = field(default_factory=dict)
    epochs: int = 2
    notes: str = ""

    def to_row(self) -> dict:
        r = {
            "method": self.name,
            "family": self.family,
            "params(M)": round(self.params_M, 3),
            "train(s)": round(self.train_time_s, 2),
            "infer(s)": round(self.infer_time_s, 3),
            "epochs": self.epochs,
        }
        r.update({k: round(v, 4) if isinstance(v, (int, float)) and not np.isnan(v) else v
                  for k, v in self.metrics.items()})
        r["notes"] = self.notes
        return r


def _make_prompt_channel(y: torch.Tensor, mode: str = "point",
                          sigma: float = 3.0) -> torch.Tensor:
    """从 GT mask 生成 prompt channel。

    Args:
        y: (B, 1, Z, Y, X) 二值 mask
        mode: 'point' → 前景质心 Gaussian；'bbox' → GT bbox 里全 1；'mask' → GT 本身
    """
    B = y.shape[0]
    out = torch.zeros_like(y)
    for b in range(B):
        m = y[b, 0] > 0.5
        if m.sum() < 1:
            continue
        if mode == "mask":
            out[b, 0] = y[b, 0]
            continue
        idx = m.nonzero(as_tuple=False).float()
        if mode == "point":
            c = idx.mean(0)
            zz, yy, xx = torch.meshgrid(
                torch.arange(m.shape[0], device=m.device, dtype=torch.float32),
                torch.arange(m.shape[1], device=m.device, dtype=torch.float32),
                torch.arange(m.shape[2], device=m.device, dtype=torch.float32),
                indexing="ij")
            d2 = (zz - c[0]) ** 2 + (yy - c[1]) ** 2 + (xx - c[2]) ** 2
            out[b, 0] = torch.exp(-d2 / (2 * sigma ** 2))
        elif mode == "bbox":
            lo = idx.min(0).values.long()
            hi = idx.max(0).values.long() + 1
            out[b, 0, lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]] = 1.0
    return out


def train_one_method(
    model_factory: Callable[[], nn.Module],
    name: str,
    family: str,
    n_train: int = 8,
    n_val: int = 4,
    epochs: int = 2,
    batch_size: int = 2,
    lr: float = 1e-3,
    vol_shape=DEFAULT_VOL,
    device: Optional[str] = None,
    notes: str = "",
    verbose: bool = True,
    prompt_mode: Optional[str] = None,  # 'point' / 'bbox' / 'mask' / None
) -> MethodResult:
    """训练一个可微方法并返回统一的评估结果。

    Args:
        prompt_mode: 若非 None，则从 GT 生成 prompt channel 拼到 x 上（模型要能接
            受 in_ch=2）。用于 MedSAM/nnInteractive 这类 promptable 方法。
    """
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    train_set = SynthDataset(n_train, vol_shape=vol_shape, base_seed=0)
    val_set = SynthDataset(n_val, vol_shape=vol_shape, base_seed=100)
    tr = torch.utils.data.DataLoader(train_set, batch_size=batch_size, shuffle=True)
    va = torch.utils.data.DataLoader(val_set, batch_size=batch_size)

    torch.manual_seed(0)
    model = model_factory().to(device)
    n_params = sum(p.numel() for p in model.parameters())
    opt = torch.optim.Adam(model.parameters(), lr=lr)

    def _forward(x, y):
        if prompt_mode is not None:
            prompt = _make_prompt_channel(y, mode=prompt_mode)
            xin = torch.cat([x, prompt], dim=1)
        else:
            xin = x
        return model(xin)

    t0 = time.perf_counter()
    for ep in range(epochs):
        model.train()
        losses = []
        for x, y in tr:
            x, y = x.to(device), y.to(device)
            logits = _forward(x, y)
            loss = combined_loss(logits, y)
            opt.zero_grad()
            loss.backward()
            opt.step()
            losses.append(loss.item())
        if verbose:
            print(f"    [{name}] epoch {ep+1}/{epochs}  train_loss={np.mean(losses):.4f}")
    train_time = time.perf_counter() - t0

    model.eval()
    all_m = []
    t_inf0 = time.perf_counter()
    n_infer = 0
    with torch.no_grad():
        for x, y in va:
            x, y = x.to(device), y.to(device)
            logits = _forward(x, y)
            probs = torch.sigmoid(logits)
            for b in range(x.shape[0]):
                m = all_metrics(probs[b, 0], y[b, 0])
                all_m.append(m)
                n_infer += 1
    infer_time = (time.perf_counter() - t_inf0) / max(n_infer, 1)

    agg = {}
    for k in all_m[0].keys():
        vals = [m[k] for m in all_m if not np.isnan(m[k])]
        agg[k] = float(np.mean(vals)) if vals else float("nan")

    return MethodResult(
        name=name, family=family, params_M=n_params / 1e6,
        train_time_s=train_time, infer_time_s=infer_time,
        metrics=agg, epochs=epochs, notes=notes,
    )


def get_sample_prediction(model_factory: Callable[[], nn.Module],
                          state_dict=None,
                          device: Optional[str] = None,
                          vol_shape=DEFAULT_VOL,
                          seed: int = 100):
    """产出一个 (img, gt, pred) 样本用于可视化。"""
    from .synth import synth_microscopy_sample
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    img, gt = synth_microscopy_sample(vol_shape=vol_shape, seed=seed)
    model = model_factory().to(device)
    if state_dict is not None:
        model.load_state_dict(state_dict)
    model.eval()
    with torch.no_grad():
        x = torch.from_numpy(img)[None, None].to(device).float()
        p = torch.sigmoid(model(x))[0, 0].cpu().numpy()
    return img, gt, p
