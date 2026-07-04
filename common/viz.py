"""可视化：训练曲线、MIP 预测对比、方法对比条形图。"""
from __future__ import annotations

from pathlib import Path
from typing import List

import matplotlib.pyplot as plt
import numpy as np


def plot_predictions_grid(samples, out_path: Path, title: str = ""):
    """samples: List[(img, gt, pred, name)]"""
    n = len(samples)
    cols = min(n, 4)
    rows = (n + cols - 1) // cols
    fig, axes = plt.subplots(rows * 3, cols, figsize=(cols * 3.2, rows * 8))
    if rows * 3 == 1:
        axes = np.atleast_2d(axes)
    for i, (img, gt, pred, name) in enumerate(samples):
        r = (i // cols) * 3
        c = i % cols
        axes[r, c].imshow(img.max(0), cmap="magma")
        axes[r, c].set_title(f"{name} · input MIP", fontsize=9)
        axes[r, c].axis("off")
        axes[r + 1, c].imshow(gt.max(0), cmap="gray")
        axes[r + 1, c].set_title("GT · MIP", fontsize=9)
        axes[r + 1, c].axis("off")
        axes[r + 2, c].imshow(pred.max(0), cmap="viridis", vmin=0, vmax=1)
        d = 2 * (pred * gt).sum() / (pred.sum() + gt.sum() + 1e-6)
        axes[r + 2, c].set_title(f"pred · Dice={d:.2f}", fontsize=9)
        axes[r + 2, c].axis("off")
    # 隐藏多余
    for i in range(n, rows * cols):
        r = (i // cols) * 3
        c = i % cols
        for k in range(3):
            axes[r + k, c].axis("off")
    if title:
        fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(out_path, dpi=110)
    plt.close(fig)


def plot_training_curves(hist_dict, out_path: Path, title: str = ""):
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    for name, hist in hist_dict.items():
        if "train_loss" in hist:
            ax[0].plot(hist["train_loss"], label=name)
        if "val_dice" in hist:
            ax[1].plot(hist["val_dice"], label=name)
    ax[0].set_xlabel("epoch"); ax[0].set_ylabel("train loss"); ax[0].legend(fontsize=7)
    ax[1].set_xlabel("epoch"); ax[1].set_ylabel("val Dice"); ax[1].legend(fontsize=7)
    if title:
        fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(out_path, dpi=120)
    plt.close(fig)


FAMILY_COLORS = {
    "cnn": "#4C72B0",
    "transformer": "#DD8452",
    "mamba": "#55A868",
    "classical": "#8172B3",
    "prompt": "#C44E52",
    "hybrid": "#937860",
}


def plot_method_comparison(results, out_path: Path):
    """按 family 分组的柱状图：Dice / 参数量 / 推理时间。"""
    names = [r.name for r in results]
    fams = [r.family for r in results]
    dice = [r.metrics.get("dice", 0) for r in results]
    params = [r.params_M for r in results]
    infer = [r.infer_time_s * 1000 for r in results]  # ms
    colors = [FAMILY_COLORS.get(f, "#888") for f in fams]

    fig, axes = plt.subplots(3, 1, figsize=(max(9, len(names) * 0.55), 11))
    x = np.arange(len(names))
    axes[0].bar(x, dice, color=colors)
    axes[0].set_ylabel("val Dice")
    axes[0].set_title("方法对比 · val Dice (2 epoch)")
    axes[0].set_ylim(0, max(dice + [0.01]) * 1.15)
    axes[1].bar(x, params, color=colors)
    axes[1].set_ylabel("参数量 (M)")
    axes[1].set_yscale("log")
    axes[1].set_title("参数量（log 轴）")
    axes[2].bar(x, infer, color=colors)
    axes[2].set_ylabel("单样本推理时间 (ms)")
    axes[2].set_title("推理时间")
    for a in axes:
        a.set_xticks(x)
        a.set_xticklabels(names, rotation=45, ha="right", fontsize=8)
        a.grid(axis="y", alpha=0.3)

    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in FAMILY_COLORS.values()]
    axes[0].legend(handles, list(FAMILY_COLORS.keys()), loc="upper right",
                   ncol=len(FAMILY_COLORS), fontsize=8)
    fig.tight_layout()
    fig.savefig(out_path, dpi=120)
    plt.close(fig)
