"""方法注册表：把 19 种方法用统一接口暴露出来供 compare_all.py 遍历。

每个 entry 包含 (module, kind)：
  kind='standard'  → 用 common.train.train_one_method 训（forward 只吃 image）
  kind='prompt-point' → prompt_mode='point'，输入 2 通道 (image + click Gaussian)
  kind='prompt-bbox'  → prompt_mode='bbox'
  kind='custom'    → 每个方法自己带 train_and_eval 函数（如 StarDist/Cellpose/
                     nnU-Net/Gaussian Splat）
"""
from __future__ import annotations
from typing import Callable, List, Tuple

from task_A_segmentation.methods import (
    m01_unet3d, m02_attention_unet, m03_residual_unet, m04_vnet, m05_unetpp,
    m06_transunet, m07_unetr, m08_swinunetr, m09_segformer3d,
    m10_umamba, m11_segmamba, m12_mamba_unet,
    m13_stardist, m14_cellpose, m15_medsam, m16_nninteractive,
    m17_mednext, m18_nnunet_style, m19_gaussian_splat,
)


Entry = Tuple[str, str, Callable, str]  # (name, family, build/train fn, kind)


REGISTRY: List[dict] = [
    # CNN family
    dict(module=m01_unet3d,          kind="standard"),
    dict(module=m02_attention_unet,  kind="standard"),
    dict(module=m03_residual_unet,   kind="standard"),
    dict(module=m04_vnet,            kind="standard"),
    dict(module=m05_unetpp,          kind="standard"),
    dict(module=m17_mednext,         kind="standard"),
    dict(module=m18_nnunet_style,    kind="custom",
         custom_fn=lambda **kw: m18_nnunet_style.nnunet_train_and_eval(**kw)),
    # Transformer family
    dict(module=m06_transunet,       kind="standard"),
    dict(module=m07_unetr,           kind="standard"),
    dict(module=m08_swinunetr,       kind="standard"),
    dict(module=m09_segformer3d,     kind="standard"),
    # Mamba family
    dict(module=m10_umamba,          kind="standard"),
    dict(module=m11_segmamba,        kind="standard"),
    dict(module=m12_mamba_unet,      kind="standard"),
    # Classical/output-parameterization
    dict(module=m13_stardist,        kind="custom",
         custom_fn=lambda **kw: m13_stardist.stardist_train_and_eval(**kw)),
    dict(module=m14_cellpose,        kind="custom",
         custom_fn=lambda **kw: m14_cellpose.cellpose_train_and_eval(**kw)),
    # Prompt-based
    dict(module=m15_medsam,          kind="prompt-bbox"),
    dict(module=m16_nninteractive,   kind="prompt-point"),
    # Hybrid
    dict(module=m19_gaussian_splat,  kind="custom",
         custom_fn=lambda **kw: m19_gaussian_splat.gsplat_train_and_eval(**kw)),
]


def all_method_names() -> list[str]:
    return [e["module"].NAME for e in REGISTRY]
