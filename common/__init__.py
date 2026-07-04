"""共用工具：合成数据、训练循环、评估指标、可视化、字体。"""
from .fonts import setup_chinese_font
from .synth import synth_microscopy_sample, SynthDataset, DEFAULT_VOL
from .metrics import dice_score, iou_score, boundary_f1, hd95
from .train import train_one_method, MethodResult
from .viz import plot_predictions_grid, plot_training_curves, plot_method_comparison

__all__ = [
    "setup_chinese_font",
    "synth_microscopy_sample", "SynthDataset", "DEFAULT_VOL",
    "dice_score", "iou_score", "boundary_f1", "hd95",
    "train_one_method", "MethodResult",
    "plot_predictions_grid", "plot_training_curves", "plot_method_comparison",
]
