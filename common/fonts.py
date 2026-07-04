"""中文字体设置。"""
from __future__ import annotations
import matplotlib
import matplotlib.pyplot as plt


def setup_chinese_font() -> None:
    for name in ("SimHei", "Microsoft YaHei", "Noto Sans CJK SC",
                 "WenQuanYi Zen Hei", "SimSun"):
        try:
            matplotlib.font_manager.findfont(name, fallback_to_default=False)
            plt.rcParams["font.family"] = name
            break
        except Exception:
            continue
    plt.rcParams["axes.unicode_minus"] = False
