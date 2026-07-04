"""任务 A 综合对比脚本：把 19 种方法一次训完，产出：

  1. results.csv                          -- 全表
  2. outputs/00_method_comparison.png     -- Dice/参数量/推理时间柱状图
  3. outputs/01_predictions_grid.png      -- 每方法在同一验证样本上的 MIP 对比
  4. outputs/summary.md                   -- markdown 表格 + 家族分组小结

用法：
    cd intern_project
    python -m task_A_segmentation.compare_all              # 全跑
    python -m task_A_segmentation.compare_all --smoke      # 每方法 1 epoch 快跑
"""
from __future__ import annotations
import argparse
import csv
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from common import setup_chinese_font, plot_method_comparison, plot_predictions_grid  # noqa: E402
from common.synth import synth_microscopy_sample, DEFAULT_VOL                           # noqa: E402
from common.train import train_one_method, MethodResult                                 # noqa: E402
from task_A_segmentation.registry import REGISTRY                                       # noqa: E402


OUT = Path(__file__).parent / "outputs"
OUT.mkdir(exist_ok=True)


def run_one(entry: dict, epochs: int, device: str) -> MethodResult:
    mod = entry["module"]
    kind = entry["kind"]
    print(f"\n=== [{mod.NAME}] family={mod.FAMILY} kind={kind} ===")
    if kind == "standard":
        return train_one_method(mod.build_model, mod.NAME, mod.FAMILY,
                                epochs=epochs, notes=mod.NOTES, device=device)
    if kind in ("prompt-point", "prompt-bbox"):
        pm = "point" if kind == "prompt-point" else "bbox"
        return train_one_method(mod.build_model, mod.NAME, mod.FAMILY,
                                epochs=epochs, notes=mod.NOTES, device=device,
                                prompt_mode=pm)
    if kind == "custom":
        return entry["custom_fn"](epochs=epochs, device=device)
    raise ValueError(f"unknown kind: {kind}")


def render_predictions(results: list[MethodResult], device: str,
                       seed: int = 100, vol_shape=DEFAULT_VOL):
    """对同一个验证样本，画 19 种方法的 pred MIP 对比。

    注意：这里用简单办法——重跑各方法的 build_model 从头，输入 val 样本推理一次。
    考虑到 promptable / custom-output 方法，我们分类处理。为了 PPT 展示效果，
    我们用短训（2 epoch）后的模型跑推理，所以要在 run_one 里保留 state_dict。
    """
    # 已在 compare_all 主流程里跑过了；这里我们重训一次 2 epoch，得到 model 后画图。
    # 因为 run_one 内部我们没保留 model，这里做的是"重新训练小 mini 版"。
    from common.synth import synth_microscopy_sample
    from common.train import _make_prompt_channel
    img, gt = synth_microscopy_sample(vol_shape=vol_shape, seed=seed)
    x0 = torch.from_numpy(img)[None, None].float().to(device)
    y0 = torch.from_numpy(gt)[None, None].float().to(device)

    samples = []
    for entry in REGISTRY:
        mod = entry["module"]
        kind = entry["kind"]
        try:
            # 构造模型 + 用 1 epoch 快训
            if kind in ("standard", "prompt-point", "prompt-bbox"):
                m = mod.build_model().to(device)
                opt = torch.optim.Adam(m.parameters(), lr=1e-3)
                from common.train import combined_loss
                from common.synth import SynthDataset
                ds = SynthDataset(6, vol_shape=vol_shape, base_seed=0)
                for _ in range(1):
                    m.train()
                    for x, y in torch.utils.data.DataLoader(ds, batch_size=2, shuffle=True):
                        x, y = x.to(device), y.to(device)
                        if kind == "prompt-point":
                            p = _make_prompt_channel(y, mode="point")
                            xin = torch.cat([x, p], 1)
                        elif kind == "prompt-bbox":
                            p = _make_prompt_channel(y, mode="bbox")
                            xin = torch.cat([x, p], 1)
                        else:
                            xin = x
                        logits = m(xin)
                        loss = combined_loss(logits, y)
                        opt.zero_grad(); loss.backward(); opt.step()
                m.eval()
                with torch.no_grad():
                    if kind == "prompt-point":
                        xin = torch.cat([x0, _make_prompt_channel(y0, mode="point")], 1)
                    elif kind == "prompt-bbox":
                        xin = torch.cat([x0, _make_prompt_channel(y0, mode="bbox")], 1)
                    else:
                        xin = x0
                    pred = torch.sigmoid(m(xin))[0, 0].cpu().numpy()
            else:
                # custom：直接调 build_model 拿一个未训 wrapper（或从头训 1 epoch）
                m = mod.build_model().to(device)
                opt = torch.optim.Adam(m.parameters(), lr=1e-3)
                from common.train import combined_loss
                from common.synth import SynthDataset
                ds = SynthDataset(6, vol_shape=vol_shape, base_seed=0)
                for _ in range(1):
                    m.train()
                    for x, y in torch.utils.data.DataLoader(ds, batch_size=2, shuffle=True):
                        x, y = x.to(device), y.to(device)
                        logits = m(x)
                        loss = combined_loss(logits, y)
                        opt.zero_grad(); loss.backward(); opt.step()
                m.eval()
                with torch.no_grad():
                    pred = torch.sigmoid(m(x0))[0, 0].cpu().numpy()
        except Exception as e:
            print(f"    [{mod.NAME}] pred render failed: {e}")
            pred = np.zeros_like(gt)
        samples.append((img, gt, pred, mod.NAME))
    plot_predictions_grid(samples, OUT / "01_predictions_grid.png",
                          title="19 种方法 · 同一验证样本的分割预测（1 epoch 快训）")


def write_summary(results: list[MethodResult], path: Path):
    families = {}
    for r in results:
        families.setdefault(r.family, []).append(r)
    lines = ["# 任务 A · 19 种 3D 分割方法综合对比\n",
             "\n数据集：内部合成 3D 显微成像（胞体 + 纤维），vol=24×48×48，"
             f"train=8 / val=4，全部 2 epoch。\n"]
    lines.append("\n## 全表\n")
    lines.append("| 方法 | 家族 | 参数(M) | 训练(s) | 推理(ms) | Dice | IoU | BF1 | HD95 | 备注 |")
    lines.append("|---|---|---:|---:|---:|---:|---:|---:|---:|---|")
    for r in results:
        m = r.metrics
        lines.append(f"| {r.name} | {r.family} | {r.params_M:.2f} | "
                     f"{r.train_time_s:.1f} | {r.infer_time_s*1000:.1f} | "
                     f"{m.get('dice', float('nan')):.3f} | "
                     f"{m.get('iou', float('nan')):.3f} | "
                     f"{m.get('boundary_f1', float('nan')):.3f} | "
                     f"{m.get('hd95', float('nan')):.2f} | {r.notes} |")

    lines.append("\n## 按家族小结\n")
    for fam, rs in families.items():
        avg_dice = np.mean([r.metrics.get('dice', 0) for r in rs])
        avg_p = np.mean([r.params_M for r in rs])
        lines.append(f"- **{fam}** ({len(rs)} methods): mean Dice = {avg_dice:.3f}, "
                     f"mean params = {avg_p:.2f} M")

    path.write_text("\n".join(lines), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--smoke", action="store_true",
                        help="Smoke run: 1 epoch, 每方法 4/2 样本")
    parser.add_argument("--only", type=str, default=None,
                        help="逗号分隔，只跑指定方法（按 NAME）")
    parser.add_argument("--skip-viz", action="store_true")
    args = parser.parse_args()

    setup_chinese_font()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[compare_all] device={device}, torch={torch.__version__}")

    epochs = 1 if args.smoke else args.epochs
    entries = REGISTRY
    if args.only:
        want = set(args.only.split(","))
        entries = [e for e in REGISTRY if e["module"].NAME in want]

    results = []
    t0 = time.perf_counter()
    for e in entries:
        try:
            r = run_one(e, epochs=epochs, device=device)
            results.append(r)
            print(f"  → {r.to_row()}")
        except Exception as ex:
            print(f"[compare_all] {e['module'].NAME} FAILED: {ex}")
            import traceback; traceback.print_exc()
    total = time.perf_counter() - t0
    print(f"\n[compare_all] {len(results)} methods trained in {total:.1f}s")

    if not results:
        return

    # CSV
    csv_path = OUT / "results.csv"
    with csv_path.open("w", newline="") as f:
        rows = [r.to_row() for r in results]
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)
    print(f"[compare_all] wrote {csv_path}")

    # 汇总 markdown
    write_summary(results, OUT / "summary.md")
    print(f"[compare_all] wrote {OUT / 'summary.md'}")

    # 条形图
    plot_method_comparison(results, OUT / "00_method_comparison.png")

    # 预测可视化
    if not args.skip_viz:
        print("[compare_all] rendering prediction grid ...")
        render_predictions(results, device=device)


if __name__ == "__main__":
    main()
