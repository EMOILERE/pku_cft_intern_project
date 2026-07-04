"""端到端 PetaKit5D 流程复盘：raw LLSM tiles → 输出 5D Zarr。

模拟的 pipeline：

  ┌─────────────────────────────────────────────────────────────┐
  │  Stage 1: Load                                              │
  │  Stage 2: Deskew + Rotate (combined affine)                 │
  │  Stage 3: Deconvolution (OMW)                               │
  │  Stage 4: Cross-tile pairwise offset (phase corr)           │
  │  Stage 5: Global position solve (LSQ)                       │
  │  Stage 6: Fuse (cosine blend)                               │
  │  Stage 7: Write to Zarr (chunked 5D)                        │
  └─────────────────────────────────────────────────────────────┘

Stage 1-3 和 stage 7 可以完美 tile-parallel（放进 scheduler）；
stage 4/5 是 global，需要所有 tile 都到 stage 3 才能开始。

产出：
  outputs/00_gt_and_raw_tiles.png       -- 输入
  outputs/01_after_deskew_rotate.png    -- 几何校正后
  outputs/02_after_deconv.png           -- 反卷积后
  outputs/03_stitched.png               -- 拼接融合
  outputs/04_dag_and_gantt.png          -- 并行调度
  outputs/05_zarr_summary.txt           -- 5D store 元信息
"""
from __future__ import annotations
import shutil
import sys
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.fonts import setup_chinese_font                           # noqa: E402
from task_B_petakit5d import deconv, geom, stitching, zarr_io          # noqa: E402
from task_B_petakit5d.parallel import Scheduler, Job, gantt_chart      # noqa: E402


OUT = Path(__file__).parent / "outputs"
OUT.mkdir(exist_ok=True)


def synth_orthogonal(shape=(48, 96, 96), rng=None):
    from scipy.ndimage import gaussian_filter
    rng = rng or np.random.default_rng(2026)
    v = np.zeros(shape, dtype=np.float32)
    Z, Y, X = shape
    # 几十个点源 + 3 条纤维
    for _ in range(15):
        v[rng.integers(3, Z - 3), rng.integers(3, Y - 3), rng.integers(3, X - 3)] = 1.0
    for _ in range(3):
        z0 = rng.integers(6, Z - 6)
        y = np.linspace(10, Y - 10, 40).astype(int)
        x = (X // 2 + 20 * np.sin(np.linspace(0, 4, 40))).astype(int)
        v[z0, y, np.clip(x, 0, X - 1)] = 1.0
    return gaussian_filter(v, sigma=0.7)


def three_view(vol, title, out_path):
    fig, ax = plt.subplots(1, 3, figsize=(13, 4))
    ax[0].imshow(vol.max(0), cmap="magma"); ax[0].set_title("MIP z")
    ax[1].imshow(vol.max(1), cmap="magma"); ax[1].set_title("MIP y")
    ax[2].imshow(vol.max(2), cmap="magma"); ax[2].set_title("MIP x")
    for a in ax:
        a.axis("off")
    fig.suptitle(title)
    fig.tight_layout(); fig.savefig(out_path, dpi=110); plt.close(fig)


def main():
    setup_chinese_font()
    print("=" * 60)
    print("PetaKit5D 端到端流程复盘")
    print("=" * 60)

    rng = np.random.default_rng(7)
    geo = geom.LLSMGeometry()
    print(f"[geo] θ={geo.theta_deg}°  shear={geo.shear_px:.3f} px/frame  "
          f"dz/slice={geo.dz_per_slice_px:.3f} px")

    # -----------------------------------------------------------------
    # Stage 0: 合成 4 个 tile 的 raw stack（模拟大样本被切成 2×2 网格）
    # -----------------------------------------------------------------
    print("\n[0] 合成 4 个 tile 的正交 GT，前向斜采集成 raw stack ...")
    big_gt = synth_orthogonal(shape=(48, 128, 128), rng=rng)
    tile_shape = (48, 72, 72)  # 每个 tile
    overlaps = 16                 # 相邻 tile x/y 方向 16 px 重叠
    gt_tiles = []
    nominal_positions = []
    for iy in range(2):
        for ix in range(2):
            y0 = iy * (tile_shape[1] - overlaps)
            x0 = ix * (tile_shape[2] - overlaps)
            tile_gt = big_gt[:, y0:y0 + tile_shape[1], x0:x0 + tile_shape[2]]
            gt_tiles.append(tile_gt)
            # nominal_pos 是 tile 在拼接坐标系里的名义位置 + 噪声（stage 误差 ±3 px）
            nominal_positions.append(np.array([0, y0 + rng.integers(-3, 4),
                                               x0 + rng.integers(-3, 4)], dtype=float))

    raw_tiles = []
    for gt in gt_tiles:
        n_frames = int(np.floor((gt.shape[0] - 1) / geo.dz_per_slice_px)) + 1
        raw = geom.orthogonal_to_raw(gt, geo, n_frames)
        raw_tiles.append(raw)
    print(f"    {len(raw_tiles)} tiles;  raw tile shape = {raw_tiles[0].shape}")

    fig, ax = plt.subplots(2, 4, figsize=(15, 7))
    for i, (gt, raw) in enumerate(zip(gt_tiles, raw_tiles)):
        ax[0, i].imshow(gt.max(0), cmap="magma"); ax[0, i].set_title(f"tile {i} · GT MIP")
        ax[0, i].axis("off")
        ax[1, i].imshow(raw.max(0), cmap="magma"); ax[1, i].set_title(f"tile {i} · raw sheared")
        ax[1, i].axis("off")
    fig.suptitle("Stage 0 · 输入：4 个 tile 的 GT 和 LLSM raw sheared stack")
    fig.tight_layout(); fig.savefig(OUT / "00_gt_and_raw_tiles.png", dpi=110)
    plt.close(fig)

    # -----------------------------------------------------------------
    # Stage 2: combined deskew + rotate (tile-parallel)
    # -----------------------------------------------------------------
    print("\n[2] 每 tile 做 combined deskew + rotate (T = R·S·H) ...")
    t0 = time.perf_counter()
    ortho_tiles = [geom.combined_reconstruct(r, geo) for r in raw_tiles]
    print(f"    4 tiles 串行 combined recon: {time.perf_counter()-t0:.2f}s  "
          f"输出 shape={ortho_tiles[0].shape}")
    three_view(ortho_tiles[0], "Stage 2 · tile 0 · 一次仿射反演结果",
               OUT / "01_after_deskew_rotate.png")

    # -----------------------------------------------------------------
    # Stage 3: OMW deconvolution
    # -----------------------------------------------------------------
    print("\n[3] 对每个正交 tile 做 OMW 反卷积 (Ruan 2024) ...")
    # combined recon 后每个 tile 的 x 方向都因斜采集延展了；stitching 前需要 crop
    # 回原始 tile spatial size，才能用 nominal_pos 做 phase corr。
    tz = ortho_tiles[0].shape[0]
    cropped_tiles = [t[:tz, :tile_shape[1], :tile_shape[2]] for t in ortho_tiles]
    ortho_tiles = cropped_tiles
    psf = deconv.anisotropic_psf(shape=ortho_tiles[0].shape, sig_z=3.0, sig_xy=1.5)
    t0 = time.perf_counter()
    deconv_tiles = [deconv.deconvolve(t, psf, method="omw", n_iters=3)
                    for t in ortho_tiles]
    print(f"    4 tiles OMW(3 iters): {time.perf_counter()-t0:.2f}s   "
          f"tile shape after crop={ortho_tiles[0].shape}")
    three_view(deconv_tiles[0], "Stage 3 · tile 0 · OMW 反卷积后",
               OUT / "02_after_deconv.png")

    # -----------------------------------------------------------------
    # Stage 4-5: pairwise phase correlation → global LSQ solve
    # -----------------------------------------------------------------
    print("\n[4-5] Pairwise phase corr → global LSQ ...")
    # 用 deconv 之后的 tile 与已知 nominal position 组装
    tiles = [stitching.Tile(tid=i, data=deconv_tiles[i],
                             nominal_pos=nominal_positions[i])
             for i in range(4)]
    pair = stitching.refine_pairwise(tiles)
    print(f"    找到 {len(pair)} 对有重叠的邻居；phase corr 结果：")
    for k, (off, conf) in pair.items():
        print(f"        tiles {k}: off={off}  conf={conf:.3f}")
    positions = stitching.solve_global_positions(tiles, pair)
    print(f"    全局解 (refined_pos):")
    for i, p in enumerate(positions):
        nom = tiles[i].nominal_pos
        print(f"        tile {i}: nominal={nom}  refined={p.round(2)}")

    # -----------------------------------------------------------------
    # Stage 6: fuse
    # -----------------------------------------------------------------
    print("\n[6] Cosine-blend fusion ...")
    tz = deconv_tiles[0].shape[0]
    # 用 refined_pos 的 bbox 决定 canvas
    max_y = int(np.max([t.refined_pos[1] for t in tiles]) + tile_shape[1]) + 4
    max_x = int(np.max([t.refined_pos[2] for t in tiles]) + tile_shape[2]) + 4
    canvas_shape = (tz, max(max_y, 128), max(max_x, 128))
    stitched = stitching.fuse(tiles, canvas_shape=canvas_shape)
    print(f"    stitched canvas shape = {stitched.shape}")
    three_view(stitched, "Stage 6 · 4 tile 融合结果", OUT / "03_stitched.png")

    # -----------------------------------------------------------------
    # Stage 7: write to Zarr
    # -----------------------------------------------------------------
    print("\n[7] 写入 5D Zarr store (T=2, C=1, Z, Y, X) ...")
    zpath = OUT / "output.zarr"
    if zpath.exists():
        shutil.rmtree(zpath)
    Z, Y, X = stitched.shape
    store = zarr_io.create_5d_store(str(zpath),
                                    shape=(2, 1, Z, Y, X),
                                    chunk=(1, 1, Z, 64, 64))
    zarr_io.write_tile(store, stitched, t=0, c=0, z_off=0, y_off=0, x_off=0)
    zarr_io.write_tile(store, stitched * 0.9, t=1, c=0, z_off=0, y_off=0, x_off=0)
    info = zarr_io.storage_info(str(zpath))
    (OUT / "05_zarr_summary.txt").write_text(
        f"Zarr 5D store 目录: {zpath}\n"
        f"shape: {store.shape}\n"
        f"chunks: {store.chunks if hasattr(store, 'chunks') else 'N/A'}\n"
        f"dtype: {store.dtype if hasattr(store, 'dtype') else 'N/A'}\n"
        f"文件数: {info['n_files']}  总大小: {info['total_MB']:.2f} MB\n"
    )
    print(f"    zarr 目录中有 {info['n_files']} 个 chunk 文件, 总 {info['total_MB']:.2f} MB")

    # -----------------------------------------------------------------
    # Bonus: 用调度器跑一遍 tile-parallel 版本，展示并行加速
    # -----------------------------------------------------------------
    print("\n[+] 用 Scheduler 跑 tile-parallel 版本演示 DAG + 重试 ...")
    sched = Scheduler(n_workers=4)
    err_rate = 0.15  # 15% 概率磁盘瞬时错误

    def make_load(i):
        def _():
            time.sleep(0.02 + 0.01 * i)
            if np.random.random() < err_rate:
                raise IOError(f"disk transient on tile {i}")
            return raw_tiles[i]
        return _

    def make_deskew(i):
        def _():
            time.sleep(0.03)
            return geom.combined_reconstruct(raw_tiles[i], geo)
        return _

    def make_deconv(i):
        def _():
            time.sleep(0.04)
            return deconv.deconvolve(ortho_tiles[i], psf, method="omw", n_iters=2)
        return _

    def stitch_all():
        time.sleep(0.05); return stitched

    def write_zarr():
        time.sleep(0.02); return True

    for i in range(4):
        sched.add(Job(f"load_{i}", make_load(i)))
        sched.add(Job(f"deskew_{i}", make_deskew(i), upstream=[f"load_{i}"]))
        sched.add(Job(f"deconv_{i}", make_deconv(i), upstream=[f"deskew_{i}"]))
    sched.add(Job("stitch", stitch_all,
                   upstream=[f"deconv_{i}" for i in range(4)]))
    sched.add(Job("write_zarr", write_zarr, upstream=["stitch"]))

    total = sched.run(verbose=False)
    st = sched.stats()
    print(f"    scheduler done in {total:.2f}s   {st['done']}/{st['total_jobs']} ok, "
          f"speedup={st['speedup']:.2f}x")
    gantt_chart(sched, OUT / "04_dag_and_gantt.png")

    print(f"\n[end] 所有输出保存至 {OUT.resolve()}")


if __name__ == "__main__":
    main()
