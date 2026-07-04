"""任务 B · PetaKit5D 流程复盘。

按 pipeline 顺序：
  01_deskew_rotate   -- 单次合并仿射 T = R · S · H (PetaKit5D 核心贡献)
  02_deconvolution   -- Wiener / RL / WB / OMW 五种反卷积（阮 Nat Methods 2024）
  03_stitching       -- 多 tile 3D 位姿优化 + 融合（MIST 风格）
  04_zarr_io         -- 分块 Zarr I/O + 5D array 演示（PB 级数据前提）
  05_parallel        -- DAG + 重试的 tile 并行调度骨架
  10_end_to_end      -- 把上述模块串成 raw tiles → 输出 volume 的完整流程
"""
