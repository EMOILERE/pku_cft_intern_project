# 课题组实习交付

**方向**：影像计算 与 AI 图像分析（方向二）

## 项目结构

```
intern_project/
├── common/                    # 方法共享的工具
│   ├── synth.py               # 3D 合成显微成像数据生成器
│   ├── metrics.py             # Dice / IoU / boundary-F1 / HD95
│   ├── train.py               # 统一 2-epoch 训练/评估循环
│   ├── viz.py                 # MIP 网格图 / 家族对比柱状图
│   └── fonts.py               # matplotlib 中文字体
│
├── task_A_segmentation/       # 任务 A · 19 种 3D 分割方法
│   ├── methods/
│   │   ├── m01_unet3d.py       # CNN 家族
│   │   ├── m02_attention_unet.py
│   │   ├── m03_residual_unet.py
│   │   ├── m04_vnet.py
│   │   ├── m05_unetpp.py
│   │   ├── m06_transunet.py    # Transformer 家族
│   │   ├── m07_unetr.py
│   │   ├── m08_swinunetr.py
│   │   ├── m09_segformer3d.py
│   │   ├── m10_umamba.py       # Mamba 家族（自写 selective scan，
│   │   ├── m11_segmamba.py     #   不依赖 mamba-ssm CUDA kernel）
│   │   ├── m12_mamba_unet.py
│   │   ├── m13_stardist.py     # 新范式家族
│   │   ├── m14_cellpose.py
│   │   ├── m15_medsam.py
│   │   ├── m16_nninteractive.py
│   │   ├── m17_mednext.py
│   │   ├── m18_nnunet_style.py
│   │   └── m19_gaussian_splat.py
│   ├── registry.py            # 方法注册表
│   ├── compare_all.py         # 一键跑全部 19 种 + 对比表 + 可视化
│   ├── comparison_matrix.md   # 方法输入格式/算法思想/优劣对比矩阵
│   └── outputs/
│       ├── 00_method_comparison.png    # Dice/参数量/推理时间 柱状图
│       ├── 01_predictions_grid.png     # 同一验证样本 19 方法预测 MIP
│       ├── results.csv
│       ├── summary.md
│       └── train_log.txt
│
├── task_B_petakit5d/          # 任务 B · PetaKit5D 流程复盘
│   ├── geom.py                # combined deskew+rotate T = R·S·H (★)
│   ├── deconv.py              # Wiener / RL / WB / OMW 反卷积 (★)
│   ├── stitching.py           # 3D tile stitching (phase corr + LSQ)
│   ├── zarr_io.py             # 5D chunked Zarr I/O
│   ├── parallel.py            # DAG + worker pool + 重试
│   ├── e2e_pipeline.py        # raw LLSM tiles → Zarr 端到端
│   └── outputs/
│       ├── 00_gt_and_raw_tiles.png
│       ├── 01_after_deskew_rotate.png
│       ├── 02_after_deconv.png
│       ├── 03_stitched.png
│       ├── 04_dag_and_gantt.png
│       ├── 05_zarr_summary.txt
│       └── output.zarr/          # 5D chunked store
│
└── 
```

## 一键复现

```bash
cd intern_project
# 任务 A：19 种分割方法，2 epoch，合成数据，全 GPU/CPU 兼容
python -m task_A_segmentation.compare_all
# 任务 B：端到端 PetaKit5D 流程
python task_B_petakit5d/e2e_pipeline.py
```

在 RTX / 单卡消费级 GPU 上 60 秒左右能完成全部 19 个方法训练，任务 B 端到端约 1 秒。
CPU 上跑亦可，Mamba 家族因手写 for-loop scan 会慢十倍左右。

## 依赖

```
python >= 3.10
numpy < 2.0          # zarr 2.x 兼容性
scipy scikit-image tifffile matplotlib
torch >= 2.0         # CUDA 可选
zarr < 3.0           # 5D chunked store，可选（缺失时退化到 numpy）
```

## 主要贡献 & 亮点

- **任务 A 是本次实习的主线**：从我熟悉的 UNet/Transformer/Mamba 家族出发，加上
  nnU-Net / nnInteractive / SAM / Cellpose / StarDist，一共 6 大家族 19 种方法，
  统一评估协议下横向对比。19 种方法用同一个 `common.train.train_one_method`
  或自定义 `train_and_eval` 训 2 epoch。
- **任务 B 复盘 PetaKit5D 的完整流程**：不仅重构了原有的 deskew+rotate、OMW、
  并行调度这三个 demo，还补上了 **3D tile stitching**（phase correlation + 全局
  LSQ 位姿求解 + cosine blending）和 **5D chunked Zarr I/O** 这两个模块，
  最终串成 raw LLSM tiles → 输出 Zarr 的完整端到端 pipeline，用 DAG scheduler
  演示了 ~3× 的 tile 并行加速。

数值不是这次交付的重点（2 epoch + 合成小数据本来就跑不出 SOTA），重点是
**方法覆盖广、pipeline 完整可跑、代码整洁可读**，方便入组后作为长期研究的基线。
