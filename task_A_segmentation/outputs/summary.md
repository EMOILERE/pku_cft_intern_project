# 任务 A · 19 种 3D 分割方法综合对比


数据集：内部合成 3D 显微成像（胞体 + 纤维），vol=24×48×48，train=8 / val=4，全部 2 epoch。


## 全表

| 方法 | 家族 | 参数(M) | 训练(s) | 推理(ms) | Dice | IoU | BF1 | HD95 | 备注 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| UNet3D | cnn | 0.34 | 3.4 | 29.6 | 0.653 | 0.488 | 0.708 | 12.16 | 经典3D U-Net (Cicek 2016)。3层encoder-decoder + skip。 |
| AttentionUNet | cnn | 0.34 | 3.5 | 28.0 | 0.153 | 0.083 | 0.159 | 15.12 | U-Net + attention gate on skip (Oktay 2018)。对小病灶友好。 |
| ResidualUNet | cnn | 0.35 | 3.4 | 34.2 | 0.459 | 0.300 | 0.243 | 18.07 | nnU-Net 风格 residual encoder-decoder。conv 内加 shortcut。 |
| VNet | cnn | 1.77 | 9.1 | 45.9 | 0.434 | 0.278 | 0.527 | 14.49 | V-Net (Milletari 2016)。level 内 residual，PReLU 激活。 |
| UNet++ | cnn | 0.39 | 7.0 | 43.3 | 0.714 | 0.559 | 0.779 | 12.39 | UNet++ (Zhou 2018) 嵌套 dense skip。桥接编解码语义 gap。 |
| MedNeXt | cnn | 0.12 | 5.2 | 14.4 | 0.000 | 0.000 | 0.000 | nan | ConvNeXt-in-3D + inverted bottleneck (Roy 2023)。参数少 / 表达强。 |
| nnU-Net | cnn | 0.34 | 3.6 | 50.0 | 0.569 | 0.401 | 0.658 | 2.17 | nnU-Net (Isensee 2020) 核心：数据自适配 + residual + deep supervision。 |
| TransUNet3D | transformer | 0.43 | 3.6 | 28.3 | 0.594 | 0.424 | 0.620 | 11.77 | CNN 编码 + 瓶颈 ViT + CNN 解码。局部特征做完 patch 化后跑 self-attn。 |
| UNETR | transformer | 0.96 | 399.1 | 663.1 | 0.000 | 0.000 | 0.000 | nan | 纯 ViT encoder + 多层 skip；CNN decoder 融合。MONAI 主打模型。 |
| SwinUNETR | transformer | 0.20 | 3.6 | 63.9 | 0.705 | 0.545 | 0.811 | 12.61 | Swin 层级 encoder（window + shifted-window attention）+ CNN decoder。 |
| SegFormer3D | transformer | 0.10 | 1.6 | 25.3 | 0.000 | 0.000 | 0.000 | nan | MiT 层级 + 全 MLP decoder。SR-attention 降复杂度。 |
| U-Mamba | mamba | 0.37 | 16.0 | 151.4 | 0.793 | 0.658 | 0.875 | 13.01 | U-Net + 瓶颈 Bi-Mamba (Ma 2024)。线性复杂度替代 attention。 |
| SegMamba | mamba | 0.28 | 7.6 | 112.1 | 0.642 | 0.474 | 0.719 | 12.12 | 多尺度 encoder + Tri-orientated Mamba (TOM)。3D 专属方向融合。 |
| Mamba-UNet | mamba | 0.19 | 13.6 | 144.8 | 0.507 | 0.341 | 0.349 | 6.11 | 全 Mamba 编解码骨架 (Wang 2024)，替代 conv 的建模主干。 |
| StarDist3D | classical | 0.34 | 3.8 | 69.4 | 0.691 | 0.529 | 0.774 | 12.67 | 对每个体素回归'到最近背景的距离'（简化：不含 rays）。分水岭思路的可微版。 |
| Cellpose3D | classical | 0.34 | 3.8 | 66.4 | 0.298 | 0.175 | 0.367 | 18.33 | 回归指向实例中心的 3D 向量场（Stringer 2021）。跟踪流场合并像素。 |
| MedSAM-3D | prompt | 0.11 | 3.1 | 70.2 | 0.025 | 0.013 | 0.053 | 18.50 | SAM 风格：ViT encoder + prompt(bbox) 通道；prompt-conditioned mask 解码。 |
| nnInteractive | prompt | 0.34 | 3.9 | 39.6 | 0.539 | 0.371 | 0.393 | 11.53 | 点击式交互分割（Isensee 2025）。输入 image + click Gaussian channel。 |
| GaussianSplat | hybrid | 0.04 | 2.8 | 60.8 | 0.001 | 0.000 | 0.004 | 17.20 | 把分割 mask 参数化为 N 个 3D Gaussian，可微渲染到体素网格。适合 blob。 |

## 按家族小结

- **cnn** (7 methods): mean Dice = 0.426, mean params = 0.52 M
- **transformer** (4 methods): mean Dice = 0.325, mean params = 0.42 M
- **mamba** (3 methods): mean Dice = 0.648, mean params = 0.28 M
- **classical** (2 methods): mean Dice = 0.494, mean params = 0.34 M
- **prompt** (2 methods): mean Dice = 0.282, mean params = 0.22 M
- **hybrid** (1 methods): mean Dice = 0.001, mean params = 0.04 M