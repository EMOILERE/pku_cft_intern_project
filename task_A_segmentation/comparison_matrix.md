# 任务 A · 19 种 3D 分割方法对比矩阵

按任务书要求整理五个维度：**输入数据格式 / 主要算法思想 / 适合什么类型图像 /
对三维显微图像的优势和限制 / 用于课题组数据需要做哪些改造**。

## 家族分类总览

| 家族 | 数量 | 代表方法 | 核心洞见 |
|---|---:|---|---|
| CNN | 7 | UNet3D, UNet++, MedNeXt, nnU-Net | 局部感受野 + 编解码 skip；全 3D 医学分割的绝对主力 |
| Transformer | 4 | UNETR, SwinUNETR, TransUNet, SegFormer3D | 全局 attention 建长程依赖；数据 hungry |
| Mamba | 3 | U-Mamba, SegMamba, Mamba-UNet | 线性复杂度 SSM 替代 attention；3D 大体量友好 |
| classical / 输出参数化 | 2 | StarDist, Cellpose | 不直接预测 mask 而是回归距离/流场；小样本更稳 |
| prompt-based | 2 | MedSAM, nnInteractive | 用户 click/bbox 作为条件；SAM 生态入口 |
| hybrid | 1 | Gaussian Splatting | mask 参数化为 N 个 3D Gaussian |

## 五维对比矩阵

### 1. CNN 家族

| 方法 | 输入格式 | 算法思想 | 适合图像 | 3D 显微优势/限制 | 课题组数据改造 |
|---|---|---|---|---|---|
| **UNet3D** (Cicek 2016) | (N,1,Z,Y,X) 单通道 3D 体 | 3-level encoder-decoder + skip；conv+GN+ReLU | 各类 3D 医学 | 优：baseline 稳；限：全局上下文弱 | patch-based sliding window 处理大 tile |
| **AttentionUNet** (Oktay 2018) | 同上 | skip 上加 additive attention gate 抑制背景 | 小病灶/纤细结构 | 优：对稀疏前景友好；限：额外 gate 参数 | 适合胞体+纤维混合样本，无需大改 |
| **ResidualUNet** (nnU-Net 风格) | 同上 | encoder block 内加 residual shortcut | 深/大 patch | 优：训深网络稳；限：参数量↑ | 直接可用 |
| **V-Net** (Milletari 2016) | 同上，通常 128³ | level 内 residual + 5×5×5 大 kernel + PReLU | 医学体积 | 优：感受野大；限：显存↑ | 显微成像分辨率高，需要缩小 kernel 到 3 |
| **UNet++** (Zhou 2018) | 同上 | 嵌套 dense skip 桥接语义 gap；可 deep supervision | 边界要求高 | 优：小样本表现好；限：显存↑ | 直接可用；本次 val Dice 0.71 排名前列 |
| **MedNeXt** (Roy 2023) | 同上 | ConvNeXt 3D block: depth-wise conv + inverted bottleneck + GRN | 通用 3D | 优：参数少（<0.15M vs UNet3D 0.34M）；限：冷启动难 | 需要更多 epoch / 预训练 |
| **nnU-Net** (Isensee 2020) | 5D numpy/NIfTI，附 dataset fingerprint | **数据自适配框架**：patch size / spacing / norm / depth 全自动；deep supervision + 5-fold ensemble + mirror TTA | 通用医学 3D | 优：跨数据集鲁棒；限：训练时长 | fingerprint 提取器要加显微成像的 spacing 单位 |

### 2. Transformer 家族

| 方法 | 输入格式 | 算法思想 | 适合图像 | 3D 显微优势/限制 | 课题组数据改造 |
|---|---|---|---|---|---|
| **TransUNet3D** (Chen 2021) | 同 UNet | CNN encoder + 瓶颈 ViT + CNN decoder | 中等尺寸 | 优：局部+全局兼顾；限：瓶颈处 patch 化损失细节 | 可直接用 |
| **UNETR** (Hatamizadeh 2022) | 同上 | **纯 ViT encoder** + 抽 3 个中间层 skip → CNN decoder | 大 patch (96³+) | 优：全局感受野；限：**数据 hungry**（本次 Dice=0） | **强烈需要预训练**（如 MONAI SwinUNETR-pretrain） |
| **SwinUNETR** (Hatamizadeh 2022) | 同上 | Swin window attention + shifted window，线性复杂度层级编码 | 大 3D 医学 | 优：BraTS SOTA baseline；限：window 大小与 spacing 匹配 | patch size 要能被 window 整除 |
| **SegFormer3D** (Xie 2021 3D) | 同上 | MiT overlapping patch embed + SR-attention + 全 MLP decoder | 效率导向 | 优：参数少；限：冷启动 Dice=0 | 需要更多 epoch |

### 3. Mamba 家族 ★

| 方法 | 输入格式 | 算法思想 | 适合图像 | 3D 显微优势/限制 | 课题组数据改造 |
|---|---|---|---|---|---|
| **U-Mamba** (Ma 2024) | 同 UNet | CNN encoder-decoder + 瓶颈 **Bi-Mamba** (SSM 线性 O(N))；替代 attention | 大 3D 体 | 优：**本次 Dice 0.79 全场最高**；限：selective scan 需要 mamba-ssm CUDA kernel | 生产要装 `mamba-ssm`；本 repo 手写 fallback |
| **SegMamba** (Xing 2024) | 同上 | 每层加 **Tri-orientated Mamba** (TOM)：按 Z/Y/X 三向分别扫描再融合 | 3D 医学专属 | 优：3D 各向异性建模；限：单层 3× 序列扫描慢 | LLSM 天然各向异性，特别适合 |
| **Mamba-UNet** (Wang 2024) | 同上 | 全 Mamba stage 替代 conv 主干 | 长程依赖强 | 优：全局建模；限：浅层展平序列超长（本 repo 只在深层用） | 深层瓶颈处最有效 |

### 4. 输出参数化家族

| 方法 | 输入格式 | 算法思想 | 适合图像 | 3D 显微优势/限制 | 课题组数据改造 |
|---|---|---|---|---|---|
| **StarDist3D** (Weigert 2020) | 同 UNet；GT 需算 distance map | 每体素回归 (a) objectness (b) 到最近背景距离 (c) N 个 ray 方向的距离；星凸包络合并成实例 | 细胞核/blob | 优：小样本稳、无需实例后处理网络；限：只对**星凸对象**准确 | LLSM 细胞核适配好；长纤维不适合 |
| **Cellpose3D** (Stringer 2021) | 同上；GT 需算 flow field | 回归指向实例中心的 3D 向量场 + objectness；推理时跟踪流场合并像素 | 细胞形态各异 | 优：形状不敏感；限：3D 流场追踪慢 | 官方有预训练模型，可 finetune |

### 5. Prompt-based 家族

| 方法 | 输入格式 | 算法思想 | 适合图像 | 3D 显微优势/限制 | 课题组数据改造 |
|---|---|---|---|---|---|
| **MedSAM-3D** (Ma 2024) | (N,2,Z,Y,X)：image + prompt (bbox mask) | ViT encoder + prompt embedding；prompt-conditioned mask decoder | 半自动 | 优：一次点击/框标注就能分割任意结构；限：**需要在原生 SAM 权重上 finetune** | 3D bbox → 2D 逐层 prompt；或用 SAM2 视频推理 |
| **nnInteractive** (Isensee 2025) | 同上；prompt = 点击 Gaussian | 每次交互点击更新前景/背景 click map + 上一步 pred → 网络输出新 mask | 交互式标注 | 优：**极大减少标注量**（3D 全标注很贵）；限：不支持全自动 | 生物学家的交互标注工具，与课题组 label 流程结合 |

### 6. Hybrid

| 方法 | 输入格式 | 算法思想 | 适合图像 | 3D 显微优势/限制 | 课题组数据改造 |
|---|---|---|---|---|---|
| **Gaussian Splatting** (2024+) | 同 UNet | mask 参数化为 N 个可学习 3D Gaussian，可微地 splat 到体素网格；`occ = 1 - Π(1-gᵢ)` | 稀疏 blob 目标 | 优：**极小参数量**（~36K）；限：难拟合复杂结构，本次 Dice≈0 | 用于粗定位/中心检测；作为 StarDist 的候选生成器 |

## 关键观察（PPT 讲稿用）

1. **U-Mamba 冷启动效果最好（0.79 Dice）**：2 epoch 就能显著超过 UNet3D
   / SwinUNETR，验证了 SSM 在 3D 体量下的线性复杂度优势 —— 对 LLSM 这种
   动辄 GB 级的单帧非常契合。
2. **UNet++ / SwinUNETR / StarDist3D 都能到 0.7+**：小数据低 epoch 下，
   ①稠密 skip / ②数据 hungry 型 Swin 已经能压缩 gap（本次 SwinUNETR
   只有 0.2M 参数）/ ③输出参数化（距离图）跟合成数据完美对上。
3. **UNETR / MedNeXt / SegFormer3D / MedSAM / GaussianSplat 冷启动 Dice=0**：
   证明"复杂架构 + 无预训练 + 小数据"是三重打击，实际部署这些方法**必须**
   加预训练权重或数据规模。
4. **nnU-Net HD95 = 2.17 最低**：即使 Dice 不是最高，deep supervision + mirror
   TTA 让边界指标最好。这是 nnU-Net 稳的核心。
5. **Prompt 家族（nnInteractive 0.54 / MedSAM 0.03）分歧巨大**：点击 Gaussian 是
   轻量、局部 prompt，SAM bbox 需要网络已经学过"prompt→mask"的先验，冷启动完全
   学不到。这印证了 SAM 生态**离不开大规模预训练**。

## 用于课题组数据的通用改造清单

不论选哪个方法，落地 LLSM 数据都要处理：

- **spacing 各向异性**（dz 0.4 µm vs dx 0.104 µm，比值 ~4:1）→ 卷积核用非对称
  kernel 或 anisotropic patch，patch size 优先在 z 方向变短
- **前景稀疏**（细胞核 <1% 体积占比）→ Dice loss、Focal loss 或 hard mining
- **单 patch 装不下**大 tile → sliding window inference + Gaussian weighting 融合
- **无标注**是常态 → prompt-based / 自监督（MedSAM 3D adapter、DINOv2 3D、
  MAE 3D pretrain）
- **数据吞吐**：Zarr chunked 存储 + 多进程 DataLoader（对齐 PetaKit5D 的 I/O
  设计）
