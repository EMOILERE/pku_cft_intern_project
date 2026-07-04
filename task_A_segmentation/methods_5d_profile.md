# 任务 A · 19 种方法 · 五维详细档案

按任务书要求，对每个方法展开 **5 维**：
1. 输入数据格式
2. 主要算法思想
3. 适合处理什么类型图像
4. 对三维显微图像的优势与限制
5. 用于课题组数据需要做哪些改造

---

## 一、CNN 家族（7 种）

### 1. UNet3D (Cicek 2016) · Dice 0.65

- **输入数据格式**：`(N, 1, Z, Y, X)` float32 [0,1]。单通道 3D 体素张量；输入分辨率通常 128³ 或按 patch 切分。GT mask 为 `(N, 1, Z, Y, X)` 二值张量。
- **主要算法思想**：3 层 encoder-decoder + skip connection。encoder 每层双 3×3×3 conv + downsample，语义抽象；decoder 反卷积上采并 concat 对应 encoder 特征，恢复空间细节。skip connection 是把"高分辨率低语义"的浅层和"低分辨率高语义"的深层拼接，让分割 mask 兼有边界锐度和全局识别。
- **适合处理什么类型图像**：几乎所有 3D 医学模态（MRI、CT、显微、CBCT），前景占比 5%-30% 时最稳。
- **优势与限制**（对 3D 显微）：✅ baseline 稳、参数量小（0.34M）、快；⚠️ 局部感受野，全局上下文弱；⚠️ 对各向异性 spacing 不敏感（用对称 kernel 时浪费）。
- **课题组改造**：① 对 LLSM 用**非对称 kernel** (e.g. z:1×3×3, xy:3×3×3) 匹配 4:1 各向异性 spacing；② 大 tile 用 **patch-based sliding window** 推理 + Gaussian weighting 融合；③ Dice loss 处理前景稀疏。

### 2. AttentionUNet (Oktay 2018) · Dice 0.15

- **输入数据格式**：同 UNet3D。
- **主要算法思想**：在每个 skip connection 上加 **attention gate**：把 decoder 端上采后的 gate 信号和 encoder 端 skip 信号一起做 additive attention（Wg(g) + Wx(x) → ReLU → 1×1 conv → sigmoid）产出一个 (0,1) attention mask，逐通道加权 encoder 特征，抑制背景响应。
- **适合处理什么类型图像**：**小病灶 / 纤细结构**（肝转移、血管、纤维），需要抑制大量背景干扰的场景。
- **优势与限制**：✅ 对稀疏前景抑制效果好；⚠️ 冷启动本次 Dice 只有 0.15，因为 attention gate 需要更多 epoch 才能学到有意义的加权；⚠️ 额外 gate 参数增加约 1% 参数量。
- **课题组改造**：适合胞体+纤维混合样本；建议先 pretrain UNet 主干再 finetune attention gate；对显微成像的多光片可以给每个通道单独一套 gate。

### 3. ResidualUNet (nnU-Net 风格) · Dice 0.46

- **输入数据格式**：同 UNet3D。
- **主要算法思想**：encoder 每层的 conv block 内加 **residual shortcut**（block(x) + x）。这让梯度能直接从深层反传到浅层，训练更深、更宽的网络时不再受梯度衰减困扰。是 nnU-Net-v2 里 default 使用的 backbone。
- **适合处理什么类型图像**：**大 patch (128³+) / 深网络场景**。
- **优势与限制**：✅ 训深网络稳；⚠️ 参数量↑（0.35M）；⚠️ 冷启动 residual 需要几个 epoch 才能激活；⚠️ 单纯 residual 不解决数据不足问题。
- **课题组改造**：作为 nnU-Net-v2 官方 backbone 直接可用；如需追求 SOTA，配合 deep supervision + mirror TTA 使用。

### 4. V-Net (Milletari 2016) · Dice 0.43

- **输入数据格式**：`(N, 1, D, H, W)`，原文常用 128³ 或 volumetric MRI 全体。
- **主要算法思想**：类似 U-Net 但用 **5×5×5 大卷积核 + PReLU + level 内 residual + strided-conv 下采**。原文首创的 **Dice loss** 也在这里提出，直接优化 Dice 而非 pixel-wise CE。
- **适合处理什么类型图像**：**前景占比中等的医学体积**（前列腺、心脏、大器官）。
- **优势与限制**：✅ 感受野大（5×5×5）；⚠️ 显存占用高（1.77M 参数是 UNet3D 的 5 倍）；⚠️ 5×5 kernel 对 LLSM 高分辨率 xy 是浪费。
- **课题组改造**：kernel 缩到 3×3×3；对稀疏前景保留 Dice loss；用 GroupNorm 替代 BN（batch 小）。

### 5. UNet++ (Zhou 2018) · Dice 0.71 ★

- **输入数据格式**：同 UNet3D。
- **主要算法思想**：**嵌套 dense skip**。传统 U-Net 只有单层 skip；UNet++ 在 encoder 和 decoder 之间填满一个稠密的 conv block 网格，即 X[i,j] = conv(cat(X[i,0..j-1], up(X[i+1, j-1])))。这样浅层和深层特征之间的语义 gap 被逐步桥接，同时可接 deep supervision。
- **适合处理什么类型图像**：**边界要求高的医学分割**（息肉、皮肤病变、微小病灶）。
- **优势与限制**：✅ 本次 Dice 0.71 排前三；✅ 小样本下表现好；⚠️ 显存占用比 UNet3D 高 1.5-2 倍（多个 dense 节点）；⚠️ deep supervision 头需要额外设计。
- **课题组改造**：直接可用，对 LLSM 胞体+纤维的边界锐化非常有利；建议 4-level 版本适配大 tile。

### 6. MedNeXt (Roy 2023) · Dice 0 ✗ (冷启动)

- **输入数据格式**：同 UNet3D。
- **主要算法思想**：把 U-Net 的 conv block 换成 **ConvNeXt 3D block**：depth-wise 7×7×7 conv → GroupNorm → 1×1 pointwise → GELU → 1×1 pointwise（inverted bottleneck）。ConvNeXt 从 ViT 借来的 depth-wise + inverted 设计让参数少但表达强。
- **适合处理什么类型图像**：通用 3D 医学（BraTS、KiTS 等榜单强）。
- **优势与限制**：✅ **参数最少**（0.12M，仅 UNet3D 的 1/3）；⚠️ 冷启动完全学不到（本次 Dice=0）；⚠️ depth-wise 计算图对 3D CUDA kernel 不友好。
- **课题组改造**：**必须预训练**（Kits/BraTS finetune 或自监督）；仅在数据 > 100 例、epoch > 100 时才推荐使用。

### 7. nnU-Net (Isensee 2020) · Dice 0.57 / HD95 = 2.17 ★

- **输入数据格式**：`.nii.gz` / `.nrrd` 或 `numpy .npz` + 每个数据集的 **dataset fingerprint**（voxel spacing、intensity 分布、shape 分布）。
- **主要算法思想**：**"数据驱动的自动化配置框架"** 而不是新架构。核心组件：① fingerprint 提取器自动决定 patch size / spacing / normalization / 网络深度 / batch；② deep supervision 3 个尺度的辅助 output；③ mirror TTA（推理时对 flip 版本平均）；④ 5-fold cross-validation ensemble。
- **适合处理什么类型图像**：**任意 3D 医学模态**，跨数据集鲁棒（BraTS、Medical Decathlon 榜单常年冠军）。
- **优势与限制**：✅ **HD95 = 2.17 全场最低**（deep supervision + mirror TTA）；✅ 跨数据集不需要调参；⚠️ 训练时长（5-fold × 1000 epoch × ensemble）；⚠️ mirror TTA 双倍推理时间。
- **课题组改造**：① fingerprint 提取器要**加显微成像的 spacing 单位**（µm）；② mirror TTA 在 LLSM 上要小心（有些结构非对称）；③ 5-fold ensemble 对显微成像单卡够呛，可用 3-fold。

---

## 二、Transformer 家族（4 种）

### 8. TransUNet3D (Chen 2021) · Dice 0.59

- **输入数据格式**：同 UNet3D，配 3D patch size (2, 4, 4)。
- **主要算法思想**：**CNN encoder + 瓶颈 ViT + CNN decoder** 的混合范式。CNN 提局部特征，最深层 patch 化后送 2-3 层 ViT 建全局依赖，再 upsample 并 skip 到高分辨编码特征。
- **适合处理什么类型图像**：**中等尺寸 (64-128³) 需要全局上下文**的分割。
- **优势与限制**：✅ 局部+全局兼顾；⚠️ 瓶颈处 patch 化会丢细节；⚠️ ViT 部分冷启动难。
- **课题组改造**：patch size 匹配 LLSM 各向异性（用 (1, 4, 4)）；ViT 层数保持 2-4 避免过拟合。

### 9. UNETR (Hatamizadeh 2022) · Dice 0 ✗ (冷启动)

- **输入数据格式**：同 UNet3D，patch (2, 4, 4)，输入通常 96³。
- **主要算法思想**：**纯 ViT encoder**。整个 volume 切成 patch 后一路 transformer，在第 3/6/9/12 层抽出中间 token 作为 U-Net 风格 skip，CNN decoder 依次上采融合。是 MONAI 主打的 3D 医学分割 baseline。
- **适合处理什么类型图像**：**大 patch (96³+)** + 有预训练权重时。
- **优势与限制**：✅ 全局感受野；⚠️ **数据 hungry**（本次冷启动 Dice=0）；⚠️ 训练慢（本次 12s/epoch 是 UNet3D 的 30 倍）；⚠️ 12-layer ViT 参数 0.96M 是 UNet3D 的 3 倍。
- **课题组改造**：**强烈建议加载 MONAI 的 SwinUNETR-pretrain 权重**（在 5000+ CT/MRI 上预训练过）；或者用 UNETR + 自监督 MAE 在 LLSM 上做 pretrain。

### 10. SwinUNETR (Hatamizadeh 2022) · Dice 0.70 ★

- **输入数据格式**：同 UNet3D，输入 shape 要能被 window 大小整除。
- **主要算法思想**：**Swin Transformer 3D encoder**。用 window attention（把 volume 切成小 2³ 或 4³ 窗口，attention 只在窗口内算）把 O(N²) 降到 O(N)；shifted-window 让相邻 window 有交换信息的机会。3-stage 层级下采，配 CNN decoder。
- **适合处理什么类型图像**：**大 3D 医学**（BraTS、AbdomenCT 榜单 top）。
- **优势与限制**：✅ 本次 Dice 0.70 与 UNet++ 并列；✅ 参数仅 0.2M；✅ 线性复杂度；⚠️ patch size 要能被 window 整除；⚠️ shifted-window 的 mask 逻辑在 3D 更复杂。
- **课题组改造**：patch size 从 (2, 4, 4) 调到匹配 LLSM 各向异性；window size 2 或 4 都可以；MONAI 有 SwinUNETR 官方预训练权重可加载。

### 11. SegFormer3D (Xie 2021 · 3D 版) · Dice 0 ✗ (冷启动)

- **输入数据格式**：同 UNet3D。
- **主要算法思想**：**MiT (Mix-Transformer) encoder + 全 MLP decoder**。核心组件：① **overlapping patch embed**（stride < kernel 的 conv 做 patch 化，保持局部连续性）；② **spatial-reduction attention**（key/value 先用 conv 降采，减复杂度）；③ decoder 只用 1×1 conv 把各 stage 特征上采到同分辨率后拼接。
- **适合处理什么类型图像**：**效率导向**的分割场景（自动驾驶、实时）。
- **优势与限制**：✅ 参数最少（0.10M）；⚠️ 冷启动 Dice=0；⚠️ 全 MLP decoder 对边界细节不友好。
- **课题组改造**：需要预训练 + 大数据；不建议作为首选。

---

## 三、Mamba 家族（3 种）★

### 12. U-Mamba (Ma 2024) · Dice 0.79 ★★★ (全场第一)

- **输入数据格式**：同 UNet3D。
- **主要算法思想**：**CNN encoder-decoder + 瓶颈 Bi-Mamba**。核心创新是把 attention 换成 **SSM (Selective State Space Model)**：h_t = A(x_t) · h_{t-1} + B(x_t) · x_t, y_t = C(x_t) · h_t + D · x_t。Δ, A, B, C 都是 input-dependent（selective），复杂度 **O(N)** 而不是 attention 的 O(N²)。
- **适合处理什么类型图像**：**大 3D 体量 / 长序列**——sequence 长度越长，SSM 相对 attention 的加速比越大。
- **优势与限制**：✅ **本次 Dice 0.79 全场最高**；✅ 家族均值 0.647 排第一；✅ 线性复杂度对 GB 级 LLSM 完美对口；⚠️ 生产要装 `mamba-ssm` CUDA kernel（本 repo 用 for-loop fallback，比 kernel 慢 10-50 倍）；⚠️ 序列展平方向敏感。
- **课题组改造**：① 装 `mamba-ssm` 官方 CUDA kernel；② 对 LLSM 用 **Bi-Mamba**（前向+反向）或 4-向 scan；③ 深层瓶颈用 Mamba，浅层保留 conv（避免超长序列 scan 慢）。**入组后我最想深入的方向**。

### 13. SegMamba (Xing 2024) · Dice 0.64

- **输入数据格式**：同 UNet3D。
- **主要算法思想**：在每层 conv block 后加 **Tri-orientated Mamba (TOM)**：把 volume 按 Z、Y、X 三个方向分别 flatten 成 1D 序列，各走一个 Bi-Mamba，再融合。**3D 各向异性建模**是其核心洞见——医学体积在 z 和 xy 方向的语义特性不同，需要独立扫描。
- **适合处理什么类型图像**：**3D 各向异性医学体积**（CT、MRI、LLSM）。
- **优势与限制**：✅ 3D 各向异性方向融合，跟 LLSM 天然匹配；⚠️ 单层 3× 序列扫描慢；⚠️ 融合方式（3 个方向相加）比较原始。
- **课题组改造**：LLSM 的 z 方向 spacing 是 xy 的 4 倍，TOM 的 z 方向 scan 可以用更小的 hidden dim；xy 方向用大 hidden。

### 14. Mamba-UNet (Wang 2024) · Dice 0.51

- **输入数据格式**：同 UNet3D。
- **主要算法思想**：**全 Mamba encoder-decoder 骨架**——每个 stage 用 Bi-Mamba block 替代传统 conv block。是"最激进"的 Mamba 应用。
- **适合处理什么类型图像**：**长程依赖强 / 全局语义主导**的场景（大血管、皮层）。
- **优势与限制**：✅ 全局建模；⚠️ **浅层展平序列超长**（55k tokens）导致 for-loop scan 超慢；⚠️ 全 Mamba 结构没有 conv 的 inductive bias。
- **课题组改造**：**深层瓶颈处放 Mamba，浅层保留 conv**（本 repo 已按此优化）；或用 SS2D（2D selective scan）在 3D 切片上做。

---

## 四、经典 / 输出参数化家族（2 种）

### 15. StarDist3D (Weigert 2020) · Dice 0.69 ★

- **输入数据格式**：`(N, 1, Z, Y, X)` image + **额外的 GT distance map**（每前景体素到最近背景的欧氏距离）。
- **主要算法思想**：不直接预测 mask，而是**每个前景体素回归两个量**：① objectness 概率；② 到最近背景的距离（本 repo 简化版）。原版还会回归 **N 个 ray 方向到边界的距离**，推理时把每个高置信中心的 star-convex 包络合并成实例分割。
- **适合处理什么类型图像**：**细胞核 / blob 状对象**（不规则但大致凸的形状）。
- **优势与限制**：✅ 本次 Dice 0.69；✅ 小样本下稳；✅ 无需实例后处理网络；⚠️ 只对**星凸对象**准确（长纤维、树突不适合）；⚠️ ray 参数化在 3D 计算贵。
- **课题组改造**：LLSM 细胞核适配好；对**长纤维/血管样本需要换 Cellpose**。

### 16. Cellpose3D (Stringer 2021) · Dice 0.30

- **输入数据格式**：`(N, 1, Z, Y, X)` image + **额外的 GT flow field**（3 通道，指向每前景像素所属实例中心的单位向量场）。
- **主要算法思想**：**回归指向实例中心的 3D 向量场** + objectness。推理时用**梯度追踪 (heat propagation)** 把每个像素追到向量场的固定点（实例中心），追到同一个中心的像素合并成一个实例。
- **适合处理什么类型图像**：**形态各异的细胞**（Cellpose 官方在 70000+ 张图训练，对各种细胞类型鲁棒）。
- **优势与限制**：✅ 形状不敏感；⚠️ 3D 流场跟踪慢；⚠️ 冷启动 Dice 0.30（flow field 需要更多 epoch 学出准确方向）。
- **课题组改造**：**官方有 3D 预训练模型 (cyto3)，直接 finetune 是首选**；LLSM 只需微调 3D flow 头。

---

## 五、Prompt 家族（2 种）

### 17. MedSAM-3D (Ma 2024) · Dice 0.03 ✗

- **输入数据格式**：`(N, 2, Z, Y, X)` = image (1ch) + prompt (1ch, bbox mask)。
- **主要算法思想**：**SAM 生态的 3D 适配**。ViT encoder 编码 image + prompt；prompt embedding 用一个 pooling + linear 处理成 prompt token；mask decoder 输出 prompt-conditioned mask。原版 SAM 是"图像 encoder + prompt encoder + lightweight mask decoder"三段式，SAM 生态的核心是 **prompt-conditioned segmentation**。
- **适合处理什么类型图像**：**任意结构 + 用户提供 prompt (bbox/点击)** 的半自动场景。
- **优势与限制**：✅ 只需一次点击/框标注就能分割任意结构；⚠️ **必须在 SAM 原始权重上 finetune**（本次冷启动 Dice=0.03 就是没预训练的证据）；⚠️ SAM 原版是 2D，3D 适配需要逐层 prompt 或用 SAM2 视频推理。
- **课题组改造**：① 加载 **MedSAM 官方 finetune 权重**；② 3D bbox 转成逐层 2D bbox；③ 或用 SAM2 把 3D 当"视频"推理；④ 与生物学家的标注流程结合（bbox 快标签 + 网络出 mask）。

### 18. nnInteractive (Isensee 2025) · Dice 0.54 ★

- **输入数据格式**：`(N, 2, Z, Y, X)` = image + **click Gaussian map**（前景点击处放 Gaussian 峰值）。
- **主要算法思想**：**交互式 3D 分割**。每次交互，系统更新一个"点击图"（前景点击 + 背景点击），与图像和上一步 prediction 一起送入网络，输出新 mask。本 repo 做**一步交互**的简化版：只支持"1 个前景点击"。
- **适合处理什么类型图像**：**极大减少 3D 标注量**——LLSM 单卷动辄百万体素前景，全标注不可能，click-based 是唯一现实路径。
- **优势与限制**：✅ 本次 Dice 0.54（在 prompt 家族里最好）；✅ 点击 Gaussian 是**局部 prompt**，比 SAM 的 bbox 冷启动学得快；⚠️ 不支持全自动；⚠️ 依赖用户 click 质量。
- **课题组改造**：**与课题组的标注 pipeline 结合**——生物学家点几个点，网络出 mask，人工修正后作为新 training data 增量训练。**入组后想深入的第二方向**。

---

## 六、Hybrid（1 种）

### 19. Gaussian Splatting Segmentation (2024+) · Dice 0 ✗ (冷启动)

- **输入数据格式**：`(N, 1, Z, Y, X)`。
- **主要算法思想**：把分割 mask **参数化为 N 个可学习的 3D Gaussian**（每个含中心 μ、协方差 Σ、logit α）。可微地把 Gaussian 渲染到体素网格：occ = 1 - Π(1 - g_i)。跟 3D reconstruction 的 Gaussian Splatting 同宗。
- **适合处理什么类型图像**：**稀疏 blob 状目标**（细胞核检测、点源定位）。
- **优势与限制**：✅ **极小参数量**（0.04M，仅 UNet3D 的 1/8）；⚠️ 冷启动 Dice=0（Gaussian 数量、初始位置都要学）；⚠️ 难拟合复杂结构（长纤维、树突）。
- **课题组改造**：**用作候选生成器**（给 StarDist 提供初始中心点）；或用于**粗定位任务**（判断 tile 里有几个胞体）；或跟 3D-GS 结合做 LLSM 的 novel view synthesis。

---

## 综合对比矩阵

| 方法 | 家族 | Dice | 输入格式 | 核心思想 | 冷启动性能 |
|---|---|---:|---|---|---|
| UNet3D | cnn | 0.65 | 1ch 3D | conv encoder-decoder | ✅ 稳 |
| AttentionUNet | cnn | 0.15 | 1ch 3D | + attention gate | ⚠️ 慢 |
| ResidualUNet | cnn | 0.46 | 1ch 3D | + residual shortcut | ✅ |
| VNet | cnn | 0.43 | 1ch 3D | 大 kernel + residual | ⚠️ 慢 |
| **UNet++** | cnn | **0.71** | 1ch 3D | 嵌套 dense skip | ✅ 最稳前列 |
| MedNeXt | cnn | 0.00 | 1ch 3D | ConvNeXt 3D block | ✗ 需预训练 |
| nnU-Net | cnn | 0.57 | 数据集 + fingerprint | 数据驱动自适配 | ✅ HD95 最低 |
| TransUNet3D | tf | 0.59 | 1ch 3D | CNN + 瓶颈 ViT | ⚠️ |
| UNETR | tf | 0.00 | 1ch 3D | 纯 ViT + 多 skip | ✗ 需预训练 |
| **SwinUNETR** | tf | **0.70** | 1ch 3D | Swin window attn | ✅ 前列 |
| SegFormer3D | tf | 0.00 | 1ch 3D | MiT + 全 MLP | ✗ 需预训练 |
| **U-Mamba** | mamba | **0.79** | 1ch 3D | 瓶颈 Bi-Mamba | ✅✅ 冠军 |
| SegMamba | mamba | 0.64 | 1ch 3D | Tri-orientated Mamba | ✅ |
| Mamba-UNet | mamba | 0.51 | 1ch 3D | 全 Mamba 骨架 | ⚠️ |
| **StarDist3D** | classical | **0.69** | 1ch + dist map | 回归距离图 | ✅ 前列 |
| Cellpose3D | classical | 0.30 | 1ch + flow field | 回归指向中心向量场 | ⚠️ 慢 |
| MedSAM-3D | prompt | 0.03 | 2ch (img+bbox) | SAM 生态适配 | ✗ 需预训练 |
| **nnInteractive** | prompt | **0.54** | 2ch (img+click) | 点击式交互分割 | ✅ prompt 最好 |
| GaussianSplat | hybrid | 0.00 | 1ch 3D | N 个可学 3D Gaussian | ✗ 冷启动难 |
