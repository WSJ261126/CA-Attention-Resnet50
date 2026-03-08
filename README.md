# CA_ResNet50_Research

基于 TrashNet 垃圾分类数据集（6 类，约 2500 张图像），对 ResNet‑50 架构与坐标注意力（Coordinate Attention）进行系统性研究与对比实验。

> ⚠️ **重要说明**：本项目为**教学与研究性质**，实验存在设计问题，结论仅供参考。代码实现可作为深度学习入门学习的参考。

## 项目定位

本项目的定位与价值：

| 定位 | 说明 |
|------|------|
| **教学参考** | 从零实现 ResNet-50 与 CA 模块，适合深度学习初学者 |
| **代码学习** | 完整的训练流程（数据增强、混合精度、训练策略） |
| **论文解读** | 详细的 CA 注意力机制论文解读 |
| **研究借鉴** | 实验设计问题的反思，对设计对照实验有参考价值 |

> **注意**：当前实验结果不能准确反映 CA 模块的真实效果，需要在统一策略下重新实验才能得出可靠结论。

## 实验概述

本项目对比研究了两种模型的性能：

| 模型 | 描述 |
|------|------|
| ResNet‑50 | 从零训练的基线模型（Baseline） |
| ResNet‑50 + CA | 集成坐标注意力的改进版本 |

### 研究目标

1. 验证坐标注意力（CA）在小规模数据集上的有效性
2. 分析 CA 机制对模型收敛速度和最终性能的影响
3. 提供可复现的训练流程与对比分析

---

## 实验结果

### 准确率对比（200 epochs）

| 模型 | 最佳验证准确率 | 训练策略 |
|------|----------------|----------|
| ResNet‑50（基线） | **86.76%** | MixUp，Warmup + CosineAnnealingLR，AMP |
| ResNet‑50 + CA | **85.97%** | MixUp，Warmup + CosineAnnealingLR，AMP，更强的数据增强 |

### 训练曲线对比

![Comparison Result](results/Comparison_Result_200epoches.png)

---

## 实验分析

### 1. 结果分析

- **基线模型（ResNet‑50）**：达到 86.76% 的验证准确率，作为强基线展示了标准 ResNet‑50 在小规模数据集上的潜力
- **CA 增强模型（ResNet‑50 + CA）**：达到 85.97% 的验证准确率，略低于基线

### 2. 可能原因分析

1. **数据集规模限制**：TrashNet 仅约 2500 张图像，CA 模块引入的额外参数在小数据集上可能导致过拟合
2. **CA 模块开销**：CA 模块在每个 Bottleneck 块中增加了约 2.5% 的参数量，对于小数据集而言，额外的复杂度未能带来收益
3. **训练策略差异**：CA 版本使用了更强的数据增强，这可能增加了训练难度
4. **注意力机制适用性**：CA 注意力机制更适合移动端轻量级网络设计，在标准 ResNet‑50 上的效果有限

### 3. 实验设计问题反思

本实验存在以下设计缺陷，影响了对 CA 模块真实效果的准确评估：

#### 3.1 训练轮次不足

- CA 模块增加了约 2.5% 的参数量（~25.6M → ~26.2M）
- 200 epochs 对于更复杂的模型可能不足以充分收敛
- **理论上**：更复杂的模型需要更多训练轮次来学习新增参数

#### 3.2 数据增强策略不一致

- 基线模型与 CA 模型使用了不同的数据增强策略
- CA 版本使用了**更强的数据增强**，这引入了额外变量
- **严格对照实验**：应只改变一个变量（是否加 CA），其他条件保持一致

#### 3.3 正确的改进方案

| 改进项 | 说明 |
|--------|------|
| 统一数据增强 | 两模型使用完全相同的增强策略 |
| 增大训练轮次 | 200 → 300 epochs，或使用 early stopping |
| 变量控制 | 保持学习率、batch_size、optimizer 等完全一致 |

### 4. 结论

- 在本实验设置下，标准 ResNet‑50 基线模型表现优于 CA 增强版本
- 坐标注意力机制并非在所有场景下都能带来提升，尤其在数据集规模较小时
- **重要**：当前结果受限于实验设计问题，不能准确反映 CA 模块的真实效果
- 建议重新设计对照实验（统一增强策略、增大训练轮次）以获得可靠结论

### 5. 改进方向

- 重新训练：统一数据增强策略，训练 300 epochs
- 数据集扩展：在更大规模数据集（如 ImageNet subset）上验证
- 注意力对比：加入 SE、CBAM 等注意力机制进行对比
- 插入位置：尝试仅在后期层添加 CA 模块

---

## 项目结构

```
CA_ResNet50_Research/
├── dataset-resized/              # TrashNet 数据集（6类，约2500张图像）
│   ├── cardboard/
│   ├── glass/
│   ├── metal/
│   ├── paper/
│   ├── plastic/
│   └── trash/
│
├── models/                       # 模型实现
│   ├── Resnet_50.py             # ResNet-50 基线（从零实现）
│   ├── CA_Resnet_50.py          # ResNet-50 + 坐标注意力（CA）
│   └── ca_module.py             # CA 注意力模块（CVPR 2021）
│
├── scripts/                     # 训练脚本
│   ├── compare_plot.py         # 绘制训练对比曲线
│   └── config.yaml             # 配置文件
│
├── results/                     # 训练结果
│   ├── baseline/                # 基线模型结果
│   │   ├── best_resnet50_scratch.pth
│   │   ├── training_curves.png
│   │   └── training_history.npy
│   ├── ca_model/                # CA模型结果
│   │   ├── best_resnet50_ca.pth
│   │   ├── training_curves_ca.png
│   │   └── training_history_ca.npy
│   └── Comparison_Result_200epoches.png  # 200轮对比曲线
│
├── checkpoints/                 # 预训练模型
│   └── best_resnet50_garbage_model.pth
│
├── tests/                       # 测试
│   └── test_model.py
│
├── CA论文精讲.md                # CA注意力机制论文详解
│
├── .gitignore
├── CONTRIBUTING.md
├── LICENSE
├── README.md
└── requirements.txt
```

## 关键文件说明

| 文件 | 说明 |
|------|------|
| `models/Resnet_50.py` | ResNet‑50 从零实现，包含完整的训练逻辑 |
| `models/CA_Resnet_50.py` | 集成 CA 模块的 ResNet‑50 实现 |
| `models/ca_module.py` | 坐标注意力模块，可复用于其他网络 |
| `scripts/compare_plot.py` | 根据训练历史绘制对比曲线 |
| `CA论文精讲.md` | CA注意力机制论文的详细解读，包含完整公式推导和图解 |

---

## 复现指南

1. 安装依赖
   ```bash
   pip install -r requirements.txt
   ```
2. 准备数据集（TrashNet）
   - 下载：https://github.com/garythung/trashnet
   - 放置到项目根目录下的 `dataset-resized/`（ImageFolder 结构，6 类）
3. 训练基线模型（ResNet‑50）
   ```bash
   python models/Resnet_50.py
   ```
4. 训练 CA 版本（ResNet‑50 + CA）
   ```bash
   python models/CA_Resnet_50.py
   ```
5. 生成对比图
   ```bash
   python scripts/compare_plot.py
   ```

结果会分别保存在：
- `results/baseline/`（基线）：最佳权重、训练历史（npy）、训练曲线（png）
- `results/ca_model/`（CA）：最佳权重、训练历史（npy）、训练曲线（png）

---

## 核心技术

### 坐标注意力（Coordinate Attention, CA）

CA 模块来自论文 [Coordinate Attention for Efficient Mobile Network Design (CVPR 2021)](https://arxiv.org/abs/2103.02907)，通过将通道注意力分解为两个并行的一维特征编码过程，同时捕获：
- **通道注意力**：识别"什么"是重要的特征
- **空间注意力**：保留精确的位置信息

在 ResNet‑50 中，CA 模块被插入到每个 Bottleneck 块的最后一个 1×1 卷积之后：

```
x → pool_h (H×1) ┐
                   ├→ concat → conv1 → BN → Hardswish → split → sigmoid → a_h, a_w
x → pool_w (1×W) ┘                                                         ↓
                                                              out = x * a_h * a_w
```

### 模型架构对比

| 模块 | 参数量 | 显存占用 |
|------|--------|----------|
| ResNet‑50 | ~25.6M | 基线 |
| ResNet‑50 + CA | ~26.2M | +2.3% |

### 训练策略

所有模型使用统一的训练配方：
- **MixUp**（alpha=1.0）：通过插值实现标签平滑
- **Warmup + CosineAnnealingLR**：前 5 个 epoch 线性预热，随后余弦退火
- **混合精度（AMP）**：GradScaler + autocast，加速训练
- **梯度裁剪**：max_norm=10.0，防止梯度爆炸
- **参数分组**：BN/偏置不做权重衰减；卷积权重使用 weight_decay=0.01
- **零初始化 BN**：将每个残差块最后的 BN 权重置 0，稳定早期训练
- **Kaiming 初始化**：用于所有卷积层

---

## 数据集

TrashNet —— 将垃圾分类为 6 个类别：
cardboard、glass、metal、paper、plastic、trash

下载地址：https://github.com/garythung/trashnet

项目已包含数据集目录 `dataset-resized/`，结构如下：
```
dataset-resized/
├── cardboard/
├── glass/
├── metal/
├── paper/
├── plastic/
└── trash/
```

---

## 快速开始

```bash
pip install -r requirements.txt
```

训练 ResNet‑50 基线：
```bash
python models/Resnet_50.py
```

训练 ResNet‑50 + CA：
```bash
python models/CA_Resnet_50.py
```

绘制对比图：
```bash
python scripts/compare_plot.py
```

---

## 评测与可视化

### 已记录指标
- 训练/验证 loss 和 accuracy（每 epoch 记录）
- 最佳验证准确率及对应模型权重
- 训练曲线可视化图

### 可视化方式
运行对比绘图脚本生成训练曲线：
```bash
python scripts/compare_plot.py
```

结果保存在 `results/` 目录，包括：
- `results/Comparison_Result_200epoches.png`：200 轮训练对比曲线
- `results/baseline/training_curves.png`：基线训练曲线
- `results/ca_model/training_curves_ca.png`：CA 模型训练曲线

### 可选扩展
- 混淆矩阵分析
- 分类别 F1‑score、Precision、Recall
- 推理耗时对比（FPS）
- Grad-CAM 可视化

---

## 可复用性与扩展建议

- CA 模块可移植：将 `models/ca_module.py` 中的 `CoordAtt` 与 `models/CA_Resnet_50.py` 中的 `CABottleneck` 迁移到其他主干网络的合适位置
- 配置化：如需更灵活控制批大小、epoch、增强强度，可使用 `scripts/config.yaml` 或将脚本参数化
- 模型导出：如需部署，可添加 TorchScript/ONNX 导出与最小推理示例

---

## 常见问题（FAQ）

**Q: 如何运行训练？**
```bash
# 安装依赖
pip install -r requirements.txt

# 训练基线
python models/Resnet_50.py

# 训练CA版本
python models/CA_Resnet_50.py
```

**Q: 结果与预期不符？**
- 已固定随机种子确保可复现
- 检查数据集是否完整（6 类，每类约 400 张）
- 确认 GPU 可用（推荐）

**Q: 显存不足？**
- 减小 `batch_size`（在 config.yaml 或代码中）
- 关闭部分数据增强（如随机旋转、颜色 jitter）

---

## 引用与参考

如果本项目对你的研究或课程有帮助，请引用：

- TrashNet 数据集：https://github.com/garythung/trashnet
- 坐标注意力论文：Hou, Q., Zhou, D., & Feng, J. (2021). Coordinate Attention for Efficient Mobile Network Design. CVPR.

## CA论文精讲

项目中包含详细的 CA 注意力机制论文解读文档 `CA论文精讲.md`，内容包括：

- 论文基本信息与研究背景
- CA核心思想与创新点
- 方向感知池化详解（高度/宽度方向）
- 特征变换与注意力权重生成
- 注意力机制的应用原理（X × a_h × a_w）
- 与其他注意力机制（SE、CBAM、ECA）对比
- 实验结论与分析
- 与本实验的关联

可以通过以下方式查看：
- 直接阅读 `CA论文精讲.md` 文件
- 或使用 Markdown 阅读器打开

---

## 环境

- Python 3.8+
- PyTorch 2.0+
- CUDA 11.8+（推荐 GPU 加速）

## 说明
其实当时很有趣的是，我在跑这个实验的时候对CA注意力机制不是很理解，但是为什么会跑这个实验呢，其实是我当时在做我的第一个项目智能车的时候，智能车需要实现单目测距功能，而单目测距需要依赖于深度信息，所以我就去了解在图像识别中有没有哪一个机制可以提取深度信息，刚好了解到了CA注意力机制，所以就有了这个实验。
所以其实我是跑完实验之后才去深入了解CA注意力机制的，看相关论文的，主打的就是先用后学，大家在学习的过程中也可以借鉴这个思路。但是这个方法存在一个问题就是在用的时候得明确使用条件，适用的场景，要不然效果适得其反。