# MGTANet: Multi-modal Global Token Attention Network for Salient Object Detection

## 项目概述

MGTANet是一个用于显著性目标检测(Salient Object Detection)的深度学习模型，结合了RGB图像和深度信息作为输入，通过多模态融合和全局注意力机制实现更精准的显著性区域预测。

## 主要特点

- 基于Transformer架构的多模态特征融合
- 全局Token注意力机制，有效捕获长距离依赖关系
- 支持RGB-D双模态输入
- 在ORSSD数据集上实现高精度显著性目标检测

## 项目结构

```
MGTANet/
├── MGTANet_test.py       # 模型测试脚本
├── MGTANet_train.py      # 模型训练脚本
├── data.py               # 数据加载和预处理模块
├── dataset/              # 数据集目录
│   └── ORSSD/            # ORSSD数据集
│       ├── test/         # 测试数据
│       └── train/        # 训练数据
├── evaluation/           # 评估相关代码
│   ├── eval_from_imgs.py # 从图像评估模型
│   └── metric.py         # 评估指标
├── model/                # 模型定义
│   ├── MGTANet_models.py # MGTANet网络结构
│   └── caformer.py       # CAFormer骨干网络
├── pytorch_fm/           # F-measure计算模块
├── pytorch_iou/          # IoU计算模块
├── pytorch_ssim/         # SSIM计算模块
├── requirements.txt      # 项目依赖
└── utils.py              # 工具函数
```

## 安装要求

### 依赖环境

- Python 3.6+
- PyTorch 1.7+
- torchvision
- numpy
- PIL/Pillow
- einops
- timm
- mmcv
- imageio

### 安装步骤

1. 克隆项目仓库

```bash
git clone <repository_url>
cd MGTANet
```

2. 安装依赖包

```bash
pip install -r requirements.txt
```

## 数据集准备

本项目使用ORSSD数据集，数据集结构如下：

```
ORSSD/
├── train/
│   ├── image/    # RGB图像
│   ├── gt/       # 真值标注
│   └── depth/    # 深度图像
└── test/
    ├── image/    # RGB图像
    ├── gt/       # 真值标注
    └── depth/    # 深度图像
```

请将数据集下载并按照上述结构放置在`./dataset/ORSSD/`目录下。

## 使用方法

### 训练模型

使用以下命令训练MGTANet模型：

```bash
python MGTANet_train.py --epoch 100 --lr 1e-4 --batchsize 6 --trainsize 384
```

训练参数说明：
- `--epoch`: 训练轮数（默认：100）
- `--lr`: 学习率（默认：1e-4）
- `--batchsize`: 批次大小（默认：6）
- `--trainsize`: 训练图像大小（默认：384）
- `--clip`: 梯度裁剪阈值（默认：0.5）
- `--decay_rate`: 学习率衰减率（默认：0.1）
- `--decay_epoch`: 学习率衰减周期（默认：45）

### 测试模型

使用以下命令测试训练好的模型：

```bash
python MGTANet_test.py --testsize 384
```

测试参数说明：
- `--testsize`: 测试图像大小（默认：384）

测试结果将保存在`./results/ORSSD/`目录下。

## 模型架构

MGTANet模型基于CAFormer骨干网络构建，主要包含以下组件：

1. **特征提取模块**：使用CAFormer从RGB和深度图像中提取特征
2. **多模态融合模块**：融合RGB和深度特征
3. **全局Token注意力机制**：捕获全局上下文信息
4. **预测头**：生成多层次的显著性图预测

## 损失函数

模型训练使用多损失函数组合：
- 二元交叉熵损失(BCE)
- IoU损失
- SSIM损失

## 评估指标

模型性能通过以下指标评估：
- F-measure
- IoU (Intersection over Union)
- SSIM (Structural Similarity Index)

## 注意事项

1. 训练前请确保GPU环境可用，代码默认使用指定GPU设备
2. 数据集路径可以在训练和测试脚本中修改
3. 预训练模型需放置在`./models/MGTANet/`目录下

## 引用

如果您在研究中使用了本项目，请引用相关论文（待补充）。
