# 基于 BLIP 的图像自动描述生成

> 深圳大学人工智能实验 —— 使用 BLIP 多模态预训练模型，实现图像到自然语言描述的端到端生成

---

## 实验目的

- 了解多模态学习（Multimodal Learning）的基本概念，理解图像与文本两种模态如何在同一模型中联合建模
- 掌握 Image Captioning（图像描述生成）任务的原理：模型以图像为输入，自回归地逐词生成自然语言描述
- 了解 BLIP（Bootstrapping Language-Image Pre-training）模型的架构与工作原理
- 学会使用 Hugging Face Transformers 库调用预训练多模态模型
- 能够对推理结果进行可视化展示，并通过翻译模型将英文描述转换为中文

---

## 项目结构

```
基于BLIP的图像自动描述生成/
├── README.md                # 项目说明文档
├── caption.py               # 单张图片描述生成脚本
├── batch_caption.py         # 批量图片处理脚本
├── caption_result.jpg       # 单张图片运行结果（运行后自动生成）
├── results.txt              # 批量处理结果（运行后自动生成）
└── images/                  # 测试图片目录
    ├── street.jpg           # 街景图片
    ├── park.jpg             # 公园图片
    ├── room.jpg             # 室内图片
    └── ...                  # 更多测试图片
```

## 测试结果

以下是对测试图片进行描述生成的结果展示：

### 1. cat.png

![cat.png](images/cat.png)

- **英文描述**：a cat laying on the ground next to a red door
- **中文描述**：一只猫躺在地上 旁边的红色门

### 2. park.jpg

![park.jpg](images/park.jpg)

- **英文描述**：a park with a bench and trees
- **中文描述**：一个有长凳和树木的公园

### 3. room.jpg

![room.jpg](images/room.jpg)

- **英文描述**：a living room with a couch, a table, and a television
- **中文描述**：客厅,有沙发、桌子和电视机

### 4. street.jpg

![street.jpg](images/street.jpg)

- **英文描述**：a red car is parked in front of a building
- **中文描述**：一辆红色车停在大楼前面

---

## 环境要求

### Python 版本

- Python 3.9+

### 依赖库

| 库 | 版本 | 用途 |
|---|---|---|
| torch | ≥ 2.0 | 深度学习框架（需 CUDA 版本以启用 GPU） |
| torchvision | ≥ 0.15 | 视觉工具库 |
| transformers | ≥ 4.30 | 加载 BLIP 模型和翻译模型 |
| sentencepiece | ≥ 0.1.99 | 翻译模型分词器依赖 |
| sacremoses | ≥ 0.1.1 | 翻译模型预处理依赖 |
| pillow | ≥ 9.0 | 图片读取与处理 |
| matplotlib | ≥ 3.5 | 结果可视化 |
| numpy | ≥ 1.21 | 数值计算 |

### 硬件要求

- **GPU（推荐）**：NVIDIA 显卡，显存 ≥ 4GB，支持 CUDA
- **CPU（可用）**：推理速度较慢，单张图片约 10-30 秒

---

## 环境配置

### 方式一：使用已有 conda 环境

```bash
# 激活环境（以 base 为例）
conda activate base

# 安装缺失依赖
pip install transformers sentencepiece sacremoses
```

### 方式二：新建独立环境

```bash
# 创建新环境
conda create -n blip python=3.10 -y
conda activate blip

# 安装 PyTorch（GPU 版本，CUDA 12.1）
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121

# 安装其他依赖
pip install transformers sentencepiece sacremoses pillow matplotlib
```

### 验证环境

```bash
python -c "import torch; print(f'PyTorch: {torch.__version__}'); print(f'CUDA可用: {torch.cuda.is_available()}')"
```

预期输出：
```
PyTorch: 2.x.x+cu121
CUDA可用: True
```

---

## 使用模型

| 模型 | 大小 | 来源 | 用途 |
|---|---|---|---|
| Salesforce/blip-image-captioning-base | ~900MB | Hugging Face | 图像描述生成 |
| Helsinki-NLP/opus-mt-en-zh | ~300MB | Hugging Face | 英文翻译中文 |

> **注意**：首次运行时会自动下载模型（共约 1.2GB），下载完成后会缓存到本地，后续运行无需重复下载。

---

## 使用方法

### 1. 准备测试图片

在项目根目录下创建 `images/` 文件夹，放入测试图片（支持 jpg、jpeg、png、bmp 格式）：

```bash
mkdir images
# 将图片复制到 images/ 目录下
```

建议准备 5 张以上不同场景的图片（街景、公园、室内、动物、食物等）。

### 2. 单张图片描述

编辑 `caption.py` 中的图片路径：

```python
img_path = "images/your_image.jpg"   # 替换为你的图片路径
```

运行脚本：

```bash
python caption.py
```

**输出内容**：
- 终端打印英文描述、条件描述、中文翻译
- 弹出可视化窗口显示图片与描述
- 保存结果图片为 `caption_result.jpg`

### 3. 批量处理

将所有测试图片放入 `images/` 目录，运行：

```bash
python batch_caption.py
```

**输出内容**：
- 终端逐张打印处理进度和描述结果
- 生成 `results.txt` 文件，包含所有图片的中英文描述

`results.txt` 格式示例：
```
文件：street.jpg
英文：a busy street with cars and people walking on the sidewalk
中文：一条繁忙的街道，有汽车和行人在人行道上行走
----------------------------------------
文件：park.jpg
英文：a park with green trees and a person sitting on a bench
中文：一个有绿树的公园，一个人坐在长椅上
----------------------------------------
```

---

## 代码说明

### caption.py（单张图片）

| 步骤 | 说明 |
|---|---|
| 1. 设备选择 | 自动检测 GPU，优先使用 CUDA |
| 2. 加载 BLIP 模型 | 首次运行自动下载，约 900MB |
| 3. 加载翻译模型 | Helsinki-NLP 英译中模型，约 300MB |
| 4. 读取图片 | 使用 PIL 读取并转为 RGB |
| 5. 无条件生成 | 模型自由描述图片内容 |
| 6. 条件生成 | 给定提示词 `"a photo of"`，模型补全描述 |
| 7. 翻译为中文 | 使用 MarianMT 模型翻译英文描述 |
| 8. 可视化保存 | 使用 matplotlib 绘制结果并保存 |

### batch_caption.py（批量处理）

| 步骤 | 说明 |
|---|---|
| 1. 设备选择 | 自动检测 GPU，优先使用 CUDA |
| 2. 加载模型 | BLIP + 翻译模型，一次性加载 |
| 3. 扫描图片 | 遍历 `images/` 目录下所有图片文件 |
| 4. 逐张处理 | 生成英文描述 → 翻译为中文 |
| 5. 保存结果 | 写入 `results.txt`，UTF-8 编码 |

---

## GPU 加速说明

代码会自动检测并使用 GPU：

```python
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model.to(device)
inputs = processor(image, return_tensors="pt").to(device)
```

- **GPU 模式**：模型和数据均加载到显存，推理速度快
- **CPU 模式**：自动降级，推理速度较慢但功能正常

---

## BLIP 模型架构简介

BLIP 是 Salesforce Research 于 2022 年 ICML 提出的视觉语言预训练模型，核心架构：

```
输入图像
    │
    ▼
┌─────────────────┐
│  视觉编码器      │  ← ViT (Vision Transformer)
│  Image Encoder   │     将图片切分为 patch，提取视觉特征
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│  语言解码器      │  ← 自回归生成
│  Language Decoder │     以视觉特征为条件，逐词生成描述
└────────┬────────┘
         │
         ▼
    输出文本描述
```

**核心能力**：
- 图像理解：识别图片中的物体、场景、动作
- 文本生成：输出自然流畅的英文描述
- 条件生成：支持给定提示词引导生成风格

---

## 常见问题

### Q1: 首次运行很慢？

首次运行需要下载模型（约 1.2GB），请确保网络畅通。下载完成后会缓存到本地，后续运行会快很多。

### Q2: 提示 CUDA 内存不足？

- 关闭其他占用显存的程序
- 或改用 CPU 模式：在代码中将 `device = torch.device("cuda" if ...)` 改为 `device = torch.device("cpu")`

### Q3: 中文翻译不自然？

这是机器翻译模型的固有局限，对复杂长句可能出现语序不自然的情况。

### Q4: 模型对某些图片描述不准确？

BLIP 对常见场景（街道、公园、室内、动物）效果较好，对专业领域图片（医学影像、电路图）效果较差，这与预训练数据分布有关。

---

## 参考资料

- [BLIP 论文](https://arxiv.org/abs/2201.12086) - Salesforce Research, ICML 2022
- [Hugging Face BLIP 模型页](https://huggingface.co/Salesforce/blip-image-captioning-base)
- [Helsinki-NLP 翻译模型](https://huggingface.co/Helsinki-NLP/opus-mt-en-zh)
- [Transformers 库文档](https://huggingface.co/docs/transformers/)
