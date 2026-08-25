# UnderstandingDeepLearning

《Understanding Deep Learning》by Simon J.D. Prince 的 Markdown 版本。

## 项目简介

本项目将《Understanding Deep Learning》电子书（EPUB 格式）转换为结构化的 Markdown 文件，便于阅读、搜索和版本控制。

## 目录结构

```
├── README.md                 # 本文件
├── Understanding_DeepLearning.epub  # 原始电子书
├── epub2md.py                # EPUB 转 Markdown 工具
├── cn/                       # 中文版目录
│   ├── 00_cover.md           # 封面
│   ├── 01_contents.md        # 目录
│   ├── 02_preface.md         # 前言
│   ├── 03_acknowledgments.md # 致谢
│   ├── 04_introduction.md    # 第1章 引言
│   ├── ...
│   ├── 29_index.md           # 索引
│   └── images/               # 图片资源
├── en/                       # 英文版目录
│   ├── 00_cover.md
│   ├── 01_contents.md
│   ├── ...
│   ├── 29_index.md
│   └── images -> ../cn/images # 符号链接，共用图片资源
```

## 内容概览

| 编号 | 章节 | 主题 |
|------|------|------|
| 1 | 引言 | 深度学习概述 |
| 2 | 监督学习 | 基础概念 |
| 3 | 浅层神经网络 | 感知机、激活函数 |
| 4 | 深度神经网络 | 多层网络、反向传播 |
| 5 | 损失函数 | 交叉熵、MSE 等 |
| 6 | 模型拟合 | 优化算法、梯度下降 |
| 7 | 梯度与初始化 |  vanishing/exploding gradients |
| 8 | 性能度量 | 准确率、召回率、ROC |
| 9 | 正则化 | Dropout、BatchNorm、权重衰减 |
| 10 | 卷积网络 | CNN、图像处理 |
| 11 | 残差网络 | ResNet、跳跃连接 |
| 12 | Transformer | 注意力机制、自注意力 |
| 13 | 图神经网络 | GNN、图结构数据 |
| 14 | 无监督学习 | 聚类、降维 |
| 15 | 生成对抗网络 | GAN、生成模型 |
| 16 | 归一化流 | Normalizing Flows |
| 17 | 变分自编码器 | VAE |
| 18 | 扩散模型 | Diffusion Models |
| 19 | 强化学习 | RL、策略梯度 |
| 20 | 深度学习为何有效？ | 理论解释 |
| 21 | 深度学习与伦理 | 公平性、隐私、可解释性 |
| 附录 | 数学基础 | 符号、线性代数、概率论 |

## 使用说明

### 阅读

直接在 Markdown 阅读器中打开对应章节文件即可。推荐使用支持目录导航的阅读器。

### 重新生成 Markdown

如需从 EPUB 重新生成 Markdown 文件：

```bash
python3 epub2md.py Understanding_DeepLearning.epub cn
```

脚本功能：
- 按 EPUB 书签（目录）拆分为独立章节
- 保留标题层级、斜体、粗体、上下标
- 导出图片到 `images/` 目录
- 自动处理表格、列表、代码块

## 来源

- 书名：Understanding Deep Learning
- 作者：Simon J.D. Prince
- 出版社：MIT Press
- ISBN：978-0262048644

## 许可

本项目仅供学习交流使用。请支持正版图书。
