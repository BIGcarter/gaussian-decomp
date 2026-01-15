# GaussianDETR1D 模型说明文档

## 概述 (Overview)
`GaussianDETR1D` 是一个基于 DETR (Detection Transformer) 的架构，专为一维高斯分解任务设计。它处理 1D 光谱数据，以检测并参数化多个高斯分量。该模型结合了用于特征提取的 CNN 主干网络 (Backbone) 和用于分量检测的 Transformer 编码器-解码器。

## 架构组件 (Architecture Components)

### 1. 主干网络 (Backbone - ResNet 特征提取器)
主干网络将输入的一维信号 (B, 1, L) 处理为高级特征 (B, 128, L/4)。
*   **Stem 层**:
    *   Conv1d (k=7, s=1, p=3) -> GroupNorm -> ReLU
    *   **CoordConv & SigmaConv**: 输入前在通道维度拼接坐标网格 `x` ($[0, 1]$) 和平方坐标网格 `x^2`。
    *   变换输入通道: 3 (1 spectral + 1 coord + 1 sigma_coord) -> 32
    *   保持序列长度: L -> L
*   **Stage 1**:
    *   3 x `ResidualBlock1D` (32 -> 64 通道)
    *   无下采样
*   **Downsample 1**:
    *   Conv1d (k=3, s=2, p=1) -> GroupNorm -> ReLU
    *   通道数: 64 -> 128
    *   长度: L -> L/2
*   **Stage 2**:
    *   3 x `ResidualBlock1D` (128 -> 128 通道)
*   **Downsample 2**:
    *   Conv1d (k=3, s=2, p=1) -> GroupNorm -> ReLU
    *   通道数: 128 -> 128
    *   长度: L/2 -> L/4
*   **Stage 3**:
    *   3 x `ResidualBlock1D` (128 -> 128 通道)

### 2. 位置嵌入 (Positional Embedding)
*   **类**: `PositionEmbedding1D`
*   **方法**: 正弦位置编码 (具有不同频率的正弦/余弦函数)。
*   **维度**: 匹配 `d_model` (128)。
*   在进入 Transformer 之前添加到特征中。

### 3. Transformer
*   **类**: `DETRTransformer` (包装了标准的 Encoder/Decoder 层)
*   **配置**:
    *   `d_model`: 128
    *   `nhead`: 4
    *   `num_encoder_layers`: 4
    *   `num_decoder_layers`: 6 
    *   `dim_feedforward`: 256
    *   `dropout`: 0.1
*   **Transformer Encoder**:
    *   由 `num_encoder_layers` 个 `TransformerEncoderLayer` 堆叠而成。
    *   **Encoder Layer 结构** (Post-Norm 默认配置):
        1.  **Self-Attention**: Multi-Head Attention，Query=Key=Value=Src (加入位置编码)。
        2.  **Add & Norm**: 残差连接后接 LayerNorm。
        3.  **Feed Forward**: Linear -> Activation (ReLU) -> Dropout -> Linear。
        4.  **Add & Norm**: 残差连接后接 LayerNorm。
    *   **作用**: 处理主干网络输出的特征，利用 Self-Attention 聚合全局上下文信息。
*   **Transformer Decoder**:
    *   由 `num_decoder_layers` 个 `TransformerDecoderLayer` 堆叠而成。
    *   使用可学习的 `query_embed` 作为初始输入。
    *   **Decoder Layer 结构** (Post-Norm 默认配置):
        1.  **Self-Attention**: Multi-Head Attention，Query=Key=Slot (加入 Query Pos Embedding)。促进 Slot 之间的交互与协作 (隐式 NMS)。
        2.  **Add & Norm**: 残差连接后接 LayerNorm。
        3.  **Cross-Attention**: Multi-Head Attention，Query=Slot (加入 Query Pos Embedding)，Key=Value=Encoder Output (加入 Pos Embedding)。让 Slot 关注编码器输出的特征图。
        4.  **Add & Norm**: 残差连接后接 LayerNorm。
        5.  **Feed Forward**: Linear -> Activation (ReLU) -> Dropout -> Linear。
        6.  **Add & Norm**: 残差连接后接 LayerNorm。
    *   **Queries**: `K_max` 个可学习的嵌入 (代表潜在的高斯分量)。

### 4. 预测头 (Prediction Heads)
两个多层感知机 (MLP) 将 Transformer 输出 (`d_model`) 投影到特定任务的输出：

*   **分类头 (`class_head`)**:
    *   **结构**: MLP (128 -> 32 -> 128 -> 1)
    *   **输出**: 每个 Query 输出 1 个值 (分量存在的 Logit)。
    *   **初始化**: 偏置设置为 `-log((1-0.01)/0.01)`，以便在初始阶段优先考虑低概率 (背景)。

*   **参数头 (`param_head`)**:
    *   **结构**: MLP (128 -> 64 -> 128 -> 3)
    *   **输出**: 每个 Query 输出 3 个值，对应原始高斯参数：
        1.  `a_raw` -> `A` (幅度): 通过 `Softplus` 激活。
        2.  `mu_raw` -> `mu` (位置): 通过 `Sigmoid` 激活 (范围 0-1)。
        3.  `sigma_raw` -> `sigma` (宽度): 通过 `Softplus` + 1e-4 激活。
    *   **初始化**: 特定偏置设置，使优化从预期的范围开始 (A ~ 0.1, sigma ~ 0.01)。

## 输入和输出 (Inputs and Outputs)
*   **输入**: 形状为 `(Batch_Size, 1, Length)` 的 `x` 张量。
*   **输出字典**:
    *   `"pred_logits"`: `(Batch_Size, K_max, 1)` - 分量置信度分数。
    *   `"pred_params"`: `(Batch_Size, K_max, 3)` - 预测参数 `[A, mu, sigma]`。

## 关键特性 (Key Features)
*   **端到端检测**: 使用固定数量的 Query (`K_max`) 通过集合损失 (匈牙利匹配) 预测可变数量的分量。
*   **残差块**: 使用带有可选 GroupNorm 的 ResNet 风格 1D 块。
*   **自定义初始化**: 头部偏置经过精心初始化，以稳定早期训练 (防止因初始参数猜测不佳导致发散)。


## Todo
* 数据增强：生成数据的时候，生成长度不一的数据，输入模型前插值或降采样到固定长度（512），让模型提前适应不同长度的输入