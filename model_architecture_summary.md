# GaussianDETR1D 模型架构详解

本文档详细描述了 `GaussianDETR1D` 模型的结构细节，旨在辅助绘制模型架构图。

## 1. 整体架构概览 (High-Level Architecture)

GaussianDETR1D 是一个端到端的一维信号分解模型，结合了卷积神经网络 (CNN) 和 Transformer 的优势。其核心思想类似于 DETR (Detection Transformer)，用于从一维光谱或信号数据中直接预测高斯分量的参数集合。

**模型主要由四个部分组成：**

1.  **输入 (Input)**: 原始一维信号数据。
2.  **骨干网络 (Backbone)**: 基于 ResNet 风格的一维卷积网络，用于提取局部特征并进行下采样。
3.  **Transformer**:
    *   **Encoder**: 增强特征的全局上下文信息。
    *   **Decoder**: 使用可学习的 Query 探测信号中的高斯成分。
4.  **预测头 (Prediction Heads)**: 将 Transformer 的输出映射为最终的高斯参数 ($A, \mu, \sigma$) 和置信度。

---

## 2. 详细子模块说明 (Detailed Sub-modules)

### A. 骨干网络 (Backbone)
**功能**: 将原始信号转换为高维特征表示，并降低时间维度分辨率（总下采样率为 4 倍）。

*   **Stem (初始层)**:
    *   `Conv1d`: 输入通道 1 $\to$ 输出通道 32, Kernel=7, Stride=1, Padding=3。
    *   `GroupNorm` (groups=8) + `ReLU`。
    *   *输出*: `(B, 32, L)`

*   **Stage 1**:
    *   堆叠 3 个 `ResidualBlock1D`。
    *   通道数: 32 $\to$ 64 (在第一个 block 增加)。
    *   *输出*: `(B, 64, L)`

*   **Downsampling 1**:
    *   `Conv1d`: Kernel=3, **Stride=2**, Padding=1。
    *   通道数: 64 $\to$ 128。
    *   `GroupNorm` + `ReLU`。
    *   *输出*: `(B, 128, L/2)`

*   **Stage 2**:
    *   堆叠 3 个 `ResidualBlock1D`。
    *   通道数保持 128。
    *   *输出*: `(B, 128, L/2)`

*   **Downsampling 2**:
    *   `Conv1d`: Kernel=3, **Stride=2**, Padding=1。
    *   通道数保持 128。
    *   `GroupNorm` + `ReLU`。
    *   *输出*: `(B, 128, L/4)`

*   **Stage 3**:
    *   堆叠 3 个 `ResidualBlock1D`。
    *   通道数保持 128。
    *   *输出*: `(B, 128, L/4)`

### B. Transformer
**功能**: 全局信息交互与集合预测。

*   **Positional Embedding**:
    *   采用正弦位置编码 (Sinusoidal Position Embedding)。
    *   注入位置: Backbone 输出的特征图上。

*   **Transformer Encoder**:
    *   层数 (`num_encoder_layers`): 4
    *   输入: Backbone 特征 + 位置编码。
    *   结构: Multi-head Self-Attention $\to$ FeedForward Network (FFN)。
    *   *输出*: Memory 特征 `(B, 128, L/4)`。

*   **Transformer Decoder**:
    *   层数 (`num_decoder_layers`): 6
    *   **Object Queries**: $K_{max}$ 个可学习向量 (Learnable Embeddings)，代表潜在的高斯波峰槽位。
    *   结构:
        1.  Self-Attention (Queries 之间交互)
        2.  Cross-Attention (Queries 查询 Memory 特征)
        3.  FeedForward Network
    *   *输出*: Hidden States `(B, K_max, 128)`。

### C. 预测头 (Prediction Heads)
**功能**: 解码最终参数。所有 Head 共享相同的 MLP 结构设计。

*   **Class Head (分类头)**:
    *   输入: Decoder 输出的 Hidden States。
    *   输出维度: 1 (Logit)。
    *   激活: Sigmoid (隐含在 Loss 中，推理时使用)。表示该分量存在的概率。

*   **Param Head (回归头)**:
    *   输入: Decoder 输出的 Hidden States。
    *   输出维度: 3 (Raw Parameters)。
    *   **参数映射 (Post-processing)**:
        *   **幅度 ($A$)**: `Softplus(raw_A)` (保证非负)
        *   **均值 ($\mu$)**: `Sigmoid(raw_mu)` (归一化位置 [0, 1])
        *   **标准差 ($\sigma$)**: `Softplus(raw_sigma)` (保证非负)

---

## 3. 数据流与张量形状 (Data Flow & Shapes)

假设配置: Batch Size = $B$, 信号长度 $L=1024$, 模型维度 $D=128$, 最大分量数 $K=10$。

| 步骤 | 模块 | 输入形状 | 输出形状 | 备注 |
| :--- | :--- | :--- | :--- | :--- |
| 1 | **Input** | `(B, 1, 1024)` | - | 原始信号 |
| 2 | **Stem** | `(B, 1, 1024)` | `(B, 32, 1024)` | 初步特征提取 |
| 3 | **Backbone** | `(B, 32, 1024)` | `(B, 128, 256)` | 经过 Stage1-3 和 2次下采样 (L/4) |
| 4 | **Pos Embed** | `(B, 128, 256)` | `(B, 128, 256)` | 加法融合位置信息 |
| 5 | **Encoder** | `(B, 128, 256)` | `(B, 128, 256)` | 全局上下文建模 (Memory) |
| 6 | **Decoder** | `queries: (K, 128)`<br>`memory: (B, 128, 256)` | `(B, K, 128)` | Query 探测特征 |
| 7 | **Class Head** | `(B, K, 128)` | `(B, K, 1)` | 存在概率 Logits |
| 8 | **Param Head** | `(B, K, 128)` | `(B, K, 3)` | 原始参数 (Raw A, mu, sigma) |

---

## 4. 组件内部细节 (Component Internals)

### ResidualBlock1D 结构
标准残差块结构：
```mermaid
graph LR
    Input --> Conv1[Conv 3x3]
    Conv1 --> GN1[GroupNorm]
    GN1 --> ReLU1
    ReLU1 --> Conv2[Conv 3x3]
    Conv2 --> GN2[GroupNorm]
    GN2 --> Add((+))
    Input --> Shortcut[Identity or Conv1x1]
    Shortcut --> Add
    Add --> ReLU2 --> Output
```

### MLP Head 结构
带有残差连接的 MLP：
```mermaid
graph TD
    Input --> LN[LayerNorm]
    LN --> Linear1[Linear D -> D/r]
    Linear1 --> GELU
    GELU --> Linear2[Linear D/r -> D]
    Linear2 --> Add((+))
    LN --> Add
    Add --> LinearOut[Linear D -> Out] --> Output
```
