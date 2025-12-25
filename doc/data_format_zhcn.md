# 合成数据格式说明文档 (Data Format Documentation)

## 文件格式
数据以 Python 的 `.npz` (NumPy Compressed Archive) 格式存储。这是一个压缩的归档文件，包含多个命名的 NumPy 数组。

可以使用 `numpy.load()` 函数读取：
```python
import numpy as np
data = np.load("path/to/your/file.npz")
spectra = data["spectra"]
# 访问其他键...
```

## 数组内容详解

### 核心数据
*   **`spectra`**: `float32`, 形状 `(N, 512)`
    *   **描述**: 输入的 1D 光谱数据，包含噪声。
    *   **用途**: 模型的输入特征 ($x$)。
    *   **范围**: 归一化到 [0, 1] 区间（除以峰值）。

*   **`v`**: `float32`, 形状 `(512,)`
    *   **描述**: 光谱对应的 x 轴（速度/通道）坐标，从 0 到 1 线性分布。

### 标签数据 (Target / Ground Truth)
这些是模型训练的目标，基于统计推断 (BIC) 筛选得到的最优解释。这些数据存储在 `npz` 文件的根目录下，但在代码中（如 `utils.py` 的 `GaussianDataset`）通常会被组织成一个字典返回。

*   **`A`**: `float32`, 形状 `(N, K_max)`
    *   **描述**: 高斯分量的幅度 (Amplitude)。
    *   **填充**: 无效的分量位置填充为 0.0。
*   **`mu`**: `float32`, 形状 `(N, K_max)`
    *   **描述**: 高斯分量的位置 (Mean/Position)，范围 [0, 1]。
    *   **填充**: 无效的分量位置填充为 0.0。
*   **`sigma`**: `float32`, 形状 `(N, K_max)`
    *   **描述**: 高斯分量的标准差 (Width/Sigma)，单位为归一化后的通道宽度。
    *   **填充**: 无效的分量位置填充为 0.0。
*   **`mask`**: `float32`, 形状 `(N, K_max)`
    *   **描述**: 分量掩码。1.0 表示该位置有有效分量，0.0 表示填充。
    *   **用途**: 在计算损失函数时，用于屏蔽无效的预测槽位。
*   **`K_true`**: `int32`, 形状 `(N,)`
    *   **描述**: 样本中统计确定的真实分量数量。

### 模拟元数据 (Simulation Metadata)
这些是数据生成时设定的“物理真值”，可能包含不可分辨的混合分量。通常不直接用于训练，但用于评估和分析。

*   **`A_sim`**: `float32`, 形状 `(N, K_max)` - 模拟生成的幅度。
*   **`mu_sim`**: `float32`, 形状 `(N, K_max)` - 模拟生成的位置。
*   **`sigma_sim`**: `float32`, 形状 `(N, K_max)` - 模拟生成的宽度。
*   **`mask_sim`**: `float32`, 形状 `(N, K_max)` - 模拟生成的掩码。
*   **`K_sim`**: `int32`, 形状 `(N,)` - 模拟生成的原始分量数量。

### 质量控制与统计指标 (Quality & Statistics)
用于数据筛选和质量评估的辅助信息。

*   **`noise`**: `float32`, 形状 `(N,)`
    *   **描述**: 添加到该样本的高斯噪声的标准差 (RMS)。
*   **`max_snr`**: `float32`, 形状 `(N,)`
    *   **描述**: 样本的最大信噪比 (Max Peak Amplitude / Noise RMS)。
*   **`min_snr`**: `float32`, 形状 `(N,)`
    *   **描述**: 样本中最小分量的信噪比。
*   **`chi2`**: `float32`, 形状 `(N,)`
    *   **描述**: 统计拟合的约化卡方值 (Reduced Chi-Square)。值越接近 1 表示拟合越好。
*   **`BIC_1toK`**: `float32`, 形状 `(N, K_fit_max)`
    *   **描述**: 尝试拟合 1 到 K 个分量时的 BIC 值列表。
*   **`delta_BIC_1toK`**: `float32`, 形状 `(N, K_fit_max)`
    *   **描述**: 相邻两个 K 值拟合的 BIC 差值 ($BIC_{k-1} - BIC_k$)。

### 数据加载与变换 (Data Loading & Transformation)
虽然 `.npz` 文件中存储的是 NumPy 数组，但在训练时通常使用 `utils.py` 中的 `GaussianDataset` 类进行加载。该类会执行以下关键转换：

1.  **张量转换**: 将所有 NumPy 数组转换为 PyTorch Tensors (`torch.float` 或 `torch.long`)。
2.  **字典打包**: `__getitem__` 方法返回一个包含所有相关数据的字典：
    ```python
    {
        "spectrum": Tensor(512),
        "A": Tensor(K_max), "mu": Tensor(K_max), "sigma": Tensor(K_max), "mask": Tensor(K_max),
        "K": Tensor(1),
        "noise": Tensor(1), "max_snr": Tensor(1), "min_snr": Tensor(1),
        # 以及对应的 _sim 版本
    }
    ```
3.  **兼容性处理**: 
    *   如果没有 `K_true`，会尝试回退到 `K` 或 `K_sim`，最后通过 `mask.sum()` 计算。
    *   如果没有 `_sim` 数据（如旧版 Stage 1 数据），会自动将 Target 数据复制给 `_sim` 字段，保证接口一致性。

## Stage 1 vs Stage 2 的区别

*   **Stage 1 数据**:
    *   分量之间强制分离，无严重重叠。
    *   `K_true` 等于 `K_sim`。
    *   `A`, `mu`, `sigma` 等于 `A_sim`, `mu_sim`, `sigma_sim`。
    *   主要用于模型热身训练。

*   **Stage 2 数据**:
    *   分量允许重叠混合。
    *   `K_true` 是通过 BIC 准则从噪声数据中推断出来的，可能小于 `K_sim`（如果分量不可分辨）。
    *   训练应使用 `A`, `mu`, `sigma` (Target) 而非 `_sim` 版本，以避免强迫模型拟合数学上不存在的信息。
