# 数据生成说明文档 (Data Generation Documentation)

## 概述 (Overview)
数据生成过程分为两个阶段：
1.  **Stage 1**: 简单、分离的高斯分量 (用于初始训练)。
2.  **Stage 2**: 复杂、混合的高斯分量，带有统计验证 (用于困难样本训练)。

两个脚本负责处理此过程：
*   `data_generate.py`: 用于生成 Stage 1 和 Stage 2 数据的主脚本 (串行)。
*   `data_generate_parallel.py`: 用于并行生成 Stage 2 数据的优化脚本。

## 1. Stage 1 生成 (`generate_stage1_dataset`)
创建分量分离良好的简单数据集。

### 关键特性
*   **分离约束**: 强制分量之间保持最小分离度 (`sep_k * max(sigma_i, sigma_j)`)，以防止严重重叠。
*   **参数**:
    *   `K`: 在 `[1, k_max]` 范围内随机采样。
    *   `sigma`: 在通道单位内均匀采样 (`sigma_min` 到 `sigma_max`)。
    *   `mu`: 在 `[0, 1]` 范围内均匀采样 (考虑边缘边距)。
    *   `A`: 均匀采样 (`A_min` 到 `A_max`)。
*   **噪声**: 基于目标信噪比 (SNR) 范围添加 (`minsnr_min` 到 `minsnr_max`)。
*   **输出**: 返回光谱和元数据 (真值参数)。注意，对于 Stage 1，“模拟真值 (Simulated Truth)”直接用作训练目标。

## 2. Stage 2 生成 (`generate_stage2_dataset` / `_parallel`)
创建具有混合分量的逼真、具有挑战性的数据集，并使用统计模型选择 (BIC) 来定义真值 (Ground Truth)。

### 生成逻辑
1.  **模拟 (物理现实)**:
    *   **K_sim**: 分量数量，从 `[k_min_belend, k_max_belend]` 中采样。
    *   **放置策略**: 使用“随机游走 (Random Walk)”方法放置相对位置，由 `d_min` 和 `d_max` 控制 (以组合 sigma 为单位的分离度)。
        *   允许受控混合 (例如，`d_min=1.5` 允许部分重叠)。
    *   **参数**: `A`, `mu`, `sigma` 采样方式与 Stage 1 类似，但针对混合情况调整了范围。
    *   **噪声**: 添加噪声以创建“噪声光谱”。

2.  **统计推断 (标记过程)**:
    *   由于混合使得“真实”分量数量变得模糊 (例如，两个非常接近的高斯看起来像一个)，我们不盲目信任 `K_sim`。
    *   **曲线拟合**: 使用 `scipy.optimize.curve_fit` 对噪声光谱拟合 1 到 `K_fit_max` 个高斯模型。
    *   **模型选择 (BIC)**: 计算每个拟合的贝叶斯信息准则 (BIC)。
        *   公式: $BIC = n \cdot \ln(RSS/n) + k \cdot \ln(n)$
        *   其中 $n$ 是数据点数量 (512)，$RSS$ 是残差平方和 (Residual Sum of Squares)，$k$ 是自由参数数量 ($3 \times \text{分量数}$)。
    *   **简约原则 (Parsimony Principle)**: 使用阈值 (`delta_bic_accept`) 选择 `K_true` (标签)。它选择能“几乎同样好”地解释数据的最简单模型 (最小 K)。
        *   如果分量混合太严重或太微弱，`K_true` 可能小于 `K_sim`。

3.  **质量控制 (拒绝采样)**:
    *   拒绝拟合失败或 `Reduced Chi2` 过高 (拟合差) 的样本。
    *   拒绝 `K_true` 与 `K_sim` 差异显著 (例如 `|K_sim - K_true| > 1`) 的样本，确保数据集专注于“可分辨”或“接近可分辨”的案例，而不是完全模糊的案例。

### 并行生成 (`data_generate_parallel.py`)
*   包装了 Stage 2 的单样本生成逻辑。
*   使用 `joblib` 和 `multiprocessing` 在多个 CPU 核心上生成样本批次。
*   通过 (`base_seed + offset`) 仔细处理随机种子，确保可复现性。
*   支持追加到现有的 `.npz` 文件 (`--add_number`)。

## 输出格式 (`.npz`)
生成的数据保存为压缩的 NumPy 文件，包含：
*   `spectra`: (N, 512) - 噪声输入光谱。
*   **元数据数组** (N, k_max):
    *   `A`, `mu`, `sigma`, `mask`: **目标 (Target)** 参数 (源自统计拟合, `K_true`)。
    *   `A_sim`, `mu_sim`, `sigma_sim`, `mask_sim`: **模拟 (Simulation)** 参数 (物理真值, `K_sim`)。
    *   `K_true`, `K_sim`: 分量计数。
    *   `BIC_1toK`: 所有拟合模型的 BIC 值。
    *   `noise`, `max_snr`, `min_snr`, `chi2`: 质量指标。

## 使用示例

**生成 Stage 1 数据 (简单):**
```bash
python data_generate.py --stage stage1 --num_sample 1000 --prefix my_stage1
```

**生成 Stage 2 数据 (复杂, 并行):**
```bash
python data_generate_parallel.py --num_sample 5000 --n_jobs 8 --prefix my_stage2
```

**可视化现有数据:**
```bash
python data_generate.py --justshow ./sim_data/my_stage2.npz --shownum 5
```
