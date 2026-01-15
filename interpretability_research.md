# 光谱分解模型的可解释性研究方向

理解模型是如何从复杂光谱中“看”到成分，并解耦重叠信号的。

可解释性研究，分为**特征层面**、**注意力机制**、**模型行为**和**物理一致性**四个维度。

## 1. Encoder 特征表示 (Feature Representation)
**目标**：理解 CNN Backbone + Transformer Encoder 提取了什么样的光谱特征。

*   **流形可视化 (t-SNE / UMAP)**
    *   **现状**：`visualize_features.py` 已经实现了对 Encoder 输出特征的 t-SNE 降维，并按“组件数量 (K_sim)”和“总强度 (A_sum)”染色。
    *   **深入方向**：
        *   **按物理参数聚类**：除了成份数量，可以尝试按“重叠程度 (Overlap Ratio)”或“信噪比 (SNR)”对点进行染色。观察模型是否将“难分解的样本”和“易分解的样本”在特征空间中分开。
            *   **重叠度定义 (Overlap Definition)**：对于任意两个高斯分量 $i, j$，定义其重叠系数为 $O_{ij} = \exp\left(-\frac{(\mu_i - \mu_j)^2}{2(\sigma_i^2 + \sigma_j^2)}\right)$。该值越接近 1 表示重叠越严重。整条光谱的 Overlap Ratio 取所有分量对中的最大值 $\max(O_{ij})$。此指标直接反映了光谱分解的难度。
        *   **层级特征演变 (Completed)**：
            *   **实验设计**：对比 Backbone 输出（CNN 特征）与 Transformer Encoder 最终输出的分布差异。
            *   **可视化结果**：
                ![Feature Evolution](visualization_results/feature_evolution/cnn_vs_transformer_evolution_clean.png)
            *   **发现**：
                *   **CNN Backbone (左图)**：特征分布呈现高度的连续性，没有明显的聚类结构。这表明 CNN 提取的是底层的**感知特征 (Perceptual Features)**，主要关注局部纹理和形状，尚未形成明确的“对象”概念。
                *   **Transformer Encoder (右图)**：特征分布发生了剧烈的相变，形成了清晰的簇。这些簇与**成份数量 (Component Count, K)** 高度一致（不同颜色的点明显分开）。
            *   **结论**：Transformer Encoder 在模型中扮演了**“计数器”和“组织者”**的角色。它将 CNN 的连续感知特征“离散化”，根据信号的复杂程度（成份数量）将样本分发到不同的语义空间，为后续 Decoder 的 Slot 注意力分配做好了准备。这种从“连续感知”到“离散语义”的跃迁，是 Transformer 处理复杂多峰信号的关键能力。

*   **特征响应图 (Feature Activation Map)**
    *   **方法**：选取 Encoder 输出的 128 个特征通道中方差最大的几个通道，将其在光谱维度上的响应曲线画出来，叠加在原始光谱上。
    *   **假设**：某些通道可能专门响应“尖峰”，某些通道响应“宽峰”，或者某些通道专门用于检测“噪声水平”。

*   **Encoder Self-Attention 边缘分布可视化 (Marginal Attention Analysis)**
    *   **方法**：在 Self-Attention Map (L x L) 的边缘，叠加原始光谱和 **Query-averaged Attention** (红线，均值) 及 **1-Sigma 变异带** (灰带，标准差)。
    *   **分析价值**：
        *   **特征对齐验证**：红线（平均关注度）的峰值是否精确对应光谱的物理特征（发射线/吸收线）？这是验证模型是否“关注正确区域”的最直观证据。
        *   **Attention Sink 识别**：如果某处红线极高且灰带很窄，说明所有 Token 都强烈关注该位置。这通常是全局信息的聚合点（类似 BERT 的 [CLS] 作用）。
        *   **上下文依赖性 (Contextual Dependency)**：**灰带的宽度**极具信息量。
            *   **窄灰带**：全局一致关注（硬特征）。
            *   **宽灰带**：不同 Query 对该位置的关注度差异大，说明该特征的重要性取决于上下文（例如，只有在处理附近波峰时才需要关注该位置）。

## 2. Decoder 注意力机制 (Attention Mechanism)
**目标**：理解 Transformer Decoder 是如何通过 Query（Object Queries）在光谱上定位并提取高斯参数的。

*   **Cross-Attention Map 可视化 (已初步实现)**
    *   **现状**：`visualize_attention.py` 展示了每一层 Decoder 对 Encoder 特征的关注位置。
    *   **深入方向**：
        *   **Slot 特化分析**：统计 12 个 Query Slot 在整个测试集上的激活模式。是否存在某些 Slot 专门负责“左边的峰”，某些 Slot 负责“右边的峰”，或者某些 Slot 专门负责“背景/噪声”（即最终输出 No Object）？
        *   **注意力集中度 (Attention Focus)**：计算 Attention Map 的熵 (Entropy) 或基尼系数。随着层数加深（Layer 0 -> Layer 5），Attention 是否逐渐从“全局关注”收敛到“高斯峰的中心”？
        *   **头部分析 (Head Analysis)**：现在的代码是对多头取平均。可以单独可视化每个 Head 的注意力。也许 Head 1 关注峰顶（定位置 mu），Head 2 关注峰的边缘（定宽度 sigma）。

*   **Self-Attention Map 可视化**
    *   **方法**：可视化 Decoder 内部 Object Query 之间的 Self-Attention。
    *   **意义**：这能解释模型如何处理**去重**（De-duplication）。如果两个 Query 都关注了同一个峰，Self-Attention 应该让它们产生强烈的抑制关系，从而使其中一个 Query 退出竞争（输出 No Object）。

*   **Attention Head 冗余性与分化分析 (Head Redundancy & Specialization)**
    *   **问题背景**：深层网络中，不同层的 Head 接收的输入特征（Residual Stream）不同，直接比较数值可能有偏差。
    *   **量化指标**：
        *   **相似性 (Similarity)**：使用 **Jensen-Shannon 散度 (JSD)** 衡量不同 Head 之间的注意力分布差异。如果两个 Head 的 JSD 很小，说明它们执行了相同的“搜索策略”（Functional Similarity），即便输入不同，这也意味着结构冗余。
        *   **专注度 (Entropy)**：计算注意力分布的熵。**低熵** Head 通常是功能性的（如关注特定谱线），**高熵** Head 可能是全局池化或无效 Head。
        *   **注意力距离 (Attention Distance)**：计算注意力权重的物理重心距离 Query 的远近。
            *   **短距离 (Local)**：类似 CNN，关注局部细节（线宽、形状）。
            *   **长距离 (Global)**：关注长程依赖（背景趋势）。
        *   **消融实验 (Ablation)**：验证冗余性的金标准。Mask 掉某个 Head，观察 Loss 变化（Impact Score）。如果 Mask 掉 Head A 和 Head B 的联合 Loss 远小于各自 Loss 之和，说明它们高度冗余。

## 3. 归因分析 (Attribution & Saliency)
**目标**：确定输入光谱的哪些部分直接决定了某个高斯组件的参数预测。

*   **基于梯度的归因 (Integrated Gradients / Saliency Maps)**
    *   **方法**：对于一个预测出的高斯成份（例如第 k 个 Query 输出的 A, mu, sigma），计算其输出值相对于输入光谱 $X$ 的梯度 $\nabla_X \text{Output}$。
    *   **预期结果**：
        *   对于 **$A$ (幅度)** 的预测，梯度热力图应该高亮整个波峰区域。
        *   对于 **$\mu$ (位置)** 的预测，梯度可能在波峰的左右两侧呈现正负交替（类似于导数），表明模型通过边缘来微调中心位置。
        *   对于 **$\sigma$ (宽度)** 的预测，梯度应该重点关注波峰的“腰部”或“底座”。
    *   **工具推荐**：使用 `Captum` 库（PyTorch 官方解释性库）可以轻松实现。

## 4. 扰动分析与物理一致性 (Perturbation & Physical Consistency)
**目标**：通过主动干扰输入，测试模型的鲁棒性和推理逻辑。

*   **光谱遮挡 (Spectrum Occlusion)**
    *   **方法**：滑动一个“遮挡窗口”（将值置零），观察预测参数的变化。
    *   **问题**：如果遮挡了波峰的右半部分，模型预测的 $\mu$ 会发生偏移吗？还是说模型能根据左半部分“脑补”出完整的形状？（这体现了模型是死记硬背还是学到了高斯函数的对称性）。

*   **信号注入 (Signal Injection)**
    *   **方法**：在原本平坦的噪声区域人为添加一个微弱的高斯信号，观察模型在多大的强度（A）下能检测出该信号（即探测极限）。这既是性能指标，也是可解释性分析。

## 5. Slot Manifold & Contextual Analysis (Latest Findings)
**目标**：深入理解 Decoder Slot 的内部表示及其与上下文的关系。

*   **多流形表示 (Multi-Manifold Representation)**
    *   **现象**：在全局 t-SNE 图中，某些 Slot（如 Slot 4）分裂成两个看似不连通的流形。
    *   **深入分析**：通过 `analyze_slot_manifolds.py` 的局部聚类分析发现，这种“分裂”实际上是**连续流形**在不同上下文引力下的表现。
    *   **证据**：
        *   **连续性**：Slot 4 的特征随着物理位置（$\mu$）的变化呈现平滑过渡，没有硬边界。
        *   **上下文依赖 (Context Awareness)**：
            *   **Cluster 0 (左侧流形)**：高度激活时，通常伴随 **Slot 7** 的激活。
            *   **Cluster 1 (右侧流形)**：高度激活时，通常伴随 **Slot 9** 的激活。
    *   **结论**：Slot 4 充当了一个“变色龙”角色（Pivot Slot）。它不仅编码了自身的物理参数（位置/宽度），还编码了它在当前 Slot 组合中的协作角色（是配合 Slot 7 还是 Slot 9）。这种**“自身特征”编码“上下文关系”**的能力，是 Transformer 能够处理复杂重叠信号的关键机制。

## 6. 隐空间算术 (Latent Space Arithmetic) - 进阶
**目标**：探索 Object Query 的潜在语义。

*   **Query 嵌入插值**
    *   **方法**：取两个不同的 Learnable Query Embeddings 进行线性插值，观察对应的预测结果如何变化。
    *   **意义**：虽然 Query 是独立训练的，但它们在高维空间中可能形成某种拓扑结构。

## 总结：推荐的实施路线图

1.  **完善 Attention 分析**：在现有代码基础上，增加**多头分解 (Head-wise)** 分析，看看不同 Head 是否分工不同（位置 vs 宽度）。
2.  **引入梯度归因 (Saliency)**：这是目前缺失的一块。使用 Integrated Gradients 能够最直观地告诉用户：“模型是因为看到了这段光谱的上升沿，才觉得这里有个波峰”。
3.  **物理扰动实验**：设计“遮挡实验”，验证模型是否学到了高斯线型的对称性先验。
4.  **流形分析 (已完成)**：继续深入挖掘 Pivot Slot (如 Slot 4) 的行为模式，探索是否有更多 Slot 表现出这种上下文依赖性。
