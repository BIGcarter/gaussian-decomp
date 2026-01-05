# GaussianDETR1D Model Description

## Overview
`GaussianDETR1D` is a DETR (Detection Transformer) based architecture designed for 1D Gaussian decomposition tasks. It processes 1D spectral data to detect and parameterize multiple Gaussian components. The model combines a CNN backbone for feature extraction with a Transformer encoder-decoder for component detection.

## Architecture Components

### 1. Backbone (CNN Feature Extractor)
The backbone processes the input 1D signal (B, 1, L) into high-level features (B, 128, L/4).
*   **Stem**:
    *   Conv1d (k=7, s=1, p=3) -> GroupNorm -> ReLU
    *   **CoordConv & SigmaConv**: Concatenates coordinate grid `x` ($[0, 1]$) and squared coordinate grid `x^2`.
    *   Transforms input channels: 3 (1 spectral + 1 coord + 1 sigma_coord) -> 32
    *   Maintains sequence length: L -> L
*   **Stage 1**:
    *   3 x `ResidualBlock1D` (32 -> 64 channels)
    *   No downsampling
*   **Downsample 1**:
    *   Conv1d (k=3, s=2, p=1) -> GroupNorm -> ReLU
    *   Channels: 64 -> 128
    *   Length: L -> L/2
*   **Stage 2**:
    *   3 x `ResidualBlock1D` (128 -> 128 channels)
*   **Downsample 2**:
    *   Conv1d (k=3, s=2, p=1) -> GroupNorm -> ReLU
    *   Channels: 128 -> 128
    *   Length: L/2 -> L/4
*   **Stage 3**:
    *   3 x `ResidualBlock1D` (128 -> 128 channels)

### 2. Positional Embedding
*   **Class**: `PositionEmbedding1D`
*   **Method**: Sinusoidal positional encodings (sine/cosine functions with varying frequencies).
*   **Dimension**: Matches `d_model` (128).
*   Added to features before entering the Transformer.

### 3. Transformer
*   **Class**: `DETRTransformer` (wrapping standard Encoder/Decoder layers)
*   **Configuration**:
    *   `d_model`: 128
    *   `nhead`: 4
    *   `num_encoder_layers`: 4
    *   `num_decoder_layers`: 6 (default in train.py) / 4 (default in model.py)
    *   `dim_feedforward`: 256
    *   `dropout`: 0.1
*   **Encoder**: Processes backbone features to refine context.
*   **Decoder**: Queries the encoder output using learnable `query_embed`.
    *   **Queries**: `K_max` learnable embeddings (representing potential Gaussian components).

### 4. Prediction Heads
Two Multi-Layer Perceptrons (MLPs) project the transformer output (`d_model`) to task-specific outputs:

*   **Classification Head (`class_head`)**:
    *   **Structure**: MLP (128 -> 32 -> 128 -> 1)
    *   **Output**: 1 value per query (Logit for component existence).
    *   **Initialization**: Bias set to `-log((1-0.01)/0.01)` to prioritize low probability (background) initially.

*   **Parameter Head (`param_head`)**:
    *   **Structure**: MLP (128 -> 64 -> 128 -> 3)
    *   **Output**: 3 values per query corresponding to raw Gaussian parameters:
        1.  `a_raw` -> `A` (Amplitude): Activated by `Softplus`.
        2.  `mu_raw` -> `mu` (Position): Activated by `Sigmoid` (range 0-1).
        3.  `sigma_raw` -> `sigma` (Width): Activated by `Softplus` + 1e-4.
    *   **Initialization**: Specific biases set to start optimization near expected ranges (A ~ 0.1, sigma ~ 0.01).

## Inputs and Outputs
*   **Input**: `x` tensor of shape `(Batch_Size, 1, Length)`.
*   **Output Dictionary**:
    *   `"pred_logits"`: `(Batch_Size, K_max, 1)` - Component confidence scores.
    *   `"pred_params"`: `(Batch_Size, K_max, 3)` - Predicted parameters `[A, mu, sigma]`.

## Key Features
*   **End-to-End Detection**: Uses a fixed number of queries (`K_max`) to predict a variable number of components via set-based loss (Hungarian Matching).
*   **Residual Blocks**: Uses ResNet-style 1D blocks with optional GroupNorm.
*   **Custom Initialization**: Head biases are carefully initialized to stabilize early training (preventing divergence due to bad initial parameter guesses).
