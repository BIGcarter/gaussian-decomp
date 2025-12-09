# Debugging Checklist for Gaussian Decomposition Model

This checklist provides a structured approach to debugging the non-converging loss in your Gaussian decomposition model.

## 1. Data & Input Verification
- [ ] **Input Normalization**: Ensure input spectra are normalized (e.g., 0-1 range or unit variance). Large inputs can cause instability.
- [ ] **Target Validity**: Check if target values (A, mu, sigma) are within reasonable ranges.
    - `mu` should be in [0, 1] (relative to spectrum length).
    - `sigma` should be positive and not too small (prevent division by zero).
- [ ] **Dataset Splitting**: Ensure training and validation sets are disjoint but from the same distribution.

## 2. Model Architecture & Initialization
- [ ] **Output Activations**: Verify output activation functions match the target range.
    - `p`: Sigmoid (0, 1) - Correct.
    - `A`: Softplus (positive) - Correct.
    - `mu`: Sigmoid (0, 1) - Correct.
    - `sigma`: Softplus (positive) - Correct.
- [ ] **Initialization**: Check if model weights are initialized reasonably. Xavier/Kaiming init is standard.
- [ ] **Gradient Flow**: Use `model.named_parameters()` to check if gradients are flowing to all layers (non-zero grads).

## 3. Loss Function Analysis (Critical)
- [ ] **Loss Component Balancing**: The total loss is a sum of multiple components (`chi2`, `param_loss`, `bce`, `sparse`).
    - **Action**: Log each component separately to see which one dominates or oscillates.
    - **Action**: Temporarily set weights of less important losses to 0 (e.g., start with only `chi2` or `param_loss`) to see if the model can learn a simple task.
- [ ] **Hungarian Matching Gradients**:
    - **Issue**: The Hungarian matching indices (`pred_idx`, `gt_idx`) are discrete and **non-differentiable**.
    - **Check**: Ensure that the loss is calculated using the *reordered* predictions/targets in a way that preserves the computation graph. The current implementation indexes tensors using these indices, which is fine *if* the indices are just used to permute the differentiable tensors.
    - **Potential Pitfall**: If the matching itself (the cost matrix calculation) is intended to drive gradients, it won't work through the `linear_sum_assignment` step. *However*, usually, we just want to match best pairs and then minimize the distance between them. The current implementation seems to follow this pattern (DETR style).
- [ ] **Numerical Stability**:
    - `sigma` in Gaussian formula: Ensure `sigma` + epsilon is used to avoid division by zero. (Checked: `1e-4` added in model, `1e-8` in loss).
    - `log` or `exp` operations: Check for potential NaNs.

## 4. Training Dynamics
- [ ] **Learning Rate**: Try reducing the learning rate (e.g., from 1e-3 to 1e-4).
- [ ] **Batch Size**: Try increasing/decreasing batch size.
- [ ] **Optimizer**: Adam is usually good, but ensure `weight_decay` is appropriate (default is 0).

## 5. Specific Code Checks (Current Implementation)
- [ ] **`gaussian_reconstruct_batch`**:
    - Verify the broadcasting logic: `v - mu`. `v` is (1, 1, L), `mu` is (B, K, 1). Result should be (B, K, L).
    - **Action**: Write a small unit test for this function to visually verify a reconstructed Gaussian.
- [ ] **Loss Calculation Order**:
    - `total_loss_A`, `mu`, `sigma` are calculated *after* matching. This is correct.
    - `mse_loss` (reconstruction) uses `p_pred` as weights. If `p_pred` is all zeros initially, reconstruction loss might be zero or stuck.
- [ ] **Variable Detachment**:
    - Ensure `outputs` from the model are not detached before entering the loss function. (They are not in the current code).

## 6. Debugging Steps (Recommended Order)
1.  **Visualize Reconstructions**: In `evaluate`, plot the input spectrum vs. the reconstructed spectrum (`y_pred`). If they are wildly different, reconstruction loss is the issue.
2.  **Single Batch Overfit**: Try to overfit a single batch of data. If the model can't even memorize one batch, there's a bug in the model or loss logic.
3.  **Simplify Loss**: Set `weight_bce = 0`, `weight_sparse_penalty = 0`, `weight_paramloss = 0`. Train only on `weight_chi2` (reconstruction). If this works, add other losses back one by one.
4.  **Check Gradients**: Print `max(p.grad)` for key parameters to ensure they aren't vanishing or exploding.
