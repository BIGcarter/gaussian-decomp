import torch
from utils import gaussian_profile_torch
from typing import Dict, Optional, Tuple
import torch.nn.functional as F
from scipy.optimize import linear_sum_assignment
from torch import nn

class HungarianMatchOptimized(nn.Module):
    """
    Optimized Hungarian Matcher that batches cost matrix computation.
    """
    def __init__(
        self,
        cost_class: float = 1.0,
        cost_mu: float = 1.0, cost_A: float = 0.2, cost_sigma: float = 0.2,
        ):
        super().__init__()
        self.cost_class = cost_class
        self.cost_mu = cost_mu
        self.cost_A = cost_A
        self.cost_sigma = cost_sigma
    
    @torch.no_grad()
    def forward(self, pred_logits, pred_params, targets):
        B, K, _ = pred_logits.shape
        
        # Pre-compute probabilities
        # pred_logits: (B, K, 1) -> prob: (B, K)
        prob = pred_logits.sigmoid().squeeze(-1) 
        
        # Unbind parameters: (B, K)
        A_pred = pred_params[..., 0]
        mu_pred = pred_params[..., 1]
        sigma_pred = pred_params[..., 2]
        
        # Targets: (B, M) where M is max number of ground truth components
        tgt_A = targets["A"]
        tgt_mu = targets["mu"]
        tgt_sigma = targets["sigma"]
        tgt_mask = targets["mask"] # (B, M)
        
        # --- Batch Cost Computation ---
        # We want Cost Matrix C of shape (B, K, M)
        
        # 1. Class Cost: -prob. 
        # Shape (B, K, 1) broadcasted to (B, K, M)
        # We don't need to actually repeat it if we use broadcasting correctly later, 
        # but for combining, we might need to.
        
        # normal cls cost
        # C_cls = -prob.unsqueeze(-1) # (B, K, 1)
        # log cls cost
        C_cls = - (prob.unsqueeze(-1)).log()   # 1.7: Classification Cost was updated to use log probability
        
        # 2. Regression Costs: L1 distance
        # pred: (B, K, 1)
        # tgt: (B, 1, M)
        # result: (B, K, M)
        
        C_mu = (mu_pred.unsqueeze(-1) - tgt_mu.unsqueeze(1)).abs()
        C_A = (A_pred.unsqueeze(-1) - tgt_A.unsqueeze(1)).abs()
        C_sigma = (sigma_pred.unsqueeze(-1) - tgt_sigma.unsqueeze(1)).abs()
        
        # Combine costs
        # C: (B, K, M)
        C_batch = (
            self.cost_class * C_cls 
            + self.cost_mu * C_mu 
            + self.cost_A * C_A 
            + self.cost_sigma * C_sigma
        )
        
        # --- Loop only for CPU assignment ---
        indices = []
        
        lengths = tgt_mask.sum(dim=1).long().cpu()
        
        C_batch_cpu = C_batch.cpu()
        
        for b in range(B):
            N_i = lengths[b].item()
            
            if N_i == 0:
                indices.append(
                    (
                        torch.as_tensor([], dtype=torch.int32),
                        torch.as_tensor([], dtype=torch.int32),
                    )
                )
                continue
            
            # Slice the relevant part of the cost matrix
            # C_b: (K, N_i)
            C_b = C_batch_cpu[b, :, :N_i]
            
            # Hungarian algorithm
            row_ind, col_ind = linear_sum_assignment(C_b.numpy())
            
            # Store results
            indices.append((
                torch.as_tensor(row_ind, dtype=torch.int32),
                torch.as_tensor(col_ind, dtype=torch.int64) 
            ))

        return self._forward_safe(pred_logits, pred_params, targets, C_batch, lengths, tgt_mask)

    def _forward_safe(self, pred_logits, pred_params, targets, C_batch, lengths, tgt_mask):
        indices = []
        B = pred_logits.shape[0]
        
        # We need the mapping from 0..Ni-1 to original target indices for each batch
        # This is essentially valid_idx from original code.
        
        C_batch_cpu = C_batch.cpu()
        tgt_mask_cpu = tgt_mask.cpu()
        
        for b in range(B):
            # Get valid indices for this sample
            # This is fast on CPU for small arrays
            mask_b = tgt_mask_cpu[b]
            valid_idx = mask_b.nonzero().view(-1) # indices of 1s
            N_i = valid_idx.shape[0]
            
            if N_i == 0:
                indices.append((
                    torch.as_tensor([], dtype=torch.int32),
                    torch.as_tensor([], dtype=torch.int32)
                ))
                continue
                
            # Select columns corresponding to valid targets
            # C_b: (K, N_i)
            # We use the valid_idx to select columns from the cost matrix
            C_b = C_batch_cpu[b][:, valid_idx]
            
            row_ind, col_ind = linear_sum_assignment(C_b.numpy())
            
            # Map col_ind (0..N_i-1) back to original indices (valid_idx)
            idx_gt_full = valid_idx[col_ind]
            
            indices.append((
                torch.as_tensor(row_ind, dtype=torch.int32),
                idx_gt_full.to(dtype=torch.int64) # Keep on CPU? Original returns tensor.
            ))
            
        return indices


class GaussianDecompLossOptimized(nn.Module):
    def __init__(
        self,
        matcher: HungarianMatchOptimized,
        no_peak_weight: float = 0.05,
        lambda_cls: float = 1.0,
        lambda_A: float = 1.0,
        lambda_mu: float = 5.0,
        lambda_sigma: float = 1.0,
        lambda_reg: float = 1.0,
        lambda_recons: float = 1.0,
        lambda_sparsity: float = 0.001,
        lambda_entropy: float = 0.01,
    ):
        super().__init__()
        self.matcher = matcher
        self.lambda_cls = lambda_cls
        self.lambda_A = lambda_A
        self.lambda_mu = lambda_mu
        self.lambda_sigma = lambda_sigma
        self.lambda_reg = lambda_reg
        self.lambda_recons = lambda_recons
        self.lambda_sparsity = lambda_sparsity
        self.lambda_entropy = lambda_entropy
        self.no_peak_weight = no_peak_weight
        self.pos_weight = torch.tensor(1.0 / no_peak_weight)
        self.register_buffer("pos_weight_buffer", self.pos_weight)

    def _get_target_classes(self, indices, B, K, device):
        # Optimize: Scatter is faster than loop
        target_classes = torch.zeros((B, K), dtype=torch.float32, device=device)
        
        # We can construct indices for scatter
        # batch_idx, pred_idx
        batch_indices = []
        pred_indices = []
        
        for b, (idx_pred, _) in enumerate(indices):
            if idx_pred.numel() > 0:
                batch_indices.append(torch.full_like(idx_pred, b, dtype=torch.long))
                pred_indices.append(idx_pred.to(device).long())
        
        if batch_indices:
            all_b = torch.cat(batch_indices)
            all_p = torch.cat(pred_indices)
            target_classes[all_b, all_p] = 1.0
            
        return target_classes.unsqueeze(-1)
    
    def forward(self, outputs, targets):
        pred_logits = outputs["pred_logits"]  # B, K, 1
        pred_params = outputs["pred_params"]  # B, K, 3
        B, K, _ = pred_logits.shape
        device = pred_logits.device
        
        # 1. Matching (Optimized)
        indices = self.matcher(pred_logits, pred_params, targets)
        
        # 2. Classification Loss
        target_classes = self._get_target_classes(indices, B, K, device)
        
        # Use functional with weight broadcasting
        # Combine view and loss calculation
        loss_cls = F.binary_cross_entropy_with_logits(    # 
            pred_logits.view(-1), 
            target_classes.view(-1), 
            pos_weight=self.pos_weight_buffer
        ) * self.no_peak_weight
        
        # 3. Parameter Loss (Vectorized gather)
        # Prepare for gathering
        A_pred = pred_params[..., 0]
        mu_pred = pred_params[..., 1]
        sigma_pred = pred_params[..., 2]
        
        # Collect matched indices
        # We want to grab specific (b, k) from pred and (b, m) from tgt
        
        pred_batch_idx = []
        pred_k_idx = []
        tgt_batch_idx = []
        tgt_m_idx = []
        
        for b, (idx_pred, idx_gt_full) in enumerate(indices):
            if idx_pred.numel() > 0:
                # idx_pred is int32, convert to long for indexing
                idx_pred = idx_pred.long()
                idx_gt_full = idx_gt_full.long()
                
                count = idx_pred.numel()
                # Create batch index tensor for this sample
                b_tensor = torch.full((count,), b, dtype=torch.long, device=device)
                
                pred_batch_idx.append(b_tensor)
                pred_k_idx.append(idx_pred.to(device))
                tgt_batch_idx.append(b_tensor)
                tgt_m_idx.append(idx_gt_full.to(device))

        if pred_batch_idx:
            # Concatenate all indices
            p_b = torch.cat(pred_batch_idx)
            p_k = torch.cat(pred_k_idx)
            t_b = torch.cat(tgt_batch_idx)
            t_m = torch.cat(tgt_m_idx)
            
            # Gather values
            # pred: (B, K) -> index with (P_B, P_K)
            A_p = A_pred[p_b, p_k]
            mu_p = mu_pred[p_b, p_k]
            sigma_p = sigma_pred[p_b, p_k]
            
            # tgt: (B, M) -> index with (T_B, T_M)
            A_t = targets["A"][t_b, t_m]
            mu_t = targets["mu"][t_b, t_m]
            sigma_t = targets["sigma"][t_b, t_m]
            
            loss_A = F.l1_loss(A_p, A_t)
            loss_mu = F.l1_loss(mu_p, mu_t)
            loss_sigma = F.l1_loss(sigma_p, sigma_t)
            
            loss_reg = (
                self.lambda_A * loss_A
                + self.lambda_mu * loss_mu
                + self.lambda_sigma * loss_sigma
            )
        else:
            loss_A = loss_mu = loss_sigma = loss_reg = torch.tensor(0.0, device=device)

        # 4. Reconstruction Loss
        loss_recons = torch.tensor(0.0, device=device)
        if "spectrum" in targets and self.lambda_recons > 0:
            target_spectrum = targets["spectrum"] # B, L
            L = target_spectrum.shape[1]
        
            x_grid = torch.linspace(0, 1, L, device=device).view(1, 1, L)
            
            prob = pred_logits.sigmoid() # B, K, 1
            
            # Use view instead of unsqueeze where possible (minor)
            # gaussian_profile_torch supports broadcasting
            
            # (B, K, 1) parameters
            # x_grid (1, 1, L)
            # result (B, K, L)
            
            comps = gaussian_profile_torch(
                x_grid, 
                pred_params[..., 0:1], 
                pred_params[..., 1:2], 
                pred_params[..., 2:3]
            )
            
            recon_spectrum = (comps * prob.detach()).sum(dim=1)
            loss_recons = F.mse_loss(recon_spectrum, target_spectrum)

        # 5. Sparsity & Entropy
        prob = pred_logits.sigmoid()
        loss_sparsity = prob.mean()
        
        # Entropy
        # use binary_cross_entropy with itself as target? No, that's 0.
        # x log x + (1-x) log (1-x)
        # We can use a numerically stable version if needed, but manual is fine.
        eps = 1e-6
        p_safe = prob.clamp(eps, 1 - eps)
        entropy = -p_safe * torch.log(p_safe) - (1 - p_safe) * torch.log(1 - p_safe)
        loss_entropy = entropy.mean()

        loss = (
            loss_cls * self.lambda_cls 
            + loss_reg * self.lambda_reg
            + loss_recons * self.lambda_recons
            + loss_sparsity * self.lambda_sparsity
            + loss_entropy * self.lambda_entropy
        )
        
        loss_dict = {
            "loss_cls": loss_cls * self.lambda_cls,
            "loss_reg": loss_reg * self.lambda_reg,
            "loss_A": loss_A * self.lambda_A,
            "loss_mu": loss_mu * self.lambda_mu,
            "loss_sigma": loss_sigma * self.lambda_sigma,
            "loss_recons": loss_recons * self.lambda_recons,
            "loss_sparsity": loss_sparsity * self.lambda_sparsity,
            "loss_entropy": loss_entropy * self.lambda_entropy,
        }

        return loss, loss_dict
