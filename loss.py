import torch
from utils import gaussian_profile_torch
from typing import Dict, Optional, Tuple
import torch.nn.functional as F
from scipy.optimize import linear_sum_assignment
from torch import nn

class HungarianMatch(nn.Module):
    # Hungarain Match
    # input :
    # logits: B, K, 2
    # parameter: B, K, 3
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
        indices = []

        prob = pred_logits.sigmoid()
        p_peak = prob.squeeze(-1) # B, K

        A_pred, mu_pred, sigma_pred = pred_params.unbind(dim=-1) # B, K, 3 -> 3 * [B, K, 1]

        C_cls = -p_peak.unsqueeze(2)  # B, K, 1

        for b in range(B):
            tgt_A_all = targets["A"][b]  # K, 
            tgt_mu_all = targets["mu"][b]  
            tgt_sigma_all = targets["sigma"][b]  
            mask_all = targets["mask"][b]

            valid_idx = mask_all.nonzero(as_tuple=False).view(-1) # N_gt
            N_i = valid_idx.numel()   # Note: .numel() returns the number of elements (thats why it's 'num el')

            if N_i == 0:
                indices.append(
                    (
                        torch.as_tensor([], dtype=torch.int32),
                        torch.as_tensor([], dtype=torch.int32),
                    )
                )
                continue

            tgt_A = tgt_A_all[valid_idx]
            tgt_mu = tgt_mu_all[valid_idx]
            tgt_sigma = tgt_sigma_all[valid_idx]

            p_peak_b = p_peak[b]  # K, 
            A_pred_b = A_pred[b]  
            mu_pred_b = mu_pred[b]  
            sigma_pred_b = sigma_pred[b]  

            C_cls = -p_peak_b[:, None]  # K,
            # L1 loss
            C_mu = (mu_pred_b[:, None] - tgt_mu[None, :]).abs()  # K, Ni
            C_a = (A_pred_b[:, None] - tgt_A[None, :]).abs()  # K, Ni
            C_sigma = (sigma_pred_b[:, None] - tgt_sigma[None, :]).abs()  # K, Ni

            # total cost matrix
            C = (self.cost_class * C_cls
               + self.cost_mu * C_mu 
               + self.cost_A * C_a
               + self.cost_sigma * C_sigma).cpu() # K, Ni

            # Hungarian algorithm implemented by scipy (would be performance bottleneck? test required.)
            row_ind, col_ind = linear_sum_assignment(C)
            idx_pred = torch.as_tensor(row_ind, dtype=torch.int32)
            idx_gt_full = valid_idx[torch.as_tensor(col_ind, dtype=torch.int64)]

            indices.append((idx_pred, idx_gt_full))

        return indices

class GaussianDecompLoss(nn.Module):
    def __init__(
        self,
        matcher: HungarianMatch,
        no_peak_weight: float = 0.05,
        lambda_cls: float = 1.0,
        lambda_A: float = 1.0,
        lambda_mu: float = 5.0,
        lambda_sigma: float = 1.0,
        lambda_recons: float = 1.0, # reconstruction loss weight (TBD. whether to use it.)
        lambda_sparsity: float = 0.001,
        lambda_entropy: float = 0.01,
    ):
        super().__init__()
        self.matcher = matcher
        self.lambda_cls = lambda_cls
        self.lambda_A = lambda_A
        self.lambda_mu = lambda_mu
        self.lambda_sigma = lambda_sigma
        self.lambda_recons = lambda_recons
        self.lambda_sparsity = lambda_sparsity
        self.lambda_entropy = lambda_entropy

        # weight = torch.as_tensor([no_peak_weight, 1.0], dtype=torch.float32)
        # self.register_buffer("cls_weight", weight)
        self.no_peak_weight = no_peak_weight
        # Pos_weight for BCE: to balance, if neg_weight is 0.05, we want pos_weight * loss_pos ~= loss_neg * (1/0.05)
        # Actually we will scale the total loss by no_peak_weight, and set pos_weight = 1/no_peak_weight
        self.pos_weight = torch.tensor(1.0 / no_peak_weight)
        self.register_buffer("pos_weight_buffer", self.pos_weight)

    def _get_target_classes(self, indices, B, K, device):
        target_classes = torch.zeros((B, K), dtype=torch.float32, device=device)
        for b, (idx_pred, _) in enumerate(indices):
            target_classes[b, idx_pred] = 1.0
        return target_classes.unsqueeze(-1) # B, K, 1
    
    def forward(self, outputs, targets):
        B, K, _ = outputs["pred_logits"].shape
        pred_logits = outputs["pred_logits"]  # B, K, 1
        pred_params = outputs["pred_params"]  # B, K, 3
        device = pred_logits.device
        
        indices = self.matcher(pred_logits, pred_params, targets)
        target_classes = self._get_target_classes(indices, B, K, device)

        pred_logits_flat = pred_logits.contiguous().view(-1)    # B*K
        target_classes_flat = target_classes.contiguous().view(-1)  # B*K

        # loss_cls = F.cross_entropy(pred_logits_flat, target_classes_flat, weight=self.cls_weight.to(device))
        loss_cls = F.binary_cross_entropy_with_logits(
            pred_logits_flat, 
            target_classes_flat, 
            pos_weight=self.pos_weight_buffer.to(device)
        )
        loss_cls = loss_cls * self.no_peak_weight
        
        A_pred, mu_pred, sigma_pred = pred_params.unbind(dim=-1) # B, K, 3 -> 3 * [B, K, 1]

        matched_A_pred = []
        matched_mu_pred = []
        matched_sigma_pred = []

        matched_A_tgt = []
        matched_mu_tgt = []
        matched_sigma_tgt = []

        for b, (idx_pred, idx_gt_full) in enumerate(indices):
            if idx_pred.numel() == 0:
                continue
            # tgt = targets[b] # This was wrong
            matched_A_pred.append(A_pred[b, idx_pred])
            matched_mu_pred.append(mu_pred[b, idx_pred])
            matched_sigma_pred.append(sigma_pred[b, idx_pred])
            matched_A_tgt.append(targets["A"][b][idx_gt_full].to(device))
            matched_mu_tgt.append(targets["mu"][b][idx_gt_full].to(device))
            matched_sigma_tgt.append(targets["sigma"][b][idx_gt_full].to(device))

        if len(matched_A_pred) > 0:
            A_p = torch.cat(matched_A_pred, dim=0)
            mu_p = torch.cat(matched_mu_pred, dim=0)
            sigma_p = torch.cat(matched_sigma_pred, dim=0)
            A_t = torch.cat(matched_A_tgt, dim=0)
            mu_t = torch.cat(matched_mu_tgt, dim=0)
            sigma_t = torch.cat(matched_sigma_tgt, dim=0)

            loss_A = F.l1_loss(A_p, A_t)
            loss_mu = F.l1_loss(mu_p, mu_t)
            loss_sigma = F.l1_loss(sigma_p, sigma_t)

            loss_reg = (
                self.lambda_A * loss_A
                + self.lambda_mu * loss_mu
                + self.lambda_sigma * loss_sigma
            )
        else:
            loss_A = torch.tensor(0.0, device=device)
            loss_mu = torch.tensor(0.0, device=device)
            loss_sigma = torch.tensor(0.0, device=device)
            loss_reg = torch.tensor(0.0, device=device)
        
        # --- Reconstruction Loss ---
        if "spectrum" in targets:
            target_spectrum = targets["spectrum"] # B, L
            L = target_spectrum.shape[1]
            x_grid = torch.linspace(0, 1, L, device=device).view(1, 1, L)
            
            # importance score
            prob = pred_logits.sigmoid() # B, K, 1

            A_p_all = A_pred.unsqueeze(-1)
            mu_p_all = mu_pred.unsqueeze(-1)
            sigma_p_all = sigma_pred.unsqueeze(-1)
            
            # compute all components
            comps = gaussian_profile_torch(x_grid, A_p_all, mu_p_all, sigma_p_all)
            recon_spectrum = (comps * prob).sum(dim=1)            
            loss_recons = F.mse_loss(recon_spectrum, target_spectrum)
        else:
            loss_recons = torch.tensor(0.0, device=device)

        # --- Sparsity and Entropy Regularization ---
        prob = pred_logits.sigmoid() # B, K, 1
        
        # L1 Sparsity: encourage sparsity
        loss_sparsity = prob.mean()

        # Entropy Regularization: encourage certainty (0 or 1)
        eps = 1e-6
        p_safe = prob.clamp(eps, 1 - eps)
        entropy = -p_safe * torch.log(p_safe) - (1 - p_safe) * torch.log(1 - p_safe)
        loss_entropy = entropy.mean()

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

        loss = (
            loss_cls * self.lambda_cls 
            + loss_reg * self.lambda_reg
            + loss_recons * self.lambda_recons
            + loss_sparsity * self.lambda_sparsity
            + loss_entropy * self.lambda_entropy
        )
        return loss, loss_dict







    

    

