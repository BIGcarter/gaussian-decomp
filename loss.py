import torch
from utils import gaussian_profile_torch
from typing import Dict, Optional, Tuple
import torch.nn.functional as F
from scipy.optimize import linear_sum_assignment

def gaussian_mixture_reconstruct(
    A_hat: torch.Tensor,
    mu_hat: torch.Tensor,
    sigma_hat: torch.Tensor,
    v: torch.Tensor,
) -> torch.Tensor:

    if v.dim() == 2: # 1, n_chan -> 1, 1, n_chan
        v = v.unsqueeze(0)
    if v.dim() == 1: # n_chan -> 1, 1, n_chan
        v = v.view(1, 1, -1)

    # B, K -> B, K, 1
    A_hat = A_hat.unsqueeze(-1) 
    mu_hat = mu_hat.unsqueeze(-1)
    sigma_hat = sigma_hat.unsqueeze(-1)
    
    gaussians = gaussian_profile_torch(v, A_hat, mu_hat, sigma_hat)
    y_hat = gaussians.sum(dim = 1)

    return y_hat

def gaussian_reconstruct_batch(
    A: torch.Tensor,
    mu: torch.Tensor,
    sigma: torch.Tensor,
    v: torch.Tensor,
    p: torch.Tensor = None,
    eps: float = 1e-8,
) -> torch.Tensor:
    B, k_max = A.shape
    L = v.shape[0]
    v = v.view(1, 1, L)
    mu = mu.view(B, k_max, 1)
    sigma = sigma.view(B, k_max, 1)
    A = A.view(B, k_max, 1)
    if p is not None:
        p = p.view(B, k_max, 1)
        A_eff = A * p
    else:
        A_eff = A
    
    gauss = A_eff * torch.exp(-(v - mu)**2 / (2 * (sigma**2 + eps)))
    y = gauss.sum(dim = 1)
    return y



# def simple_loss(
#     outputs: Dict[str, torch.Tensor],
#     batchs: Dict[str, torch.Tensor],
#     v: Optional[torch.Tensor] = None,
# ) -> torch.Tensor:
#     A_hat = outputs["A_hat"]
#     mu_hat = outputs["mu_hat"]
#     sigma_hat = outputs["sigma_hat"]

#     spectrum = batchs["spectrum"].to(A_hat.device)
#     noise = batchs["noise"].to(A_hat.device)
#     B, n_chan = spectrum.shape
#     device = spectrum.device

#     if v is None:
#         v = torch.linspace(0.0, 1.0, n_chan, device = device)
#     else:
#         v = v.to(device)
#         if v.dim() == 1:
#             v = v.view(1, 1, -1)
#         elif v.dim() == 2:
#             v = v.unsqueeze(0)

#     eps = 1e-12
#     y_hat = gaussian_mixture_reconstruct(A_hat, mu_hat, sigma_hat, v)
#     noise  = noise.view(B, 1)
#     chi2 = ((spectrum - y_hat)**2 / (noise**2 + eps)).mean()
#     # chi2 = ((spectrum - y_hat)**2).mean() # Try plain MSE

#     return chi2 

# def loss_chi2_paramloss_bce(
#     outputs: Dict[str, torch.Tensor],
#     batchs: Dict[str, torch.Tensor],
#     v: Optional[torch.Tensor] = None,
#     weight_dict: Optional[Dict] = None,
# ) -> torch.Tensor:

#     A_hat = outputs["A_hat"]
#     mu_hat = outputs["mu_hat"]
#     sigma_hat = outputs["sigma_hat"]
#     p_hat = outputs["p_hat"]

#     A_true     = batchs["A"].to(A_hat.device)        # (B,K)
#     mu_true    = batchs["mu"].to(A_hat.device)
#     sigma_true = batchs["sigma"].to(A_hat.device)
#     mask       = batchs["mask"].to(A_hat.device) 

#     spectrum = batchs["spectrum"].to(A_hat.device)
#     noise = batchs["noise"].to(A_hat.device)

#     B, n_chan = spectrum.shape
#     device = spectrum.device
    
#     if v is None:
#         v = torch.linspace(0.0, 1.0, n_chan, device=device)  # (n_chan,)
#     else:
#         v = v.to(device)
#         if v.dim() == 1:
#             v = v.view(1, 1, -1)
#         elif v.dim() == 2:
#             v = v.unsqueeze(0)

#     ## loss weight 
#     if weight_dict is None:
#         weight_dict = {
#             "weight_chi2": 1.0,
#             "weight_paramloss": 0.1,
#             "weight_bce": 0.5,
#             "weight_sparse_penalty": 0.1,
#         }

#     ## chi2 loss
#     eps = 1e-12
#     y_hat = gaussian_mixture_reconstruct(A_hat, mu_hat, sigma_hat, v)
#     noise  = noise.view(B, 1)
#     # chi2 = ((spectrum - y_hat)**2 / (noise**2 + eps)).mean()
#     chi2 = ((spectrum - y_hat)**2).mean() # Try plain MSE

#     ## parameter loss (sorted by mu)
#     mu_true_sorted, idx_true = torch.sort(mu_true, dim=1)          # (B,K)
#     A_true_sorted = A_true.gather(1, idx_true)                     
#     sigma_true_sorted = sigma_true.gather(1, idx_true)              
#     mask_sorted = mask.gather(1, idx_true)                     
#     mask_float = mask_sorted.float()   # (B,K)

#     mu_hat_sorted, idx_hat = torch.sort(mu_hat, dim=1)   
#     A_hat_sorted = A_hat.gather(1, idx_hat)                       
#     sigma_hat_sorted = sigma_hat.gather(1, idx_hat)          
#     p_hat_sorted = p_hat.gather(1, idx_hat)       

#     ### L1 form   (could be better?)   
#     diff_A = torch.abs(A_true_sorted - A_hat_sorted) 
#     diff_mu = torch.abs(mu_true_sorted - mu_hat_sorted) 
#     diff_sigma = torch.abs(sigma_true_sorted - sigma_hat_sorted) 
#     param_diff = diff_A + diff_mu + diff_sigma
#     param_diff = mask_float * param_diff
#     denom = mask_float.sum() + eps
#     param_loss = param_diff.sum() / denom

#     ## binary cross entropy loss
#     p_target = mask_float
#     bce_loss = F.binary_cross_entropy(p_hat_sorted, p_target)

#     ## probability penalty
#     p_penalty = p_hat_sorted.sum(1).mean()

#     loss = weight_dict["weight_chi2"] * chi2 + \
#            weight_dict["weight_paramloss"] * param_loss + \
#            weight_dict["weight_bce"] * bce_loss + \
#            weight_dict["weight_sparse_penalty"] * p_penalty

    

#     return loss, chi2, param_loss, bce_loss, p_penalty


def hungarian_match(    
        A_pred: torch.Tensor,      # (k_max,)
        mu_pred: torch.Tensor,     # (k_max,)
        sigma_pred: torch.Tensor,  # (k_max,)
        A_gt: torch.Tensor,        # (k_max,)
        mu_gt: torch.Tensor,       # (k_max,)
        sigma_gt: torch.Tensor,    # (k_max,)
        p_gt: torch.Tensor,        # (k_max,), 0/1
        hg_A: float = 1.0,
        hg_mu: float = 1.0,
        hg_sigma: float = 1.0,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    device = A_pred.device
    true_mask = p_gt > 0.5
    n_true = true_mask.sum().item()
    A_gt_true = A_gt[true_mask]
    mu_gt_true = mu_gt[true_mask]
    sigma_gt_true = sigma_gt[true_mask]

    k_max = A_pred.shape[0]

    Ap = A_pred.unsqueeze(1)
    At = A_gt_true.unsqueeze(0)
    mu_p = mu_pred.unsqueeze(1)
    mu_t = mu_gt_true.unsqueeze(0)
    sigma_p = sigma_pred.unsqueeze(1)
    sigma_t = sigma_gt_true.unsqueeze(0)

    cost_A = torch.abs(Ap - At) 
    cost_mu = torch.abs(mu_p - mu_t) 
    cost_sigma = torch.abs(sigma_p - sigma_t) 
    cost = cost_A * hg_A + cost_mu * hg_mu + cost_sigma * hg_sigma
    cost_np = cost.detach().cpu().numpy()
    row_id, col_id = linear_sum_assignment(cost_np)

    pred_indices = torch.as_tensor(row_id, device=device, dtype=torch.long)
    gt_indices = torch.as_tensor(col_id, device=device, dtype=torch.long)

    target_p = torch.zeros(k_max, device=device, dtype=torch.float32)
    target_p[pred_indices] = 1.0

    return pred_indices, gt_indices, true_mask, n_true, target_p

def mse_loss(
    pred: Dict[str, torch.Tensor],
    target: Dict[str, torch.Tensor],
    x_grid: torch.Tensor,
    use_p: bool = True,
) -> Tuple[torch.Tensor, torch.Tensor]:

    p_pred = pred["p"]
    A_pred = pred["A"]
    mu_pred = pred["mu"]
    sigma_pred = pred["sigma"]

    y_true = target["y"]
    
    if use_p:
        y_pred = gaussian_reconstruct_batch(A_pred, mu_pred, sigma_pred, x_grid, p=p_pred)
    else:
        y_pred = gaussian_reconstruct_batch(A_pred, mu_pred, sigma_pred, x_grid, p=None)

    mse = F.mse_loss(y_pred, y_true)
    return mse, y_pred


def loss_mse_hungarian_bce(
    preds: Dict[str, torch.Tensor],
    target: Dict[str, torch.Tensor],
    x_grid: torch.Tensor,
    hungarian_dict: Optional[Dict] = None,
    weight_dict: Optional[Dict] = None,
    param_loss_dict: Optional[Dict] = None,
) -> Dict[str, torch.Tensor]:

    if weight_dict is None:
        weight_dict = {
            "weight_chi2": 1.0,
            "weight_paramloss": 0.1,
            "weight_bce": 0.5,
            "weight_sparse_penalty": 0.1,
        }

    if param_loss_dict is None:
        param_loss_dict = {
            "w_A": 1.0,
            "w_mu": 1.0,
            "w_sigma": 1.0,
        }

    if hungarian_dict is None:
        hungarian_dict = {
            "hg_A": 1.0,
            "hg_mu": 1.0,
            "hg_sigma": 1.0,
        }
    
    p_pred = preds["p"]
    A_pred = preds["A"]
    mu_pred = preds["mu"]
    sigma_pred = preds["sigma"]

    p_gt = target["p"]
    A_gt = target["A"]
    mu_gt = target["mu"]
    sigma_gt = target["sigma"]
    y_true    = target["y"]

    B, k_max = p_pred.shape
    device = p_pred.device

    total_loss_p = 0.0
    total_loss_A = 0.0
    total_loss_mu = 0.0
    total_loss_sigma = 0.0
    total_loss_param = 0.0

    for b in range(B):
        p_b = p_pred[b]
        A_b = A_pred[b]
        mu_b = mu_pred[b]
        sigma_b = sigma_pred[b]

        A_gt_b = A_gt[b]
        mu_gt_b = mu_gt[b]
        sigma_gt_b = sigma_gt[b]
        p_gt_b = p_gt[b]

        pred_idx, gt_idx, true_mask, n_true, target_p = hungarian_match(
            A_b, mu_b, sigma_b, A_gt_b, mu_gt_b, sigma_gt_b, p_gt_b, **hungarian_dict
        )

        total_loss_p += F.binary_cross_entropy(p_b, target_p)

        A_gt_true = A_gt_b[true_mask]
        mu_gt_true = mu_gt_b[true_mask]
        sigma_gt_true = sigma_gt_b[true_mask]

        A_pred_m = A_b[pred_idx]
        mu_pred_m= mu_b[pred_idx]
        sigma_pred_m = sigma_b[pred_idx]

        total_loss_A += F.mse_loss(A_pred_m, A_gt_true)
        total_loss_mu += F.mse_loss(mu_pred_m, mu_gt_true)
        total_loss_sigma += F.mse_loss(sigma_pred_m, sigma_gt_true)

    total_loss_A /= B
    total_loss_mu /= B
    total_loss_sigma /= B
    total_loss_param = param_loss_dict["w_A"] * total_loss_A + \
                       param_loss_dict["w_mu"] * total_loss_mu + \
                       param_loss_dict["w_sigma"] * total_loss_sigma

    loss_mse, y_pred = mse_loss(pred=preds, target={"y": y_true}, x_grid=x_grid, use_p=False)

    weight_chi2 = weight_dict["weight_chi2"]
    weight_paramloss = weight_dict["weight_paramloss"]
    weight_bce = weight_dict["weight_bce"]

    dyn_weight = False
    if dyn_weight:
        w_chi2 = 1.0/loss_mse
        w_param = 1.0/total_loss_param
        w_bce = 1.0/total_loss_p

        w = w_chi2 + w_param + w_bce

        weight_chi2 = w_chi2/w
        weight_paramloss = w_param/w
        weight_bce = w_bce/w
    
    loss_total = weight_chi2 * loss_mse + \
                 weight_paramloss * total_loss_param + \
                 weight_bce * total_loss_p

    return {
        "loss_total": loss_total,
        "loss_mse": loss_mse * weight_chi2,
        "total_loss_param": total_loss_param * weight_paramloss,
        "total_loss_p": total_loss_p * weight_bce,
        "total_loss_A": total_loss_A,
        "total_loss_mu": total_loss_mu,
        "total_loss_sigma": total_loss_sigma,
        "y_pred": y_pred,
    }

    

    

