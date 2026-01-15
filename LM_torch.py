"""
Gaussian Levenberg-Marquardt Fitter Module using PyTorch.

This module provides a class `GaussianLMFitter` to perform batch fitting of multi-component 
Gaussian models to spectral data. It supports large-scale batch processing and uses 
JIT-compiled functions for performance.

Usage Example:
    from gaussian_decomp.LM_torch import GaussianLMFitter
    
    # Initialize
    fitter = GaussianLMFitter(x_grid=x_tensor, kmax=4, device='cuda')
    
    # Fit
    p_fit, y_fit, metrics = fitter.fit(y_obs, initial_guess, batch_size=1000)
"""

import torch
import torch.nn.functional as F
import numpy as np
from typing import Tuple, Optional, Union

# -------------------------
# JIT-compiled Helper Functions
# -------------------------

@torch.jit.script
def inverse_softplus(y: torch.Tensor) -> torch.Tensor:
    return torch.log(torch.expm1(y))

@torch.jit.script
def inv_sigmoid(y: torch.Tensor) -> torch.Tensor:
    y = y.clamp(1e-6, 1 - 1e-6)
    return torch.log(y) - torch.log1p(-y)

@torch.jit.script
def pack_params_and_ders(raw: torch.Tensor, KMAX: int, XMIN: float, XMAX: float, SIG_MIN: float, SIG_MAX: float, USE_POSITIVE_AMPLITUDE: bool):
    """
    Transform raw parameters to physical parameters and calculate derivatives for chain rule.
    raw: (N, 3K)
    returns:
      p:  (N, 3K) physical parameters
      dp: (N, 3K) elementwise dp/draw (for chain rule)
    """
    span_x = (XMAX - XMIN)
    span_s = (SIG_MAX - SIG_MIN)

    p = torch.empty_like(raw)
    dp = torch.empty_like(raw)

    # view as (N,K,3)
    r = raw.view(raw.shape[0], KMAX, 3)
    p3 = p.view(raw.shape[0], KMAX, 3)
    dp3 = dp.view(raw.shape[0], KMAX, 3)

    # A
    if USE_POSITIVE_AMPLITUDE:
        p3[:, :, 0] = F.softplus(r[:, :, 0])
        dp3[:, :, 0] = torch.sigmoid(r[:, :, 0])  # d softplus / dr
    else:
        p3[:, :, 0] = r[:, :, 0]
        dp3[:, :, 0] = 1.0

    # mu in [XMIN, XMAX]
    sm = torch.sigmoid(r[:, :, 1])
    p3[:, :, 1] = XMIN + span_x * sm
    dp3[:, :, 1] = span_x * sm * (1 - sm)

    # sigma in [SIG_MIN, SIG_MAX]
    ss = torch.sigmoid(r[:, :, 2])
    p3[:, :, 2] = SIG_MIN + span_s * ss
    dp3[:, :, 2] = span_s * ss * (1 - ss)

    return p, dp

@torch.jit.script
def model_and_jacobian_p(x: torch.Tensor, p: torch.Tensor, KMAX: int, grad_scale: Optional[torch.Tensor] = None):
    """
    Compute model output and Jacobian with respect to physical parameters.
    Optimized memory layout: (N, M, K) instead of (N, K, M) to avoid permutation.
    
    x: (M,)
    p: (N, 3K) physical
    grad_scale: (N, 3K) optional, if provided, J will be scaled by this (chain rule)
    returns:
      y:  (N, M)
      J: (N, M, 3K) dy/dp (or dy/draw if grad_scale provided)
    """
    N = p.shape[0]
    M = x.shape[0]

    # Reshape p to (N, 1, K, 3) to broadcast over M
    # p is (N, 3K) -> (N, K, 3) -> (N, 1, K, 3)
    p3 = p.view(N, 1, KMAX, 3)
    
    A = p3[..., 0:1]                 # (N,1,K,1)
    mu = p3[..., 1:2]                # (N,1,K,1)
    sig = p3[..., 2:3]               # (N,1,K,1)

    # Reshape x to (1, M, 1, 1)
    x4 = x.view(1, M, 1, 1)

    dx = x4 - mu                     # (N,M,K,1)
    z = dx / sig                     # (N,M,K,1)
    e = torch.exp(-0.5 * z * z)      # (N,M,K,1)
    g = A * e                        # (N,M,K,1)

    # Sum over K (dim 2) for model output
    y = g.sum(dim=2).squeeze(-1)     # (N,M,1) -> (N,M)

    # Derivatives (N,M,K,1)
    dA = e
    dmu = g * (dx / (sig * sig))
    dsig = g * ((dx * dx) / (sig * sig * sig))

    # Apply chain rule scaling if provided
    if grad_scale is not None:
        # grad_scale: (N, 3K) -> (N, 1, K, 3)
        gs = grad_scale.view(N, 1, KMAX, 3)
        dA = dA * gs[..., 0:1]
        dmu = dmu * gs[..., 1:2]
        dsig = dsig * gs[..., 2:3]

    # Concatenate along the last dimension (parameter type A, mu, sig)
    # to get (N, M, K, 3)
    # Then flatten last two dimensions to get (N, M, 3K)
    # This avoids the expensive permute() and contiguous() calls
    Jp = torch.cat([dA, dmu, dsig], dim=-1).view(N, M, 3 * KMAX)

    return y, Jp

@torch.jit.script
def lm_step(raw: torch.Tensor, y_obs: torch.Tensor, x: torch.Tensor, lamb: torch.Tensor, 
            KMAX: int, XMIN: float, XMAX: float, SIG_MIN: float, SIG_MAX: float, 
            USE_POSITIVE_AMPLITUDE: bool, MIN_LAMBDA: float, MAX_LAMBDA: float, 
            LAMBDA_UP: float, LAMBDA_DOWN: float):
    """
    One batched LM step.
    raw: (N,3K)
    lamb: (N,)
    """
    p, dp_draw = pack_params_and_ders(raw, KMAX, XMIN, XMAX, SIG_MIN, SIG_MAX, USE_POSITIVE_AMPLITUDE)
    # Pass dp_draw as grad_scale to fuse chain rule application
    y_pred, J = model_and_jacobian_p(x, p, KMAX, grad_scale=dp_draw)
    r = y_pred - y_obs                      # (N,M)
    loss_old = torch.mean(r * r, dim=1)     # (N,)

    # J is already d(model)/d(raw) because we passed grad_scale


    # J^T @ J -> (N, 3K, 3K)
    J_T = J.permute(0, 2, 1)
    A = torch.bmm(J_T, J)
    
    # J^T @ r -> (N, 3K)
    b = torch.bmm(J_T, r.unsqueeze(-1)).squeeze(-1)

    I = torch.eye(3 * KMAX, device=raw.device, dtype=raw.dtype).unsqueeze(0)
    A_damped = A + lamb.view(-1, 1, 1) * I

    # Use generic solve (LU) for robustness, as Cholesky can fail if not strictly PD
    # despite A = J^T J + lamb*I. 
    # delta = solve(A_damped, -b)
    delta = torch.linalg.solve(A_damped, -b.unsqueeze(-1)).squeeze(-1)
    
    raw_candidate = raw + delta
    
    # Clamp to prevent explosion
    raw_candidate = torch.clamp(raw_candidate, min=-100.0, max=100.0)

    # eval candidate
    p2, _ = pack_params_and_ders(raw_candidate, KMAX, XMIN, XMAX, SIG_MIN, SIG_MAX, USE_POSITIVE_AMPLITUDE)
    y2, _ = model_and_jacobian_p(x, p2, KMAX)
    r2 = y2 - y_obs
    loss_new = torch.mean(r2 * r2, dim=1)

    accepted = loss_new < loss_old

    raw_out = raw.clone()
    raw_out[accepted] = raw_candidate[accepted]

    lamb_out = lamb.clone()
    lamb_out[accepted] = torch.clamp(lamb_out[accepted] * LAMBDA_DOWN, MIN_LAMBDA, MAX_LAMBDA)
    lamb_out[~accepted] = torch.clamp(lamb_out[~accepted] * LAMBDA_UP,  MIN_LAMBDA, MAX_LAMBDA)

    return raw_out, lamb_out, loss_old, loss_new, accepted


# -------------------------
# Main Fitter Class
# -------------------------

class GaussianLMFitter:
    def __init__(self, 
                 x_grid: Union[np.ndarray, torch.Tensor],
                 kmax: int = 4,
                 xmin: float = 0.0,
                 xmax: float = 100.0,
                 sig_min: float = 0.5,
                 sig_max: float = 20.0,
                 use_positive_amplitude: bool = True,
                 device: str = "cuda" if torch.cuda.is_available() else "cpu",
                 dtype: torch.dtype = torch.float32):
        """
        Initialize the Gaussian LM Fitter.

        Args:
            x_grid: The x coordinates (spectral channels/velocity axis).
            kmax: Maximum number of Gaussian components (default 4).
            xmin: Minimum physical value for mean (mu).
            xmax: Maximum physical value for mean (mu).
            sig_min: Minimum physical value for sigma.
            sig_max: Maximum physical value for sigma.
            use_positive_amplitude: Enforce positive amplitudes via softplus.
            device: 'cuda' or 'cpu'.
            dtype: torch.float32 or torch.float64.
        """
        self.device = device
        self.dtype = dtype
        
        if isinstance(x_grid, np.ndarray):
            self.x_grid = torch.tensor(x_grid, device=device, dtype=dtype)
        else:
            self.x_grid = x_grid.to(device=device, dtype=dtype)
            
        self.kmax = kmax
        self.xmin = xmin
        self.xmax = xmax
        self.sig_min = sig_min
        self.sig_max = sig_max
        self.use_positive_amplitude = use_positive_amplitude
        
        # Hyperparameters for LM
        self.lambda_init = 1e-2
        self.lambda_up = 10.0
        self.lambda_down = 0.3
        self.max_lambda = 1e7
        self.min_lambda = 1e-3

    def params_to_physical(self, raw_params: torch.Tensor) -> torch.Tensor:
        """Helper to convert raw parameters to physical space."""
        p, _ = pack_params_and_ders(raw_params, self.kmax, self.xmin, self.xmax, 
                                    self.sig_min, self.sig_max, self.use_positive_amplitude)
        return p

    def fit(self, 
            y_obs: Union[np.ndarray, torch.Tensor], 
            initial_guess: Union[np.ndarray, torch.Tensor],
            noise_std: float = 0.1,
            max_iters: int = 15,
            batch_size: Optional[int] = None,
            refine_bad_samples: bool = True,
            refine_threshold_chi2: float = 1.5,
            refine_iters: int = 50,
            verbose: bool = True) -> Tuple[torch.Tensor, torch.Tensor, dict]:
        """
        Fit Gaussian models to the observed data.

        Args:
            y_obs: Observed data, shape (N, M) or (N, N_points).
            initial_guess: Initial raw parameters, shape (N, 3*KMAX).
            noise_std: Standard deviation of noise (for Chi2 calculation).
            max_iters: Number of LM iterations.
            batch_size: If provided, split data into batches of this size.
            refine_bad_samples: If True, re-run bad fits with more iterations.
            refine_threshold_chi2: Threshold for Reduced Chi2 to trigger refinement.
            refine_iters: Number of extra iterations for refinement.
            verbose: Print progress.

        Returns:
            physical_params: Fitted parameters in physical space (N, 3*KMAX).
            fitted_model: Fitted model values (N, M).
            metrics: Dictionary containing 'rmse', 'chi2', 'success_rate', etc.
        """
        
        # 1. Prepare Data
        if isinstance(y_obs, np.ndarray):
            y_obs_t = torch.tensor(y_obs, device=self.device, dtype=self.dtype)
        else:
            y_obs_t = y_obs.to(device=self.device, dtype=self.dtype)
            
        if isinstance(initial_guess, np.ndarray):
            raw_t = torch.tensor(initial_guess, device=self.device, dtype=self.dtype)
        else:
            raw_t = initial_guess.to(device=self.device, dtype=self.dtype)
            
        N = y_obs_t.shape[0]
        
        # Output containers
        final_raw = torch.zeros_like(raw_t)
        
        # Batching logic
        if batch_size is None or batch_size <= 0:
            batch_size = N
            
        if verbose:
            print(f"Starting LM Fit: N={N}, Batch Size={batch_size}, Device={self.device}")
            
        num_batches = (N + batch_size - 1) // batch_size
        
        for b in range(num_batches):
            start_idx = b * batch_size
            end_idx = min(start_idx + batch_size, N)
            
            if verbose and num_batches > 1:
                print(f"  Processing batch {b+1}/{num_batches} ({start_idx}-{end_idx})...")
                
            # Slice batch
            y_batch = y_obs_t[start_idx:end_idx]
            raw_batch = raw_t[start_idx:end_idx]
            lamb_batch = torch.full((end_idx - start_idx,), self.lambda_init, 
                                    device=self.device, dtype=self.dtype)
            
            # LM Loop
            for i in range(max_iters):
                raw_batch, lamb_batch, _, _, _ = lm_step(
                    raw_batch, y_batch, self.x_grid, lamb_batch,
                    self.kmax, self.xmin, self.xmax, self.sig_min, self.sig_max,
                    self.use_positive_amplitude, self.min_lambda, self.max_lambda,
                    self.lambda_up, self.lambda_down
                )
                
            # Refinement Logic (Batched)
            if refine_bad_samples:
                with torch.no_grad():
                    p_fit_b, _ = pack_params_and_ders(raw_batch, self.kmax, self.xmin, self.xmax, 
                                                      self.sig_min, self.sig_max, self.use_positive_amplitude)
                    y_fit_b, _ = model_and_jacobian_p(self.x_grid, p_fit_b, self.kmax)
                    
                    chi2_b = torch.sum((y_fit_b - y_batch) ** 2 / (noise_std ** 2), dim=1)
                    dof = self.x_grid.shape[0] - 3 * self.kmax
                    red_chi2_b = chi2_b / dof
                    
                    bad_mask = red_chi2_b > refine_threshold_chi2
                    n_bad = bad_mask.sum().item()
                    
                if n_bad > 0:
                    # if verbose:
                    #     print(f"    Refining {n_bad} samples in batch {b+1}...")
                    raw_bad = raw_batch[bad_mask]
                    y_bad = y_batch[bad_mask]
                    lamb_bad = lamb_batch[bad_mask]
                    
                    for _ in range(refine_iters):
                        raw_bad, lamb_bad, _, _, _ = lm_step(
                            raw_bad, y_bad, self.x_grid, lamb_bad,
                            self.kmax, self.xmin, self.xmax, self.sig_min, self.sig_max,
                            self.use_positive_amplitude, self.min_lambda, self.max_lambda,
                            self.lambda_up, self.lambda_down
                        )
                    
                    raw_batch[bad_mask] = raw_bad
            
            # Store result
            final_raw[start_idx:end_idx] = raw_batch
            
        # Final Evaluation (Global)
        p_final = self.params_to_physical(final_raw)
        y_final, _ = model_and_jacobian_p(self.x_grid, p_final, self.kmax)
        
        # Calculate Metrics
        with torch.no_grad():
            mse = torch.mean((y_final - y_obs_t) ** 2, dim=1)
            rmse = torch.sqrt(mse)
            global_rmse = torch.sqrt(torch.mean(mse)).item()
            
            chi2 = torch.sum((y_final - y_obs_t) ** 2 / (noise_std ** 2), dim=1)
            dof = self.x_grid.shape[0] - 3 * self.kmax
            red_chi2 = chi2 / dof
            
            success_threshold = 3.0 * noise_std
            success_rate = (rmse < success_threshold).float().mean().item() * 100
            
        metrics = {
            'global_rmse': global_rmse,
            'mean_red_chi2': red_chi2.mean().item(),
            'success_rate': success_rate,
            'rmse_per_sample': rmse,
            'red_chi2_per_sample': red_chi2
        }
        
        return p_final, y_final, metrics

