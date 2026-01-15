import torch
import numpy as np
import matplotlib.pyplot as plt
import argparse
import os
import time
import sys

# Ensure we can import modules from the current directory
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from model import GaussianDETR1D
from LM_torch import GaussianLMFitter, inverse_softplus, inv_sigmoid, model_and_jacobian_p
from utils import GaussianDataset, gaussian_profile_torch, gaussian_profile
from scipy.optimize import linear_sum_assignment, curve_fit
import matplotlib.gridspec as gridspec
from pathlib import Path
from sklearn.metrics import confusion_matrix
import seaborn as sns

def multi_gaussian_func(x, *params):
    """
    Sum of Gaussians function for scipy.optimize.curve_fit
    params: [A1, mu1, sigma1, A2, mu2, sigma2, ...]
    """
    y = np.zeros_like(x)
    for i in range(0, len(params), 3):
        A = params[i]
        mu = params[i+1]
        sigma = params[i+2]
        y += gaussian_profile(x, A, mu, sigma)
    return y

def plot_kde_comparison(
    matched_preds: dict,
    matched_gts: dict,
    save_dir: str = "inference_results",
    hist_x_limits: dict = None
):
    """Plot KDE comparison for A, mu, sigma (Adapted for Physical Units)"""
    Path(save_dir).mkdir(exist_ok=True)
    
    params = ['A', 'mu', 'sigma']
    
    # Increased height for the new row, use GridSpec for layout
    fig = plt.figure(figsize=(18, 16))
    gs = gridspec.GridSpec(3, 3, height_ratios=[3, 1, 3], figure=fig)
    
    for i, param in enumerate(params):
        preds = np.array(matched_preds[param])
        gts = np.array(matched_gts[param])
        
        if len(preds) == 0:
            print(f"Warning: No points for {param}")
            continue

        # Calculate metrics
        mae = np.mean(np.abs(preds - gts))
        
        # MAPE (Mean Absolute Percentage Error)
        safe_gts_for_mape = gts.copy()
        # Avoid division by zero, use a small epsilon relative to scale
        epsilon = 1e-6 if np.max(gts) < 10 else 1e-2 
        safe_gts_for_mape[np.abs(safe_gts_for_mape) < epsilon] = epsilon
        mape = np.mean(np.abs((preds - gts) / safe_gts_for_mape)) * 100

        bias = np.mean(preds - gts)
        scatter = np.std(preds - gts)
        
        # NMAD
        residuals = preds - gts
        median_res = np.median(residuals)
        nmad = 1.4826 * np.median(np.abs(residuals - median_res))
        
        # --- Top Row: Scatter Plot ---
        ax1 = plt.subplot(gs[0, i])
        # Use auto-scaling for hexbin or defaults
        ax1.hexbin(gts, preds, gridsize=50, cmap='Blues', mincnt=1)
        
        # Plot 1:1 line
        min_val = min(gts.min(), preds.min())
        max_val = max(gts.max(), preds.max())
        ax1.plot([min_val, max_val], [min_val, max_val], 'r--', alpha=0.8, linewidth=1.5)
        
        ax1.set_ylabel(f'Predicted {param}')
        ax1.set_title(f'{param}\nMAE: {mae:.2e}, MAPE: {mape:.2f}%\nBias: {bias:.2e}, Scatter: {scatter:.2e}')
        ax1.grid(True, alpha=0.3)
        # ax1.set_xticklabels([]) # Keep labels for physical units
        
        # --- Middle Row: Residual Plot ---
        ax2 = plt.subplot(gs[1, i], sharex=ax1)
        ax2.hexbin(gts, residuals, gridsize=50, cmap='Blues', mincnt=1, vmax=100)
        ax2.axhline(0, color='r', linestyle='--', linewidth=1.0)
        
        # Make y-axis symmetric around 0 (heuristic)
        max_res = np.percentile(np.abs(residuals), 99.5) 
        if max_res == 0: max_res = 0.1
        ax2.set_ylim([-max_res, max_res])
        
        ax2.set_ylabel('Pred - GT')
        ax2.set_xlabel(f'Ground Truth {param}')
        ax2.grid(True, alpha=0.3)
            
        # --- Bottom Row: Error Histogram ---
        ax3 = plt.subplot(gs[2, i])
    
        # Calculate diff based on parameter type
        if param == 'A':
            # Relative to GT (percentage)
            safe_gts = gts.copy()
            safe_gts[safe_gts == 0] = 1e-6
            diff = np.abs((preds - gts) / safe_gts) * 100
            xlabel_text = f'{param} Relative Error |(P-G)/G| [%]'
        elif param == 'mu':
             # Relative to GT (percentage)
            safe_gts = gts.copy()
            safe_gts[safe_gts == 0] = 1e-6
            diff = np.abs((preds - gts) / safe_gts) * 100
            xlabel_text = f'{param} Relative Error |(P-G)/G| [%]'
        elif param == 'sigma':
            # Relative to GT (percentage)
            safe_gts = gts.copy()
            safe_gts[safe_gts == 0] = 1e-6
            diff = np.abs((preds - gts) / safe_gts) * 100
            xlabel_text = f'{param} Relative Error |(P-G)/G| [%]'
        else:
            diff = np.abs(preds - gts)
            xlabel_text = f'{param} Absolute Error'
        
        # Calculate stats for histogram
        mean_diff = np.mean(diff)
        median_diff = np.median(diff)
        p68 = np.percentile(diff, 68)
        p95 = np.percentile(diff, 95)
        p99 = np.percentile(diff, 99)
        # Determine range 
        # Clip huge outliers for visualization if needed, but let's try p99
        max_val = np.percentile(diff, 99)
        if max_val == 0: max_val = np.max(diff)
        if max_val == 0: max_val = 0.1
        
        hist_range = (0, p99)
        
        bins = 20
        ax3.hist(diff, bins=bins, range=hist_range, color='skyblue', edgecolor='black', alpha=0.7, log=True, density=True)
        
        ax3.axvline(mean_diff, color='orange', linestyle='-', linewidth=1.5, label=f'Mean: {mean_diff:.2f}')
        ax3.axvline(median_diff, color='green', linestyle='-', linewidth=1.5, label=f'Median: {median_diff:.2f}')
        ax3.axvline(p68, color='purple', linestyle='--', linewidth=1.5, label=f'68%: {p68:.2f}')
        ax3.axvline(p95, color='red', linestyle='--', linewidth=1.5, label=f'95%: {p95:.2f}')
        
        ax3.set_xlabel(xlabel_text)
        ax3.set_ylabel('Density')
        ax3.set_title(f'{param} Error Dist')
        ax3.legend(fontsize='small')
        ax3.grid(True, alpha=0.3)
        
    plt.tight_layout()
    save_path = f"{save_dir}/parameter_comparison_kde.png"
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved parameter comparison plot to {save_path}")

def plot_confusion_matrix(
    pred_counts: list,
    gt_counts: list,
    save_dir: str = "inference_results"
):
    """Plot confusion matrix for component count estimation"""
    Path(save_dir).mkdir(exist_ok=True)
    
    if not pred_counts or not gt_counts:
        print("No data for confusion matrix.")
        return
    
    # Determine labels dynamically
    max_count = max(max(pred_counts), max(gt_counts))
    min_count = min(min(pred_counts), min(gt_counts))
    valid_labels = list(range(min_count, max_count + 1))
    
    cm = confusion_matrix(gt_counts, pred_counts, labels=valid_labels)
    
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=valid_labels, yticklabels=valid_labels, cbar=False)
    
    plt.xlabel('Predicted Component Count')
    plt.ylabel('GT Component Count')
    plt.title('Component Count Confusion Matrix')
    
    save_path = f"{save_dir}/component_count_confusion_matrix.png"
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved confusion matrix to {save_path}")

def physical_to_raw(p, xmin, xmax, sig_min, sig_max, use_positive_amplitude):
    """
    Convert physical parameters to raw parameters for LM fitter.
    p: (N, K, 3) -> (A, mu, sigma)
    """
    r = torch.zeros_like(p)
    
    # A
    if use_positive_amplitude:
        # inverse softplus: log(exp(y) - 1)
        # Avoid numerical issues for very small A
        p_A = torch.clamp(p[..., 0], min=1e-6)
        r[..., 0] = inverse_softplus(p_A)
    else:
        r[..., 0] = p[..., 0]
        
    # mu
    span_x = xmax - xmin
    val_mu = (p[..., 1] - xmin) / span_x
    # Clamp to avoid nan in logit (sigmoid inverse)
    val_mu = torch.clamp(val_mu, 1e-6, 1-1e-6)
    r[..., 1] = inv_sigmoid(val_mu)
    
    # sigma
    span_s = sig_max - sig_min
    val_sig = (p[..., 2] - sig_min) / span_s
    val_sig = torch.clamp(val_sig, 1e-6, 1-1e-6)
    r[..., 2] = inv_sigmoid(val_sig)
    
    return r

def main():
    parser = argparse.ArgumentParser(description="Inference and LM Refinement")
    parser.add_argument("--checkpoint", type=str, default="checkpoints/best_model.pth", help="Path to model checkpoint")
    parser.add_argument("--data_path", type=str, default="sim_data/stage1_test_5k_noblending.npz", help="Path to data npz")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--num_samples", type=int, default=5, help="Number of samples to plot")
    parser.add_argument("--batch_size", type=int, default=128, help="Batch size for model inference")
    parser.add_argument("--lm_batch_size", type=int, default=8196, help="Batch size for LM refinement")
    parser.add_argument("--k_max", type=int, default=12, help="Max number of components")
    parser.add_argument("--test_scipy", action="store_true", help="Run Scipy curve_fit benchmark")

    args = parser.parse_args()
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # 1. Load Model
    print(f"Loading model from {args.checkpoint}...")
    model = GaussianDETR1D(K_max=args.k_max, num_decoder_layers=6).to(device)
    
    if os.path.exists(args.checkpoint):
        checkpoint = torch.load(args.checkpoint, map_location=device)
        if "model_state_dict" in checkpoint:
            model.load_state_dict(checkpoint["model_state_dict"])
        else:
            model.load_state_dict(checkpoint)
        print("Model loaded successfully.")
    else:
        print(f"Error: Checkpoint {args.checkpoint} not found.")
        return

    model.eval()
    
    # 2. Load Data
    print(f"Loading data from {args.data_path}...")
    if not os.path.exists(args.data_path):
        print(f"Error: Data file {args.data_path} not found.")
        return
        
    dataset = GaussianDataset(args.data_path)
    from torch.utils.data import DataLoader
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False)
    
    from tqdm import tqdm
    
    all_spectra = []
    all_pred_params = []
    
    print("Running Model Inference on full dataset...")
    t_start_inference = time.time()
    with torch.no_grad():
        for batch in tqdm(loader, desc="Model Inference"):
            spectrum = batch["spectrum"].to(device)
            if spectrum.dim() == 1: 
                spectrum = spectrum.unsqueeze(0)
            if spectrum.dim() == 2:
                 # (B, L) -> (B, 1, L) for model
                 input_tensor = spectrum.unsqueeze(1)
            else:
                 input_tensor = spectrum
                 spectrum = spectrum.squeeze(1)

            outputs = model(input_tensor)
            pred_params = outputs["pred_params"] # (B, K, 3)
            pred_logits = outputs["pred_logits"] # (B, K, 1) or (B, K, C)

            # Apply probability filter (p < 0.8)
            # Logits are raw scores. We need to check how they are trained.
            # Usually DETR uses a linear layer for class_head.
            # In model.py: self.class_head = MLP(d_model, output_dim=1, d_ratio=4)
            # It outputs (B, K, 1).
            # The activation is usually Sigmoid for binary classification (Peak vs No Peak).
            
            prob = torch.sigmoid(pred_logits) # (B, K, 1)
            
            # Create a mask for valid components
            valid_mask = (prob > 0.8).squeeze(-1) # (B, K)
            
            # Zero out parameters for invalid components
            # This is a soft removal. LM might still try to fit if A is small but not zero.
            # But here we hard zero them.
            pred_params_filtered = pred_params.clone()
            
            # Set A to 0 for invalid components. 
            # Note: The model output A is softplus(raw), so it's always positive.
            # If we set it to 0, physical_to_raw needs to handle 0 (log(exp(0)-1) -> log(0) -> -inf).
            # physical_to_raw uses clamp(min=1e-6). So setting to 0 becomes 1e-6.
            # That effectively disables the component for LM start.
            
            # We modify A (index 0)
            pred_params_filtered[..., 0] = pred_params_filtered[..., 0] * valid_mask.float()
            
            all_spectra.append(spectrum)
            all_pred_params.append(pred_params_filtered)
    t_end_inference = time.time()
    inference_duration = t_end_inference - t_start_inference
    
    # Concatenate all batches
    spectrum = torch.cat(all_spectra, dim=0) # (N_total, L)
    pred_params = torch.cat(all_pred_params, dim=0) # (N_total, K, 3)
    
    B, L = spectrum.shape
    print(f"Total samples processed: {B}, Spectrum length: {L}")
        
    # 4. Prepare for LM
    # Convert model params (normalized) to physical (channel units)
    # Model: mu in [0, 1], sigma in [0, ~] (normalized)
    # We assume x_grid is 0..L-1
    
    pred_params_phys = pred_params.clone()
    pred_params_phys[..., 1] = pred_params[..., 1] * L # mu
    pred_params_phys[..., 2] = pred_params[..., 2] * L # sigma
    
    # LM Fitter Setup
    x_grid = torch.arange(L, device=device, dtype=torch.float32)
    
    # LM constraints
    # We need to make sure these cover the range of predictions
    xmin = 0.0
    xmax = float(L)
    sig_min = 0.5
    sig_max = 50.0 # Increased from 20 to be safe
    
    fitter = GaussianLMFitter(
        x_grid=x_grid, 
        kmax=args.k_max,
        xmin=xmin, 
        xmax=xmax, 
        sig_min=sig_min, 
        sig_max=sig_max,
        device=args.device
    )
    
    # Convert to raw params for initial guess
    print("Preparing Initial Guess for LM...")
    initial_guess_raw = physical_to_raw(
        pred_params_phys, 
        xmin, xmax, sig_min, sig_max, 
        use_positive_amplitude=True
    )
    
    # Reshape to (N, 3*K)
    initial_guess_raw = initial_guess_raw.view(B, -1)
    
    # Create output directory
    output_dir = "inference_and_refine"
    os.makedirs(output_dir, exist_ok=True)
    
    # Get noise for Chi2 calculation and Filtering
    if hasattr(dataset, "noise") and dataset.noise is not None:
        noise_all = dataset.noise.to(device)
        if noise_all.dim() == 1: noise_all = noise_all.unsqueeze(1) # (N, 1)
        # Handle size mismatch if any (shouldn't happen with full batch)
        if noise_all.shape[0] != B:
             print(f"Warning: Noise shape {noise_all.shape} mismatch with B={B}. Using zeros.")
             noise_all = torch.zeros(B, 1, device=device)
    else:
        noise_all = torch.zeros(B, 1, device=device) # Should probably be 1.0 or estimate?
        # If noise is 0, Chi2 will be inf. Set to 1.0 if missing for stability.
        if torch.all(noise_all == 0):
            noise_all = torch.ones(B, 1, device=device)

    # 5. Run LM Refinement
    print(f"Running LM Refinement on {B} samples...")
    t_start_lm = time.time()
    # First pass
    p_fit_phys_flat, y_fit, metrics = fitter.fit(
        spectrum, 
        initial_guess_raw, 
        batch_size=args.lm_batch_size,
        max_iters=20,
        verbose=True,
        refine_bad_samples=False # We handle refinement manually
    )
    
    # --- Manual Refinement for High Chi2 Samples ---
    # Calculate Reduced Chi2
    # Ensure noise is not zero
    noise_safe = noise_all.clamp(min=1e-9)
    chi2 = torch.sum(((y_fit - spectrum) / noise_safe) ** 2, dim=1)
    dof = L - 3 * args.k_max
    red_chi2 = chi2 / dof
    
    bad_mask = red_chi2 > 1.5
    num_bad = bad_mask.sum().item()
    
    # Track indices for later comparison plotting
    bad_sample_indices = None
    chi2_before = None
    y_fit_before = None
    p_fit_before = None

    if num_bad > 0:
        print(f"\nFound {num_bad} samples with Reduced Chi2 > 1.5. Running extra LM rounds...")
        
        # Capture bad sample indices relative to the whole batch
        bad_sample_indices = torch.nonzero(bad_mask).squeeze()
        if bad_sample_indices.dim() == 0: bad_sample_indices = bad_sample_indices.unsqueeze(0)
        
        # Capture Before State
        chi2_before = red_chi2[bad_mask].clone()
        y_fit_before = y_fit[bad_mask].clone()
        
        # Prepare data for refinement
        spectrum_bad = spectrum[bad_mask]
        
        # Use current best fit as initial guess
        # Reshape to (N_bad, K, 3) for physical_to_raw
        p_prev_phys = p_fit_phys_flat[bad_mask].view(-1, args.k_max, 3)
        
        # Save unmodified parameters for "Before" plot
        p_fit_before = p_prev_phys.clone()
        
        # --- NEW LOGIC: Try to add a component from residual peak ---
        print(f"Attempting to add missing component from residual for {num_bad} samples...")
        
        # Calculate residuals for bad samples
        y_fit_bad = y_fit[bad_mask]
        residuals = spectrum_bad - y_fit_bad # (N_bad, L)
        
        # Find peak in residuals
        res_max_val, res_max_idx = torch.max(residuals, dim=1) # (N_bad,)
        
        # Only consider adding if residual peak is positive
        # Identify an unused component slot (A ~ 0)
        # We consider A < 1e-3 as unused/available
        unused_mask = p_prev_phys[..., 0] < 1e-3 # (N_bad, K)
        
        # We want to pick the FIRST unused slot for each sample
        # cumsum trick or just argmax on bool
        # argmax on boolean returns first True index, or 0 if none.
        # Check if there is at least one unused
        has_unused = unused_mask.any(dim=1) # (N_bad,)
        first_unused_idx = unused_mask.int().argmax(dim=1) # (N_bad,)
        
        # Update parameters for samples that have unused slots AND positive residual
        update_mask = has_unused & (res_max_val > 0)
        
        n_updated = update_mask.sum().item()
        if n_updated > 0:
            print(f"  Adding component to {n_updated} samples based on residual peak.")
            
            # Indices to update
            indices_to_update = torch.nonzero(update_mask).squeeze()
            if indices_to_update.dim() == 0: indices_to_update = indices_to_update.unsqueeze(0)
            
            target_slots = first_unused_idx[indices_to_update]
            
            # New parameters
            new_A = res_max_val[indices_to_update]
            new_mu = res_max_idx[indices_to_update].float() # Index is position
            new_sigma = torch.full_like(new_A, 3.0) # Default sigma = 3.0
            
            # Update p_prev_phys
            # We need to do this carefully with indexing
            # p_prev_phys[indices_to_update, target_slots, :] = ...
            # PyTorch advanced indexing:
            p_prev_phys[indices_to_update, target_slots, 0] = new_A
            p_prev_phys[indices_to_update, target_slots, 1] = new_mu
            p_prev_phys[indices_to_update, target_slots, 2] = new_sigma
            
        else:
            print("  No suitable unused slots or positive residuals found.")

        p_prev_raw = physical_to_raw(
            p_prev_phys,
            xmin, xmax, sig_min, sig_max,
            use_positive_amplitude=True
        ).view(-1, 3 * args.k_max)
        
        # Run Refinement with more iterations
        p_refine_flat, y_refine, _ = fitter.fit(
            spectrum_bad,
            p_prev_raw,
            batch_size=args.lm_batch_size,
            max_iters=200, # Increased rounds
            verbose=True,
            refine_bad_samples=False
        )
        
        # Update results
        p_fit_phys_flat[bad_mask] = p_refine_flat
        y_fit[bad_mask] = y_refine
        
        print(f"Refinement complete. Updating results.\n")

    t_end_lm = time.time()
    lm_duration = t_end_lm - t_start_lm
    
    # --- FILTER COMPONENTS (A < 1.5 * Noise) ---
    print("Filtering weak components (A < 1.5 * Noise)...")

    # Reshape params to (B, K, 3)
    p_fit_phys = p_fit_phys_flat.view(B, args.k_max, 3)
    
    # Identify valid components
    # A is index 0
    A_val = p_fit_phys[..., 0] # (B, K)
    # Threshold
    mask_keep = A_val >= (1.5 * noise_all) # (B, K)
    
    # Create filtered parameters (zero out A for discarded)
    p_fit_filtered = p_fit_phys.clone()
    p_fit_filtered[..., 0] = p_fit_filtered[..., 0] * mask_keep.float()
    
    # Recompute total model output using filtered parameters
    # Helper to generate model output from params
    def generate_model_output(params, x_grid):
        # params: (B, K, 3)
        # return: (B, L)
        N = params.shape[0]
        K = params.shape[1]
        p_flat = params.view(N, -1)
        y, _ = model_and_jacobian_p(x_grid, p_flat, K)
        return y

    y_fit_filtered = generate_model_output(p_fit_filtered, x_grid)

    # --- METRIC CALCULATION (MAE & RELATIVE ERROR) ---
    print("Calculating metrics against Ground Truth...")
    
    matched_results = {'A': {'pred': [], 'gt': []}, 
                       'mu': {'pred': [], 'gt': []}, 
                       'sigma': {'pred': [], 'gt': []}}
    
    # We need to load GT from dataset if available
    # The dataloader batch contains "A", "mu", "sigma", "mask"
    # But we loaded the full dataset into loader. 
    # Let's iterate over the dataset to get GT. 
    # Note: This might be slow for very large datasets, but for evaluation it's necessary.
    
    # Re-create a loader to get GTs in order (since we processed in order)
    # Be careful: DataLoader with shuffle=False should match.
    # Our original loader was: loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False)
    
    # Collect all GTs
    all_gt_A = []
    all_gt_mu = []
    all_gt_sigma = []
    all_gt_mask = []

    print("Gathering Ground Truth...")
    # Using a simple loop over dataset indices for safety, or just re-iterate loader
    # Re-iterating loader is memory efficient
    loader_gt = DataLoader(dataset, batch_size=args.batch_size, shuffle=False)
    
    for batch in loader_gt:
        all_gt_A.append(batch["A"])
        all_gt_mu.append(batch["mu"])
        all_gt_sigma.append(batch["sigma"])
        all_gt_mask.append(batch["mask"])
        
    gt_A_cat = torch.cat(all_gt_A, dim=0).to(device)
    gt_mu_cat = torch.cat(all_gt_mu, dim=0).to(device)
    gt_sigma_cat = torch.cat(all_gt_sigma, dim=0).to(device)
    gt_mask_cat = torch.cat(all_gt_mask, dim=0).to(device)

    # Matching Logic (Hungarian Algorithm)
    # We match filtered LM params (p_fit_filtered) with GT params
    
    # Prepare weights for matching cost
    w_A = 1.0
    w_mu = 5.0
    w_sigma = 1.0
    
    pred_counts = []
    gt_counts = []

    for i in range(B):
        # 1. Get GT components for sample i
        mask_gt_i = gt_mask_cat[i].bool()
        gt_A_i = gt_A_cat[i][mask_gt_i]
        # GT is normalized [0, 1], Pred is in pixels [0, L]
        # Convert GT to pixels for fair comparison
        gt_mu_i = gt_mu_cat[i][mask_gt_i] * L
        gt_sigma_i = gt_sigma_cat[i][mask_gt_i] * L
        
        # 2. Get Predicted (Refined & Filtered) components
        # Filtered means A > 0 (since we zeroed out weak ones)
        # Also our initial filter p < 0.8 zeroed out some.
        # So check A > 1e-5 (some small epsilon)
        mask_pred_i = p_fit_filtered[i, :, 0] > 1e-5
        pred_A_i = p_fit_filtered[i, :, 0][mask_pred_i]
        pred_mu_i = p_fit_filtered[i, :, 1][mask_pred_i]
        pred_sigma_i = p_fit_filtered[i, :, 2][mask_pred_i]

        N_gt = len(gt_A_i)
        N_pred = len(pred_A_i)
        
        gt_counts.append(N_gt)
        pred_counts.append(N_pred)

        if N_gt > 0 and N_pred > 0:
            # Expand for broadcasting
            # pred: (N_pred, 1), gt: (1, N_gt)
            diff_A = torch.abs(pred_A_i.unsqueeze(1) - gt_A_i.unsqueeze(0))
            diff_mu = torch.abs(pred_mu_i.unsqueeze(1) - gt_mu_i.unsqueeze(0))
            diff_sigma = torch.abs(pred_sigma_i.unsqueeze(1) - gt_sigma_i.unsqueeze(0))
            
            cost_matrix = (w_A * diff_A + w_mu * diff_mu + w_sigma * diff_sigma).cpu().numpy()
            
            row_ind, col_ind = linear_sum_assignment(cost_matrix)
            
            for r, c in zip(row_ind, col_ind):
                matched_results['A']['pred'].append(pred_A_i[r].item())
                matched_results['A']['gt'].append(gt_A_i[c].item())
                
                matched_results['mu']['pred'].append(pred_mu_i[r].item())
                matched_results['mu']['gt'].append(gt_mu_i[c].item())
                
                matched_results['sigma']['pred'].append(pred_sigma_i[r].item())
                matched_results['sigma']['gt'].append(gt_sigma_i[c].item())

    # Compute Metrics
    print("\n" + "="*40)
    print("Metric Evaluation (MAE & Relative Error)")
    print("="*40)
    
    metrics_summary = {}

    for param in ['A', 'mu', 'sigma']:
        preds = np.array(matched_results[param]['pred'])
        gts = np.array(matched_results[param]['gt'])
        
        if len(preds) == 0:
            print(f"{param}: No matched components.")
            continue
            
        mae = np.mean(np.abs(preds - gts))
        
        # Relative Error: |pred - gt| / gt
        # Avoid division by zero
        safe_gts = gts.copy()
        safe_gts[safe_gts == 0] = 1e-8
        rel_error = np.mean(np.abs((preds - gts) / safe_gts)) * 100 # Percentage
        
        print(f"{param:>5} | MAE: {mae:.4f} | Mean Rel Err: {rel_error:.2f}% | Count: {len(preds)}")
        metrics_summary[param] = {'mae': mae, 'rel_err': rel_error}
    
    print("="*40 + "\n")
    
    # Plot Statistical Analysis
    print("Generating statistical plots...")
    
    # Prepare data for KDE plot
    matched_preds_flat = {k: matched_results[k]['pred'] for k in matched_results}
    matched_gts_flat = {k: matched_results[k]['gt'] for k in matched_results}
    
    if len(matched_preds_flat['A']) > 0:
        plot_kde_comparison(matched_preds_flat, matched_gts_flat, save_dir=output_dir)
    
    # Plot Confusion Matrix
    plot_confusion_matrix(pred_counts, gt_counts, save_dir=output_dir)
    
    # Save results (saving both original and filtered)
    output_npz = f"{output_dir}/inference_lm_results.npz"
    print(f"Saving results to {output_npz}...")
    np.savez(
        output_npz,
        p_fit=p_fit_phys.cpu().numpy(),        # Original fit params
        p_fit_filtered=p_fit_filtered.cpu().numpy(), # Filtered params
        y_fit=y_fit.cpu().numpy(),             # Original fit curve
        y_fit_filtered=y_fit_filtered.cpu().numpy(), # Filtered fit curve
        spectrum=spectrum.cpu().numpy(),
        metrics=metrics,
        mask_keep=mask_keep.cpu().numpy()      # Mask of kept components
    )
    
    # 6. Plotting
    print("Plotting results...")

    # Model initial output (before LM)
    y_model_initial = generate_model_output(pred_params_phys, x_grid)
    
    # Select samples to plot
    # Prefer samples with some signal (max value > noise)
    # But for now just random or first N
    indices = np.linspace(0, min(B, args.num_samples)-1, min(B, args.num_samples), dtype=int)
    if B > args.num_samples:
         indices = np.arange(args.num_samples)

    # Reshape p_fit for plotting components
    p_fit_phys = p_fit_phys_flat.view(B, args.k_max, 3)

    fig, axes = plt.subplots(3, len(indices), figsize=(4*len(indices), 9))
    
    if len(indices) == 1:
        axes = axes.reshape(3, 1)
        
    for i, idx in enumerate(indices):
        noise_val = dataset.noise[idx].item() if hasattr(dataset, "noise") and dataset.noise is not None else 0.0

        # Row 1: Model Output
        ax1 = axes[0, i]
        ax1.plot(x_grid.cpu().numpy(), spectrum[idx].cpu().numpy(), 'k-', label='Data', alpha=0.3)
        ax1.plot(x_grid.cpu().numpy(), y_model_initial[idx].cpu().numpy(), 'r-', label='Model Total', linewidth=1.5)
        
        # Plot Model Components
        params_mod = pred_params_phys[idx] # (K, 3)
        for k in range(params_mod.shape[0]):
            A, mu, sigma = params_mod[k]
            if A > 1e-4: # Filter very small components
                y_comp = gaussian_profile_torch(x_grid, A, mu, sigma)
                ax1.plot(x_grid.cpu().numpy(), y_comp.cpu().numpy(), 'r--', alpha=0.5, linewidth=1)

        ax1.set_title(f"Sample {idx} - Model Output")
        if i == 0: ax1.legend()
        
        # Row 2: LM Refined
        ax2 = axes[1, i]
        ax2.plot(x_grid.cpu().numpy(), spectrum[idx].cpu().numpy(), 'k-', label='Data', alpha=0.3)
        # Use filtered total fit (Green solid line)
        ax2.plot(x_grid.cpu().numpy(), y_fit_filtered[idx].cpu().numpy(), 'g-', label='LM Total (Filtered)', linewidth=1.5)
        
        # Plot LM Components
        params_lm = p_fit_phys[idx] # (K, 3)
        for k in range(params_lm.shape[0]):
            A, mu, sigma = params_lm[k]
            
            # Check SNR condition: A < 1.5 * noise -> Grey
            if noise_val > 0 and A < 1.5 * noise_val:
                color = 'gray'
                alpha = 0.5
                label = None # Don't label every discarded component
            else:
                color = 'g' 
                alpha = 0.5
                label = None
                
            if A > 1e-4:
                y_comp = gaussian_profile_torch(x_grid, A, mu, sigma)
                ax2.plot(x_grid.cpu().numpy(), y_comp.cpu().numpy(), linestyle='--', color=color, alpha=alpha, linewidth=1, label=label)

        # Calculate Reduced Chi2 for the filtered fit
        spec_i = spectrum[idx]
        y_fit_i = y_fit_filtered[idx]
        noise_i = noise_all[idx].item()
        if noise_i <= 1e-9: noise_i = 1.0
        
        chi2_i = torch.sum(((spec_i - y_fit_i) / noise_i)**2).item()
        L = spec_i.shape[0]
        n_comps = mask_keep[idx].sum().item()
        dof = max(1, L - 3 * n_comps)
        red_chi2_i = chi2_i / dof

        ax2.set_title(f"Sample {idx} - LM Refined\n$\\chi^2_{{red}}={red_chi2_i:.2f}$")
        if i == 0: ax2.legend()
        
        # Row 3: Residuals (Fit - Data)
        ax3 = axes[2, i]
        residual = y_fit_filtered[idx].cpu().numpy() - spectrum[idx].cpu().numpy()
        ax3.plot(x_grid.cpu().numpy(), residual, 'b-', linewidth=1, label='Residual (Fit - Data)')
        ax3.axhline(0, color='k', linestyle='--', alpha=0.5)
        
        # Show Noise Level
        if noise_val > 0:
            ax3.axhline(noise_val, color='gray', linestyle=':', alpha=0.5)
            ax3.axhline(-noise_val, color='gray', linestyle=':', alpha=0.5)
            ax3.fill_between(x_grid.cpu().numpy(), -noise_val, noise_val, color='gray', alpha=0.1, label='1$\sigma$ Noise')
            
        ax3.set_title(f"Sample {idx} - Residuals")
        if i == 0: ax3.legend()
        
    plt.tight_layout()
    output_plot = f"{output_dir}/inference_lm_refine.png"
    plt.savefig(output_plot)
    print(f"Saved plot to {output_plot}")
    
    # --- Plot Improvement Analysis (Before vs After) ---
    print("Checking for improvement in re-refined samples...")
    
    # Calculate final Reduced Chi2 for all samples (Needed for 'After' value)
    noise_safe_plot = noise_all.clamp(min=1e-9)
    # y_fit_filtered and spectrum are on device
    chi2_batch = torch.sum(((y_fit_filtered - spectrum) / noise_safe_plot)**2, dim=1) # (B,)
    
    # DOF per sample
    n_comps_per_sample = mask_keep.sum(dim=1) # (B,)
    L_val = spectrum.shape[1]
    dof_batch = (L_val - 3 * n_comps_per_sample).clamp(min=1)
    
    red_chi2_batch = chi2_batch / dof_batch

    if bad_sample_indices is not None and bad_sample_indices.numel() > 0:
        print(f"Plotting improvement analysis for {bad_sample_indices.numel()} re-refined samples...")
        
        # Sort by original Chi2 descending to show worst cases first
        if bad_sample_indices.numel() > 1:
             values, sorted_idx = torch.sort(chi2_before, descending=True)
             # Limit to top 20
             plot_indices_local = sorted_idx[:20] 
        else:
             plot_indices_local = torch.tensor([0], device=device)
             
        n_plot = len(plot_indices_local)
        
        # Setup plot: One row per sample, 2 columns (Before, After)
        # Adjust height
        fig_imp, axes_imp = plt.subplots(n_plot, 2, figsize=(12, 3*n_plot))
        if n_plot == 1: axes_imp = axes_imp.reshape(1, 2)
        
        for i, local_idx in enumerate(plot_indices_local):
            global_idx = bad_sample_indices[local_idx].item()
            
            # Data
            spec_i = spectrum[global_idx].cpu().numpy()
            x_i = x_grid.cpu().numpy()
            noise_i = noise_all[global_idx].item()
            
            # Before
            y_before_i = y_fit_before[local_idx].cpu().numpy()
            chi2_before_i = chi2_before[local_idx].item()
            
            # Parameters Before (Bad)
            if p_fit_before is not None:
                params_before = p_fit_before[local_idx] # (K, 3)
            else:
                params_before = None

            # After (Filtered Result)
            y_after_i = y_fit_filtered[global_idx].cpu().numpy()
            chi2_after_i = red_chi2_batch[global_idx].item()
            
            # Parameters After (Refined)
            params_after = p_fit_phys[global_idx] # (K, 3) - Note: p_fit_phys is updated with refined values
            mask_after = mask_keep[global_idx] # (K,)
            
            # Plot Before
            ax_b = axes_imp[i, 0]
            ax_b.plot(x_i, spec_i, 'k-', alpha=0.3, label='Data')
            ax_b.plot(x_i, y_before_i, 'r--', label='Total Fit', linewidth=1.5)
            
            # Plot Components Before
            if params_before is not None:
                for k in range(params_before.shape[0]):
                    A, mu, sigma = params_before[k]
                    if A > 1e-4:
                        y_comp = gaussian_profile_torch(x_grid, A, mu, sigma)
                        ax_b.plot(x_i, y_comp.cpu().numpy(), linestyle=':', color='blue', alpha=0.5, linewidth=1)

            ax_b.set_title(f"Sample {global_idx} - BEFORE Refine\n$\\chi^2_{{red}}={chi2_before_i:.2f}$")
            if i == 0: ax_b.legend()
            
            # Plot After
            ax_a = axes_imp[i, 1]
            ax_a.plot(x_i, spec_i, 'k-', alpha=0.3, label='Data')
            ax_a.plot(x_i, y_after_i, 'g-', label='Total Fit', linewidth=1.5)
            
            # Plot Components After
            for k in range(params_after.shape[0]):
                A, mu, sigma = params_after[k]
                
                # Check if component is kept
                if mask_after[k]:
                    color = 'g'
                    linestyle = '--'
                    alpha = 0.6
                else:
                    color = 'gray'
                    linestyle = ':'
                    alpha = 0.3
                    
                if A > 1e-4:
                    y_comp = gaussian_profile_torch(x_grid, A, mu, sigma)
                    ax_a.plot(x_i, y_comp.cpu().numpy(), linestyle=linestyle, color=color, alpha=alpha, linewidth=1)
            
            ax_a.set_title(f"Sample {global_idx} - AFTER Refine\n$\\chi^2_{{red}}={chi2_after_i:.2f}$")
            if i == 0: ax_a.legend()
            
        plt.tight_layout()
        output_imp_plot = f"{output_dir}/inference_improvement.png"
        plt.savefig(output_imp_plot)
        print(f"Saved improvement plot to {output_imp_plot}")
        plt.close(fig_imp)
    else:
        print("No samples triggered re-refinement, skipping improvement plot.")
    
    # Print Performance Stats
    print("\n" + "="*40)
    print("Performance Statistics")
    print("="*40)
    print(f"Total Samples: {B}")
    
    print(f"\nModel Inference:")
    print(f"  Duration: {inference_duration:.4f} s")
    print(f"  Throughput: {B/inference_duration:.2f} samples/s")
    
    print(f"\nLM Refinement:")
    print(f"  Duration: {lm_duration:.4f} s")
    print(f"  Throughput: {B/lm_duration:.2f} samples/s")
    
    print(f"\nTotal Time (Inference + LM): {inference_duration + lm_duration:.4f} s")
    print("="*40 + "\n")

    if args.test_scipy:
        print("Running Scipy curve_fit benchmark (CPU)...")
        
        x_np = x_grid.cpu().numpy()
        
        t_start_scipy = time.time()
        
        # pred_params_phys is (B, K, 3) in physical units
        p0_all = pred_params_phys.cpu().numpy()
        
        scipy_success_count = 0
        
        print(f"Fitting {B} samples with Scipy...")
        
        from tqdm import tqdm
        for i in tqdm(range(B), desc="Scipy Fit"):
            # Get spectrum from dataset
            spectrum_item = dataset[i]['spectrum']
            if hasattr(spectrum_item, 'numpy'):
                spectrum_i = spectrum_item.numpy()
            else:
                spectrum_i = spectrum_item
            
            # Initial guess
            p0 = p0_all[i].flatten() # (3*K,)
            
            try:
                # Construct bounds
                K_curr = len(p0) // 3
                lower_bounds = []
                upper_bounds = []
                for _ in range(K_curr):
                    lower_bounds.extend([0, -np.inf, 1e-6]) # A>0, mu unconstrained, sigma>0
                    upper_bounds.extend([np.inf, np.inf, np.inf])
                
                # curve_fit
                popt, pcov = curve_fit(
                    multi_gaussian_func, 
                    x_np, 
                    spectrum_i, 
                    p0=p0, 
                    bounds=(lower_bounds, upper_bounds),
                    maxfev=100 # Limit iterations
                )
                scipy_success_count += 1
            except Exception as e:
                # Optimization failed
                pass
                
        t_end_scipy = time.time()
        duration_scipy = t_end_scipy - t_start_scipy
        throughput_scipy = B / duration_scipy
        throughput_lm = B / lm_duration
        
        print("\n" + "="*40)
        print("Scipy Benchmark Results")
        print("="*40)
        print(f"Total Samples: {B}")
        print(f"Successful Fits: {scipy_success_count}")
        print(f"Duration: {duration_scipy:.4f} s")
        print(f"Throughput: {throughput_scipy:.2f} samples/s")
        print(f"Speedup (LM / Scipy): {throughput_lm / throughput_scipy:.2f}x")
        print("="*40 + "\n")

if __name__ == "__main__":
    main()
