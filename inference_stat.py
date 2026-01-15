import torch
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from torch.utils.data import DataLoader
from scipy.optimize import linear_sum_assignment
from sklearn.metrics import confusion_matrix, accuracy_score, precision_recall_fscore_support
# import pandas as pd

from model import GaussianDETR1D
from utils import GaussianDataset, gaussian_profile_torch

import time 

import shutil
import os 
import importlib.util

def load_model(checkpoint_path: str, in_chs: int = 1, k_max: int = 6, device: torch.device = torch.device("cpu")):
    """Load trained model from checkpoint"""
    # Note: GaussianDETR1D hardcodes in_chs=1 in its stem, so we don't pass it.
    
    # Try to load model architecture from snapshot
    ckpt_dir = os.path.dirname(checkpoint_path)
    arch_path = os.path.join(ckpt_dir, "model_arch.py")
    
    if os.path.exists(arch_path):
        print(f"Loading model architecture from snapshot: {arch_path}")
        spec = importlib.util.spec_from_file_location("dynamic_model", arch_path)
        dynamic_model_module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(dynamic_model_module)
        GaussianDETR1D_CLS = dynamic_model_module.GaussianDETR1D
    else:
        print("Snapshot not found, using current model.py")
        GaussianDETR1D_CLS = GaussianDETR1D

    model = GaussianDETR1D_CLS(K_max=k_max, num_encoder_layers = 6, num_decoder_layers=6).to(device) # default 4,6
    
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    # Print model parameters and memory usage
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Total parameters: {total_params:,}")
    print(f"Trainable parameters: {trainable_params:,}")
    
    print(f"Model loaded from {checkpoint_path}")
    print(f"Trained epoch: {checkpoint.get('epoch', 'unknown')}")
    
    return model

def plot_kde_comparison(
    matched_preds: dict,
    matched_gts: dict,
    save_dir: str = "inference_results",
    hist_x_limits: dict = None
):
    """Plot KDE comparison for A, mu, sigma"""
    import matplotlib.gridspec as gridspec
    Path(save_dir).mkdir(exist_ok=True)
    
    params = ['A', 'mu', 'sigma']
    
    # Increased height for the new row, use GridSpec for layout
    fig = plt.figure(figsize=(18, 16))
    gs = gridspec.GridSpec(3, 3, height_ratios=[3, 1, 3], figure=fig)
    
    for i, param in enumerate(params):
        preds = np.array(matched_preds[param])
        gts = np.array(matched_gts[param])
        
        #  reconstruct the mask 
        mask_A = np.array(matched_gts['A']) < 0.99
        
        # Apply mask
        preds = preds[mask_A]
        gts = gts[mask_A]
        
        if len(preds) == 0:
            print(f"Warning: No points left after filtering A < 0.95 for {param}")
            continue

        # Calculate metrics
        mae = np.mean(np.abs(preds - gts))
        bias = np.mean(preds - gts)
        scatter = np.std(preds - gts)
        
        # NMAD
        residuals = preds - gts
        median_res = np.median(residuals)
        nmad = 1.4826 * np.median(np.abs(residuals - median_res))
        
        # --- Top Row: Scatter Plot ---
        ax1 = plt.subplot(gs[0, i])
        ax1.hexbin(gts, preds, gridsize=50, cmap='Blues', mincnt=1, vmin=0, vmax=100)
        
        # Plot 1:1 line
        min_val = min(gts.min(), preds.min())
        max_val = max(gts.max(), preds.max())
        ax1.plot([min_val, max_val], [min_val, max_val], 'r--', alpha=0.8, linewidth=1.5)
        
        ax1.set_ylabel(f'Predicted {param}')
        ax1.set_title(f'{param}\nMAE: {mae:.2e}, Bias: {bias:.2e}\nScatter: {scatter:.2e}, NMAD: {nmad:.2e}')
        ax1.grid(True, alpha=0.3)
        ax1.set_xticklabels([]) # Hide x labels for top plot
        
        # --- Middle Row: Residual Plot (New) ---
        ax2 = plt.subplot(gs[1, i], sharex=ax1)
        ax2.hexbin(gts, residuals, gridsize=50, cmap='Blues', mincnt=1, vmin=0, vmax=75)
        ax2.axhline(0, color='r', linestyle='--', linewidth=1.0)
        
        # Make y-axis symmetric around 0
        max_res = np.percentile(np.abs(residuals), 99.5) # Use 99.5% to avoid extreme outliers
        if max_res == 0: max_res = 0.1
        ax2.set_ylim([-max_res, max_res])
        
        ax2.set_ylabel('Pred - GT')
        ax2.set_xlabel(f'Ground Truth {param}')
        ax2.grid(True, alpha=0.3)

        # Adjust limits if needed
        if i==2:
            ax1.set_xlim([0,0.04])
            ax1.set_ylim([0,0.04])
            # ax2 automatically shares xlim due to sharex
            
        # --- Bottom Row: Error Histogram (Absolute) ---
        ax3 = plt.subplot(gs[2, i])
    
        # Calculate diff based on user request (Absolute Percentage)
        if param == 'A':
            # Relative to 1 (percentage)
            diff = np.abs(preds - gts) * 100
            xlabel_text = f'{param} Absolute Error |Pred - GT| [%]'
        elif param == 'mu':
             # Relative to full length (percentage)
            diff = np.abs(preds - gts) * 100
            xlabel_text = f'{param} Absolute Error |Pred - GT| [% of Length]'
        elif param == 'sigma':
            # Relative to GT (percentage)
            # Avoid division by zero just in case
            safe_gts = gts.copy()
            safe_gts[safe_gts == 0] = 1e-6
            diff = np.abs((preds - gts) / safe_gts) * 100
            xlabel_text = f'{param} Relative Absolute Error |(Pred - GT)/GT| [%]'
        else:
            diff = np.abs(preds - gts)
            xlabel_text = f'{param} Absolute Error |Pred - GT|'
        
        # Calculate stats for histogram
        mean_diff = np.mean(diff)
        median_diff = np.median(diff)
        p68 = np.percentile(diff, 68)
        p95 = np.percentile(diff, 95)
        
        # Determine range (Show full range)
        max_val = np.max(diff)
        if max_val == 0: max_val = 0.1 # Fallback
        
        # Apply custom X-axis limit if provided
        hist_range = (0, max_val)
        if hist_x_limits and param in hist_x_limits:
             if hist_x_limits[param] is not None:
                 hist_range = hist_x_limits[param]
                 max_val = hist_range[1] # Update for bin calculation if needed or just display
        
        bins = 50
        ax3.hist(diff, bins=bins, range=hist_range, color='skyblue', edgecolor='black', alpha=0.7)
        
        ax3.axvline(mean_diff, color='orange', linestyle='-', linewidth=1.5, label=f'Mean: {mean_diff:.2f}%')
        ax3.axvline(median_diff, color='green', linestyle='-', linewidth=1.5, label=f'Median: {median_diff:.2f}%')
        ax3.axvline(p68, color='purple', linestyle='--', linewidth=1.5, label=f'68%: {p68:.2f}%')
        ax3.axvline(p95, color='red', linestyle='--', linewidth=1.5, label=f'95%: {p95:.2f}%')
        
        ax3.set_xlabel(xlabel_text)
        ax3.set_ylabel('Count')
        ax3.set_title(f'{param} Absolute Error Distribution')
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
    
    # Get max count to define matrix size
    if not pred_counts or not gt_counts:
        print("No data for confusion matrix.")
        return
    
    # User requested 0-6 classes
    valid_labels = [1, 2, 3, 4, 5, 6,7,8,9,10]
    
    cm = confusion_matrix(gt_counts, pred_counts, labels=valid_labels)
    
    plt.figure(figsize=(8, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=valid_labels, yticklabels=valid_labels, cbar=False)
    
    plt.xlabel('Predicted Component Count')
    plt.ylabel('GT Component Count')
    
    save_path = f"{save_dir}/component_count_confusion_matrix.png"
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved confusion matrix to {save_path}")

def match_predictions_to_gt(
    pred_params: dict, # {'A': [N], 'mu': [N], 'sigma': [N]}
    gt_params: dict,   # {'A': [M], 'mu': [M], 'sigma': [M]}
    cost_threshold: float = 0.5 # Threshold to consider a valid match? Or just match best
):
    """
    Match predicted components to GT components using Hungarian algorithm.
    Returns matched predictions and GTs for analysis.
    """
    N = len(pred_params['mu'])
    M = len(gt_params['mu'])
    
    if N == 0 or M == 0:
        return [], []
    
    w_A = 1.0
    w_mu = 5.0
    w_sigma = 1.0
    
    # Expand to (N, M)
    diff_A = np.abs(pred_params['A'][:, None] - gt_params['A'][None, :])
    diff_mu = np.abs(pred_params['mu'][:, None] - gt_params['mu'][None, :])
    diff_sigma = np.abs(pred_params['sigma'][:, None] - gt_params['sigma'][None, :])
    
    cost_matrix = w_A * diff_A + w_mu * diff_mu + w_sigma * diff_sigma
    
    row_ind, col_ind = linear_sum_assignment(cost_matrix)
    
    matched_p_indices = []
    matched_g_indices = []
    
    for r, c in zip(row_ind, col_ind):
        # Optional: Add threshold check here if we want to filter bad matches
        matched_p_indices.append(r)
        matched_g_indices.append(c)
            
    return matched_p_indices, matched_g_indices

def run_inference(
    model: torch.nn.Module,
    test_loader: DataLoader,
    device: torch.device,
    plot_interval: int = 20,
    save_dir: str = "inference_results",
    hist_x_limits: dict = None
):
    """Run inference and perform statistical analysis"""
    model.eval()
    
    all_pred_params = {'A': [], 'mu': [], 'sigma': []}
    all_gt_params = {'A': [], 'mu': [], 'sigma': []}
    
    pred_counts = []
    gt_counts = []
    
    # Containers for matched pairs (for regression analysis)
    matched_preds_flat = {'A': [], 'mu': [], 'sigma': []}
    matched_gts_flat = {'A': [], 'mu': [], 'sigma': []}
    
    print("Running inference...")
    
    with torch.no_grad():
        for batch_idx, batch in enumerate(test_loader):
            spectrum = batch["spectrum"].to(device)
            if spectrum.dim() == 2:
                spectrum = spectrum.unsqueeze(1)
            
            outputs = model(spectrum)
            pred_logits = outputs["pred_logits"] # B, K, 2
            pred_params = outputs["pred_params"] # B, K, 3
            
            # Get probabilities
            p_peak = pred_logits.sigmoid().squeeze(-1) # B, K
            
            # Unbind params
            A_pred, mu_pred, sigma_pred = pred_params.unbind(dim=-1)
            
            # Process each sample in batch
            batch_size = spectrum.shape[0]
            for i in range(batch_size):
                # 1. Get GT components
                mask_gt = batch["mask"][i].bool().cpu().numpy()
                gt_A = batch["A"][i].cpu().numpy()[mask_gt]
                gt_mu = batch["mu"][i].cpu().numpy()[mask_gt]
                gt_sigma = batch["sigma"][i].cpu().numpy()[mask_gt]
                
                gt_count = len(gt_A)
                gt_counts.append(gt_count)
                
                # 2. Get Predicted components (threshold > 0.8)
                mask_pred = p_peak[i] > 0.8
                pred_A = A_pred[i][mask_pred].cpu().numpy()
                pred_mu = mu_pred[i][mask_pred].cpu().numpy()
                pred_sigma = sigma_pred[i][mask_pred].cpu().numpy()
                
                pred_count = len(pred_A)
                pred_counts.append(pred_count)
                
                # 3. Match predictions to GT
                if pred_count > 0 and gt_count > 0:
                    p_indices, g_indices = match_predictions_to_gt(
                        {'A': pred_A, 'mu': pred_mu, 'sigma': pred_sigma},
                        {'A': gt_A, 'mu': gt_mu, 'sigma': gt_sigma}
                    )
                    
                    for p_idx, g_idx in zip(p_indices, g_indices):
                        matched_preds_flat['A'].append(pred_A[p_idx])
                        matched_preds_flat['mu'].append(pred_mu[p_idx])
                        matched_preds_flat['sigma'].append(pred_sigma[p_idx])
                        
                        matched_gts_flat['A'].append(gt_A[g_idx])
                        matched_gts_flat['mu'].append(gt_mu[g_idx])
                        matched_gts_flat['sigma'].append(gt_sigma[g_idx])
                        
    # Generate Plots
    print("Generating plots...")
    
    # KDE Plots for Parameters
    if len(matched_preds_flat['A']) > 0:
        plot_kde_comparison(matched_preds_flat, matched_gts_flat, save_dir, hist_x_limits=hist_x_limits)
    else:
        print("No matched components found for KDE plot.")
    
    # Confusion Matrix for Counts
    plot_confusion_matrix(pred_counts, gt_counts, save_dir)

    # Filter for non-empty GT classes
    unique_gt = sorted(list(set(gt_counts)))
    
    accuracy = accuracy_score(gt_counts, pred_counts)
    precision, recall, f1, _ = precision_recall_fscore_support(
        gt_counts, 
        pred_counts, 
        labels=unique_gt, 
        average='macro', 
        zero_division=0
    )
    
    print("\n" + "="*40)
    print("Component Count Estimation Metrics (Non-empty GT classes only)")
    print(f"Classes evaluated: {unique_gt}")
    print("="*40)
    print(f"Accuracy:  {accuracy:.4f}")
    print(f"Precision: {precision:.4f} (Macro)")
    print(f"Recall:    {recall:.4f} (Macro)")
    print(f"F1 Score:  {f1:.4f} (Macro)")
    print("="*40 + "\n")
    
    # Save metrics to text file
    with open(f"{save_dir}/metrics.txt", "w") as f:
        f.write("Component Count Estimation Metrics\n")
        f.write(f"Accuracy:  {accuracy:.4f}\n")
        f.write(f"Precision: {precision:.4f} (Macro)\n")
        f.write(f"Recall:    {recall:.4f} (Macro)\n")
        f.write(f"F1 Score:  {f1:.4f} (Macro)\n")
    
    print("Inference analysis completed.")

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=str, default="checkpoints/best_model.pth", help="Path to the model checkpoint")
    parser.add_argument("--data", type=str, default=None, help="Path to the test data file")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    # Checkpoint path - change this to your model path
    checkpoint_path = args.checkpoint
    
    if not Path(checkpoint_path).exists():
        print(f"Checkpoint not found: {checkpoint_path}")
        # Try to find any checkpoint
        ckpts = list(Path("checkpoints").glob("*.pth")) + list(Path("checkpoints").glob("*.pt"))
        if ckpts:
            checkpoint_path = str(ckpts[0])
            print(f"Using alternative checkpoint: {checkpoint_path}")
        else:
            print("No checkpoints found. Exiting.")
            exit(1)
    
    # Load model
    model = load_model(checkpoint_path,k_max=12, device=device)
    
    # Load test data
    # test_set_path = "./sim_data/stage1_test_5k_noblending.npz"
    test_set_path = args.data

    test_set = GaussianDataset(test_set_path)
    test_loader = DataLoader(test_set, batch_size=32, shuffle=False)
    
    print(f"Test set size: {len(test_set)}")
    
    # Custom X-axis limits for histograms (A, mu, sigma)
    # Set to None to use auto-scaling, or a tuple (min, max) to fix the range
    hist_x_limits = {
        'A': (0,30),      # e.g., (0, 50)
        'mu': (0,2.5),     # e.g., (0, 20)
        'sigma': (0, 70)   # e.g., (0, 100)
    }

    # Run inference
    run_inference(model, test_loader, device, plot_interval=4, hist_x_limits=hist_x_limits)


