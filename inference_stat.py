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

def load_model(checkpoint_path: str, in_chs: int = 1, k_max: int = 6, device: torch.device = torch.device("cpu")):
    """Load trained model from checkpoint"""
    # Note: GaussianDETR1D hardcodes in_chs=1 in its stem, so we don't pass it.
    model = GaussianDETR1D(K_max=k_max, num_decoder_layers=6).to(device)
    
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
    save_dir: str = "inference_results"
):
    """Plot KDE comparison for A, mu, sigma"""
    Path(save_dir).mkdir(exist_ok=True)
    
    params = ['A', 'mu', 'sigma']
    param_ranges = {
        'A': (0.1, 1.0),
        'mu': (0.0, 1.0),
        'sigma': (0.0, 0.1) # Adjusted based on typical values
    }
    
    plt.figure(figsize=(18, 12))
    
    for i, param in enumerate(params):
        # --- Top Row: Scatter Plot ---
        plt.subplot(2, 3, i+1)
        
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
        
        plt.hexbin(gts, preds, gridsize=50, cmap='Blues', mincnt=1, vmin=0, vmax=100)
        
        # Plot 1:1 line
        min_val = min(gts.min(), preds.min())
        max_val = max(gts.max(), preds.max())
        plt.plot([min_val, max_val], [min_val, max_val], 'r--', alpha=0.8, linewidth=1.5)
        
        plt.xlabel(f'Ground Truth {param}')
        plt.ylabel(f'Predicted {param}')
        plt.title(f'{param}\nMAE: {mae:.2e}, Bias: {bias:.2e}\nScatter: {scatter:.2e}, NMAD: {nmad:.2e}')
        
        # Adjust limits if needed
        if i==2:
            plt.xlim([0,0.04])
            plt.ylim([0,0.04])
            
        # --- Bottom Row: Percentage Deviation Histogram ---
        plt.subplot(2, 3, i+4)
    
        
        if param == 'mu':
             pct_diff = (preds - gts) / (gts + 1e-6) * 100
        elif param == 'A':
             pct_diff = (preds - gts) / (gts + 1e-6) * 100
        elif param == 'sigma':
             pct_diff = (preds - gts) / (gts + 1e-6) * 100
             
        # Filter extreme outliers for better visualization
        pct_diff_filtered = pct_diff # Show all, let histogram handle bins
        
        # Calculate stats for histogram
        mean_diff = np.mean(pct_diff_filtered)
        median_diff = np.median(pct_diff_filtered)
        p16 = np.percentile(pct_diff_filtered, 16)
        p84 = np.percentile(pct_diff_filtered, 84)
        
        plt.hist(pct_diff_filtered, bins=50, range=(-50, 50), color='skyblue', edgecolor='black', alpha=0.7)
        plt.axvline(0, color='r', linestyle='--', linewidth=1.5)
        plt.axvline(mean_diff, color='orange', linestyle='-', linewidth=1.5, label=f'Mean: {mean_diff:.2f}%')
        plt.axvline(median_diff, color='green', linestyle='-', linewidth=1.5, label=f'Median: {median_diff:.2f}%')
        plt.axvspan(p16, p84, color='gray', alpha=0.2, label=f'1$\sigma$: [{p16:.2f}%, {p84:.2f}%]')
        
        plt.xlabel(f'{param} Percentage Deviation (%)')
        plt.ylabel('Count')
        plt.title(f'{param} Deviation Distribution')
        plt.legend(fontsize='small')
        plt.grid(True, alpha=0.3)
        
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

    # Filter out empty classes from GT
    # unique_gt = sorted(list(set(gt_counts)))
    
    # User requested 0-6 classes
    valid_labels = [0, 1, 2, 3, 4, 5, 6]
    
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
    
    # Calculate cost matrix (L1 distance on params)
    # Weights for different parameters can be tuned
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
        # if cost_matrix[r, c] < cost_threshold:
        matched_p_indices.append(r)
        matched_g_indices.append(c)
            
    return matched_p_indices, matched_g_indices

def run_inference(
    model: GaussianDETR1D,
    test_loader: DataLoader,
    device: torch.device,
    plot_interval: int = 20,
    save_dir: str = "inference_results"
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
                
                # 2. Get Predicted components (threshold > 0.5)
                mask_pred = p_peak[i] > 0.5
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
    
    # 1. KDE Plots for Parameters
    if len(matched_preds_flat['A']) > 0:
        plot_kde_comparison(matched_preds_flat, matched_gts_flat, save_dir)
    else:
        print("No matched components found for KDE plot.")
    
    # 2. Confusion Matrix for Counts
    plot_confusion_matrix(pred_counts, gt_counts, save_dir)

    # 3. Calculate and Print Metrics for Counts
    # Filter for non-empty GT classes
    unique_gt = sorted(list(set(gt_counts)))
    
    # We calculate metrics using all data, but specify labels=unique_gt to ignore classes not in GT
    # This effectively calculates precision/recall/f1 only for the classes that exist in GT.
    # Note: For precision, if a class is in GT but never predicted, precision is 0. 
    # If a class is NOT in GT but predicted (FP), it won't be in the average if we limit labels.
    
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
    parser.add_argument("--model", type=str, default="checkpoints/best_model.pth", help="Path to the model checkpoint")
    parser.add_argument("--data", type=str, default=None, help="Path to the test data file")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    # Checkpoint path - change this to your model path
    checkpoint_path = args.model
    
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
    
    # Run inference
    run_inference(model, test_loader, device, plot_interval=4)


