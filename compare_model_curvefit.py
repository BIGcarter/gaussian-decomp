
import os
import torch
import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm
from scipy.optimize import linear_sum_assignment
import pandas as pd
import seaborn as sns

from utils import GaussianDataset, gaussian_profile
from inference_stat import load_model

def match_predictions_to_gt(
    pred_params: dict, # {'A': [N], 'mu': [N], 'sigma': [N]}
    gt_params: dict,   # {'A': [M], 'mu': [M], 'sigma': [M]}
):
    """
    Match predicted components to GT components using Hungarian algorithm.
    Returns matched indices (pred_idx, gt_idx).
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
    
    return row_ind, col_ind

def evaluate_sample(
    spectrum: np.ndarray,
    gt_params: dict,
    model_pred_params: dict,
    curvefit_pred_params: dict,
    results: list,
    sample_idx: int
):
    # GT
    gt_A = gt_params['A']
    gt_mu = gt_params['mu']
    gt_sigma = gt_params['sigma']
    
    # Model
    model_A = model_pred_params['A']
    model_mu = model_pred_params['mu']
    model_sigma = model_pred_params['sigma']
    
    # CurveFit
    cf_A = curvefit_pred_params['A']
    cf_mu = curvefit_pred_params['mu']
    cf_sigma = curvefit_pred_params['sigma']
    
    # Match Model -> GT
    m_p_idx, m_g_idx = match_predictions_to_gt(
        {'A': model_A, 'mu': model_mu, 'sigma': model_sigma},
        {'A': gt_A, 'mu': gt_mu, 'sigma': gt_sigma}
    )
    
    for p, g in zip(m_p_idx, m_g_idx):
        results.append({
            'method': 'Model',
            'sample_idx': sample_idx,
            'param': 'A',
            'pred': model_A[p],
            'gt': gt_A[g],
            'abs_error': abs(model_A[p] - gt_A[g])
        })
        results.append({
            'method': 'Model',
            'sample_idx': sample_idx,
            'param': 'mu',
            'pred': model_mu[p],
            'gt': gt_mu[g],
            'abs_error': abs(model_mu[p] - gt_mu[g])
        })
        results.append({
            'method': 'Model',
            'sample_idx': sample_idx,
            'param': 'sigma',
            'pred': model_sigma[p],
            'gt': gt_sigma[g],
            'abs_error': abs(model_sigma[p] - gt_sigma[g])
        })
        
    # Match CurveFit -> GT
    c_p_idx, c_g_idx = match_predictions_to_gt(
        {'A': cf_A, 'mu': cf_mu, 'sigma': cf_sigma},
        {'A': gt_A, 'mu': gt_mu, 'sigma': gt_sigma}
    )
    
    for p, g in zip(c_p_idx, c_g_idx):
        results.append({
            'method': 'CurveFit',
            'sample_idx': sample_idx,
            'param': 'A',
            'pred': cf_A[p],
            'gt': gt_A[g],
            'abs_error': abs(cf_A[p] - gt_A[g])
        })
        results.append({
            'method': 'CurveFit',
            'sample_idx': sample_idx,
            'param': 'mu',
            'pred': cf_mu[p],
            'gt': gt_mu[g],
            'abs_error': abs(cf_mu[p] - gt_mu[g])
        })
        results.append({
            'method': 'CurveFit',
            'sample_idx': sample_idx,
            'param': 'sigma',
            'pred': cf_sigma[p],
            'gt': gt_sigma[g],
            'abs_error': abs(cf_sigma[p] - gt_sigma[g])
        })
    
    # Count Comparison
    results_count = {
        'sample_idx': sample_idx,
        'gt_count': len(gt_A),
        'model_count': len(model_A),
        'curvefit_count': len(cf_A)
    }
    return results_count

def main():
    # Configuration
    data_path = "/home/maixf/code/astro_dl/gaussian_decomp/sim_data/stage2_test_5k_blending.npz"
    model_path = "/home/maixf/code/astro_dl/gaussian_decomp/checkpoints/last_model.pth"
    save_dir = "comparison_results"
    os.makedirs(save_dir, exist_ok=True)
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    # Load Data
    print(f"Loading data from {data_path}")
    dataset = GaussianDataset(data_path)
    
    # Load Model
    print(f"Loading model from {model_path}")
    # Checkpoint seems to have k_max=12 based on error log
    model_k_max = 12 
    print(f"Forcing model k_max={model_k_max}")
    model = load_model(model_path, k_max=model_k_max, device=device)
    model.eval()
    
    # Run Comparison
    # We will limit to N samples
    N_SAMPLES = 2000 
    p_threshold = 0.8
    print(f"Running comparison on first {N_SAMPLES} samples with p_threshold={p_threshold}...")
    
    results = []
    results_counts = []
    
    with torch.no_grad():
        for i in tqdm(range(min(N_SAMPLES, len(dataset)))):
            item = dataset[i]
            spectrum_t = item['spectrum'].to(device).unsqueeze(0).unsqueeze(0) # 1, 1, C
            spectrum_np = item['spectrum'].numpy()
            
            # 1. Ground Truth (Simulation Truth)
            mask_sim = item['mask_sim'].bool().numpy()
            gt_params = {
                'A': item['A_sim'].numpy()[mask_sim],
                'mu': item['mu_sim'].numpy()[mask_sim],
                'sigma': item['sigma_sim'].numpy()[mask_sim]
            }
            
            # 2. Model Prediction
            out = model(spectrum_t)
            p_logits = out['pred_logits'].sigmoid().squeeze() # K
            p_params = out['pred_params'].squeeze() # K, 3
            
            mask_pred = p_logits > p_threshold
            mask_pred_np = mask_pred.cpu().numpy()
            
            model_pred_params = {
                'A': p_params[:, 0][mask_pred].cpu().numpy(),
                'mu': p_params[:, 1][mask_pred].cpu().numpy(),
                'sigma': p_params[:, 2][mask_pred].cpu().numpy()
            }
            
            # 3. Curve Fit Prediction (From Dataset "True" / Label)
            # The dataset "A", "mu", "sigma" are the results of curve fitting (or the labels used for training)
            mask_cf = item['mask'].bool().numpy()
            curvefit_pred_params = {
                'A': item['A'].numpy()[mask_cf],
                'mu': item['mu'].numpy()[mask_cf],
                'sigma': item['sigma'].numpy()[mask_cf]
            }
            
            # Evaluate
            r_count = evaluate_sample(spectrum_np, gt_params, model_pred_params, curvefit_pred_params, results, i)
            results_counts.append(r_count)
            
    # Analysis
    df = pd.DataFrame(results)
    df_counts = pd.DataFrame(results_counts)
    
    # --- Count Metrics ---
    print("\nComponent Count Estimation:")
    
    # Accuracy
    acc_model = (df_counts['model_count'] == df_counts['gt_count']).mean()
    acc_cf = (df_counts['curvefit_count'] == df_counts['gt_count']).mean()
    
    # Mean Error (Bias)
    bias_model = (df_counts['model_count'] - df_counts['gt_count']).mean()
    bias_cf = (df_counts['curvefit_count'] - df_counts['gt_count']).mean()
    
    # MAE
    mae_model = (df_counts['model_count'] - df_counts['gt_count']).abs().mean()
    mae_cf = (df_counts['curvefit_count'] - df_counts['gt_count']).abs().mean()
    
    print(f"Model Accuracy: {acc_model:.4f}, Bias: {bias_model:.4f}, MAE: {mae_model:.4f}")
    print(f"CurveFit Accuracy: {acc_cf:.4f}, Bias: {bias_cf:.4f}, MAE: {mae_cf:.4f}")
    
    # Save metrics
    with open(f"{save_dir}/count_metrics.txt", "w") as f:
        f.write("Component Count Estimation Metrics\n")
        f.write(f"Model Accuracy: {acc_model:.4f}, Bias: {bias_model:.4f}, MAE: {mae_model:.4f}\n")
        f.write(f"CurveFit Accuracy: {acc_cf:.4f}, Bias: {bias_cf:.4f}, MAE: {mae_cf:.4f}\n")
    
    # Confusion Matrices
    from sklearn.metrics import confusion_matrix
    
    max_k = max(df_counts['gt_count'].max(), df_counts['model_count'].max(), df_counts['curvefit_count'].max())
    labels = list(range(1, int(max_k) + 1)) # Assuming at least 1 component
    
    cm_model = confusion_matrix(df_counts['gt_count'], df_counts['model_count'], labels=labels)
    cm_cf = confusion_matrix(df_counts['gt_count'], df_counts['curvefit_count'], labels=labels)
    
    fig, axes = plt.subplots(1, 2, figsize=(16, 7))
    
    sns.heatmap(cm_model, annot=True, fmt='d', cmap='Blues', ax=axes[0], xticklabels=labels, yticklabels=labels)
    axes[0].set_title(f'Model Confusion Matrix (Acc: {acc_model:.2f})')
    axes[0].set_xlabel('Predicted Count')
    axes[0].set_ylabel('GT Count')
    
    sns.heatmap(cm_cf, annot=True, fmt='d', cmap='Greens', ax=axes[1], xticklabels=labels, yticklabels=labels)
    axes[1].set_title(f'CurveFit Confusion Matrix (Acc: {acc_cf:.2f})')
    axes[1].set_xlabel('Predicted Count')
    axes[1].set_ylabel('GT Count')
    
    plt.tight_layout()
    plt.savefig(f"{save_dir}/count_confusion_matrix.png")
    print(f"Saved confusion matrices to {save_dir}/count_confusion_matrix.png")

            
    # Analysis
    df = pd.DataFrame(results)
    
    # Calculate Mean Absolute Error
    mae = df.groupby(['method', 'param'])['abs_error'].mean().unstack()
    print("\nMean Absolute Error (MAE):")
    print(mae)
    
    # Save MAE
    mae.to_csv(f"{save_dir}/mae_comparison.csv")
    
    # Plotting
    params = ['A', 'mu', 'sigma']
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    
    for i, param in enumerate(params):
        ax = axes[i]
        subset = df[df['param'] == param]
        
        sns.boxplot(data=subset, x='method', y='abs_error', ax=ax, showfliers=False)
        ax.set_title(f'Absolute Error Distribution: {param}')
        ax.set_ylabel('Absolute Error')
        ax.grid(True, alpha=0.3)
        
    plt.tight_layout()
    plt.savefig(f"{save_dir}/error_comparison_boxplot.png")
    print(f"Saved boxplot to {save_dir}/error_comparison_boxplot.png")
    
    # Scatter Plots
    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    
    for i, param in enumerate(params):
        # Model
        ax = axes[0, i]
        subset = df[(df['param'] == param) & (df['method'] == 'Model')]
        ax.scatter(subset['gt'], subset['pred'], alpha=0.5, s=10, label='Model')
        
        min_val = min(subset['gt'].min(), subset['pred'].min())
        max_val = max(subset['gt'].max(), subset['pred'].max())
        ax.plot([min_val, max_val], [min_val, max_val], 'r--')
        
        ax.set_title(f'Model: {param}')
        ax.set_xlabel('GT')
        ax.set_ylabel('Pred')
        
        # CurveFit
        ax = axes[1, i]
        subset = df[(df['param'] == param) & (df['method'] == 'CurveFit')]
        ax.scatter(subset['gt'], subset['pred'], alpha=0.5, s=10, color='orange', label='CurveFit')
        
        # Use same limits as model for comparison? Maybe not, as outliers differ
        min_val = min(subset['gt'].min(), subset['pred'].min())
        max_val = max(subset['gt'].max(), subset['pred'].max())
        ax.plot([min_val, max_val], [min_val, max_val], 'r--')
        
        ax.set_title(f'CurveFit: {param}')
        ax.set_xlabel('GT')
        ax.set_ylabel('Pred')

    plt.tight_layout()
    plt.savefig(f"{save_dir}/scatter_comparison.png")
    print(f"Saved scatter plot to {save_dir}/scatter_comparison.png")

if __name__ == "__main__":
    main()
