
from json import decoder
import torch
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from torch.utils.data import DataLoader
from model import GaussianDETR1D
from utils import GaussianDataset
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

    model = GaussianDETR1D_CLS(K_max=k_max, num_decoder_layers=6).to(device)
    
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    
    return model


def plot_sample_comparison(
    original_spectrum,
    gt_components,
    pred_components,
    reconstructed_pred,
    save_path,
    chi2=None,
    min_snr=None
):
    """
    Plot GT and Prediction comparison for a single sample.
    Row 1: Original + GT Components
    Row 2: Original + Pred Components + Pred Reconstruction
    """
    plt.figure(figsize=(10, 6))
    x = np.linspace(0, 1, len(original_spectrum))
    
    # --- Row 1: Ground Truth ---
    plt.subplot(2, 1, 1)
    # Plot Original
    plt.step(x, original_spectrum, color='black', alpha=0.3, label='Original', linewidth=1.5)
    
    # Plot GT Components
    colors = ['#e41a1c', '#377eb8', '#4daf4a', '#984ea3', '#ff7f00', '#ffff33']
    
    gt_sum = np.zeros_like(x)
    for i, comp in enumerate(gt_components):
        plt.plot(x, comp, color=colors[i % len(colors)], linestyle='--', 
                 linewidth=1.5, label=f'GT Comp {i+1}')
        gt_sum += comp

    # Plot GT Sum
    if len(gt_components) > 0:
        plt.plot(x, gt_sum, color='blue', linestyle=':', linewidth=2.0, alpha=0.6, label='GT Sum')
        
    plt.title("Ground Truth")
    plt.legend(loc='upper right', fontsize='small', framealpha=0.8)
    plt.xticks([]) # Hide x labels for top plot
    plt.ylabel('Intensity')
    plt.grid(True, alpha=0.2)
    
    # --- Row 2: Prediction ---
    plt.subplot(2, 1, 2)
    # Plot Original
    plt.step(x, original_spectrum, color='black', alpha=0.3, label='Original', linewidth=1.5)
    
    # Plot Pred Components
    for i, comp in enumerate(pred_components):
        plt.plot(x, comp, color=colors[i % len(colors)], linestyle='-', 
                 linewidth=1.5, alpha=0.7, label=f'Pred Comp {i+1}')
        
    # Plot Reconstruction
    plt.plot(x, reconstructed_pred, color='black', linestyle=':', 
             linewidth=2.0, label='Pred Recon')
             
    # Plot Residuals
    residuals = original_spectrum - reconstructed_pred
    offset = -0.1  # Shift down slightly to avoid overlap with 0 line
    plt.scatter(x, residuals + offset, color='gray', s=2, alpha=0.5, label='Residuals (Offset)')
    plt.axhline(y=offset, color='gray', linestyle='--', linewidth=0.5, alpha=0.5)
             
    title_str = "Prediction"
    # if chi2 is not None:
        # title_str += f" | Chi2: {chi2:.4f}"
    
    # Add text box with metrics
    text_str = ""
    if min_snr is not None:
        text_str += f"Min SNR: {min_snr:.2f}\n"
    if chi2 is not None:
        text_str += f"Chi2: {chi2:.4f}"
        
    if text_str:
        props = dict(boxstyle='round', facecolor='wheat', alpha=0.5)
        plt.text(0.02, 0.95, text_str.strip(), transform=plt.gca().transAxes, fontsize=10,
                 verticalalignment='top', bbox=props)
    plt.title(title_str)
    plt.legend(loc='upper right', fontsize='small', framealpha=0.8)
    plt.xlabel('Frequency Channel')
    plt.ylabel('Intensity')
    plt.grid(True, alpha=0.2)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved plot to {save_path}")

def run_visualization(
    model, 
    loader, 
    device, 
    batch_num=1, 
    sample_num=5, 
    save_dir="vis_results"
):
    model.eval()
    Path(save_dir).mkdir(exist_ok=True)
    
    samples_plotted = 0
    batches_checked = 0
    
    print(f"Visualizing {sample_num} samples from first {batch_num} batches...")
    
    with torch.no_grad():
        for batch_idx, batch in enumerate(loader):
            if batches_checked >= batch_num:
                break
                
            spectrum = batch["spectrum"].to(device)
            if spectrum.dim() == 2:
                spectrum = spectrum.unsqueeze(1)
            
            # Inference
            outputs = model(spectrum)
            pred_logits = outputs["pred_logits"]
            pred_params = outputs["pred_params"]
            
            # Unbind
            # prob = pred_logits.softmax(-1)
            # p_peak = prob[..., 1] # B, K
            p_peak = pred_logits.sigmoid().squeeze(-1) # B, K
            
            A_pred, mu_pred, sigma_pred = pred_params.unbind(dim=-1)
            
            # Process samples in this batch
            batch_size = spectrum.shape[0]
            
            indices = range(batch_size)
            
            for i in indices:
                if samples_plotted >= sample_num:
                    return
                
                # --- Prepare Data ---
                x = torch.linspace(0, 1, spectrum.shape[2], device=device)
                
                # 1. GT Components
                mask_gt = batch["mask"][i].bool().cpu().numpy()
                gt_A = batch["A"][i].cpu().numpy()[mask_gt]
                gt_mu = batch["mu"][i].cpu().numpy()[mask_gt]
                gt_sigma = batch["sigma"][i].cpu().numpy()[mask_gt]
                
                gt_comps = []
                for j in range(len(gt_A)):
                    comp = gt_A[j] * np.exp(-(x.cpu().numpy() - gt_mu[j])**2 / (2 * gt_sigma[j]**2 + 1e-12))
                    gt_comps.append(comp)
                
                # 2. Pred Components (p > 0.5)
                mask_pred = p_peak[i] > 0.5
                pred_A = A_pred[i][mask_pred].cpu().numpy()
                pred_mu = mu_pred[i][mask_pred].cpu().numpy()
                pred_sigma = sigma_pred[i][mask_pred].cpu().numpy()
                
                pred_comps = []
                for j in range(len(pred_A)):
                    comp = pred_A[j] * np.exp(-(x.cpu().numpy() - pred_mu[j])**2 / (2 * pred_sigma[j]**2 + 1e-12))
                    pred_comps.append(comp)
                    
                # 3. Pred Reconstruction
                # Use PyTorch for summation to be consistent
                if len(pred_comps) > 0:
                    recon = np.sum(pred_comps, axis=0)
                else:
                    recon = np.zeros_like(x.cpu().numpy())
                
                noise_std = batch["noise"][i].item() if "noise" in batch else 0.015
                min_snr = batch["min_snr"][i].item() if "min_snr" in batch else (np.min(gt_A) / noise_std if len(gt_A) > 0 else 0.0)

                # Calculate Chi2
                residuals = spectrum[i, 0].cpu().numpy() - recon
                chi2 = np.sum((residuals / noise_std)**2) / len(x) # Reduced Chi2 approx (dof ~ N)

                # Plot
                save_path = f"{save_dir}/vis_batch{batch_idx}_sample{i}.png"
                plot_sample_comparison(
                    original_spectrum=spectrum[i, 0].cpu().numpy(),
                    gt_components=gt_comps,
                    pred_components=pred_comps,
                    reconstructed_pred=recon,
                    save_path=save_path,
                    chi2=chi2,
                    min_snr=min_snr
                )
                
                samples_plotted += 1
                
            batches_checked += 1

if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser()
    parser.add_argument('--batch_num', type=int, default=1, help='Number of batches to check')
    parser.add_argument('--sample_num', type=int, default=5, help='Total number of samples to visualize')
    parser.add_argument('--checkpoint', type=str, default='checkpoints/best_model.pth', help='Path to checkpoint')
    parser.add_argument('--data', type=str, default='./sim_data/stage1_debug_onebatch.npz', help='Path to dataset')
    args = parser.parse_args()
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # Load Model
    if not Path(args.checkpoint).exists():
        print(f"Checkpoint {args.checkpoint} not found!")
        exit(1)
        
    model = load_model(args.checkpoint, k_max=12, device=device)

    
    # Load Data
    dataset = GaussianDataset(args.data)
    loader = DataLoader(dataset, batch_size=32, shuffle=True) # Shuffle to get random samples
    
    run_visualization(model, loader, device, args.batch_num, args.sample_num)
