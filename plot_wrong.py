
import torch
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import argparse
import sys
import os
from pathlib import Path
from torch.utils.data import DataLoader
from tqdm import tqdm

# Add parent directory to path if running from subdir
current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(current_dir)
sys.path.append(parent_dir)

from gaussian_decomp.model import GaussianDETR1D
from gaussian_decomp.utils import GaussianDataset, gaussian_profile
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
    
    # Print model parameters and memory usage
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Total parameters: {total_params:,}")
    print(f"Trainable parameters: {trainable_params:,}")
    
    print(f"Model loaded from {checkpoint_path}")
    print(f"Trained epoch: {checkpoint.get('epoch', 'unknown')}")
    
    return model


def get_args():
    parser = argparse.ArgumentParser(description="Plot samples with incorrect component count predictions")
    parser.add_argument("--checkpoint", type=str, default="checkpoints/best_model.pth", help="Path to model checkpoint")
    parser.add_argument("--data", type=str, default="sim_data/stage2_test_5k_blending.npz", help="Path to test data")
    parser.add_argument("--output", type=str, default="inference_results/wrong_predictions.pdf", help="Output PDF path")
    parser.add_argument("--threshold", type=float, default=0.8, help="Confidence threshold for detection")
    parser.add_argument("--max_samples", type=int, default=1000, help="Maximum number of wrong samples to plot")
    parser.add_argument("--k_max", type=int, default=12, help="K_max for model initialization")
    return parser.parse_args()

def plot_wrong_samples(model, dataset, output_path, threshold=0.5, max_samples=100, device='cpu'):
    dataloader = DataLoader(dataset, batch_size=1, shuffle=False)
    
    print(f"Saving plots to {output_path}...")
    
    # Create directory if it doesn't exist
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    
    count = 0
    
    with PdfPages(output_path) as pdf:
        for i, batch in enumerate(tqdm(dataloader, desc="Scanning for errors")):
            if count >= max_samples:
                break
                
            spectrum = batch["spectrum"].to(device) # (1, 1, L)
            if spectrum.dim() == 2:
                spectrum = spectrum.unsqueeze(1)
            
            gt_K = batch["K"].item()
            
            # GT Params
            gt_A = batch["A"][0]
            gt_mu = batch["mu"][0]
            gt_sigma = batch["sigma"][0]
            gt_mask = batch["mask"][0]
            
            # Inference
            with torch.no_grad():
                output = model(spectrum)
                
            logits = output["pred_logits"][0] # (K_max, 1)
            params = output["pred_params"][0] # (K_max, 3)
            
            prob = torch.sigmoid(logits).squeeze(-1) # (K_max,)
            mask_pred = prob > threshold
            
            pred_K = mask_pred.sum().item()
            
            # Calculate Chi2
            spectrum_np = spectrum[0, 0].cpu().numpy()
            L = len(spectrum_np)
            x = np.linspace(0, 1, L)
            
            pred_A = params[mask_pred, 0].cpu().numpy()
            pred_mu = params[mask_pred, 1].cpu().numpy()
            pred_sigma = params[mask_pred, 2].cpu().numpy()
            
            pred_sum = np.zeros_like(x)
            for j in range(len(pred_A)):
                comp = gaussian_profile(x, pred_A[j], pred_mu[j], pred_sigma[j])
                pred_sum += comp
            
            noise_std = batch["noise"].item() if "noise" in batch else 0.015
            residuals = spectrum_np - pred_sum
            chi2 = np.sum((residuals / noise_std)**2) / L
            
            # Check if count matches
            if pred_K != gt_K and chi2 > 1.5:
                count += 1
                
                # Prepare data for plotting
                # spectrum_np already defined
                # L already defined
                # x already defined
                
                # GT Components
                gt_A = gt_A[gt_mask].cpu().numpy()
                gt_mu = gt_mu[gt_mask].cpu().numpy()
                gt_sigma = gt_sigma[gt_mask].cpu().numpy()
                
                # Pred Components
                # pred_A, pred_mu, pred_sigma already defined
                pred_prob = prob[mask_pred].cpu().numpy()
                
                # Plot
                fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 10), sharex=True, sharey=True)
                
                # --- Top Subplot: Ground Truth ---
                # Plot Input Spectrum (Noisy Data)
                ax1.step(x, spectrum_np, where='mid', color='black', alpha=0.3, label='Input Spectrum (Noisy)')
                
                # Plot GT Components
                gt_sum = np.zeros_like(x)
                for j in range(len(gt_A)):
                    comp = gaussian_profile(x, gt_A[j], gt_mu[j], gt_sigma[j])
                    gt_sum += comp
                    ax1.plot(x, comp, 'g--', linewidth=1, alpha=0.6)
                
                # Plot GT Sum
                ax1.plot(x, gt_sum, 'g:', linewidth=2, alpha=0.9, label=f'GT Sum (K={gt_K})')
                
                ax1.set_title(f"Sample {i}: Ground Truth (K={gt_K})")
                ax1.set_ylabel("Intensity")
                ax1.legend(loc='upper right')
                ax1.grid(True, alpha=0.3)

                # --- Bottom Subplot: Prediction ---
                # Plot Input Spectrum (Noisy Data)
                ax2.step(x, spectrum_np, where='mid', color='black', alpha=0.3, label='Input Spectrum (Noisy)')
                
                # Plot Pred Components
                pred_sum = np.zeros_like(x)
                for j in range(len(pred_A)):
                    comp = gaussian_profile(x, pred_A[j], pred_mu[j], pred_sigma[j])
                    pred_sum += comp
                    line, = ax2.plot(x, comp, 'r--', linewidth=1, alpha=0.6)
                    
                    # Annotate Score
                    # Find peak position index
                    peak_idx = int(pred_mu[j] * (L - 1))
                    peak_idx = max(0, min(L-1, peak_idx))
                    peak_val = pred_A[j]
                    score = pred_prob[j]
                    
                    ax2.annotate(f'{score:.2f}', 
                                 xy=(pred_mu[j], peak_val), 
                                 xytext=(0, 5), textcoords='offset points',
                                 ha='center', va='bottom', fontsize=8, color='red')
                
                # Plot Pred Sum
                ax2.plot(x, pred_sum, 'r:', linewidth=2, alpha=0.9, label=f'Pred Sum (K={pred_K})')
                
                ax2.set_title(f"Sample {i}: Prediction (K={pred_K}, Threshold={threshold}) | Chi2={chi2:.2f}")
                ax2.set_xlabel("Position")
                ax2.set_ylabel("Intensity")
                ax2.legend(loc='upper right')
                ax2.grid(True, alpha=0.3)
                
                plt.tight_layout()
                pdf.savefig(fig)
                plt.close(fig)

    print(f"Done. Found {count} wrong samples. Saved to {output_path}")

def main():
    args = get_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    print(f"Using device: {device}")
    
    dataset = GaussianDataset(args.data)
    data_k_max = dataset.k_max
    print(f"Dataset K_max: {data_k_max}")
    print(f"Model K_max: {args.k_max}")
    
    model = load_model(args.checkpoint, k_max=args.k_max, device=device)
    
    plot_wrong_samples(model, dataset, args.output, args.threshold, args.max_samples, device)

if __name__ == "__main__":
    main()
