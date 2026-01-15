import torch
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from model import GaussianDETR1D
from utils import GaussianDataset
from torch.utils.data import DataLoader
import os
from tqdm import tqdm

# Set device
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

def analyze_sigma_amp(model_path, data_path, save_dir="visualization_results/sigma_amp", threshold=0.8):
    os.makedirs(save_dir, exist_ok=True)
    
    print(f"Loading data from {data_path}...")
    dataset = GaussianDataset(data_path)
    dataloader = DataLoader(dataset, batch_size=256, shuffle=False, num_workers=4)
    
    # Load Model
    k_max = 12
    l_seq = 512
    print(f"Initializing model with K_max={k_max}...")
    model = GaussianDETR1D(K_max=k_max, max_len=l_seq)
    
    print(f"Loading checkpoint from {model_path}...")
    checkpoint = torch.load(model_path, map_location=device)
    state_dict = checkpoint['model_state_dict'] if 'model_state_dict' in checkpoint else checkpoint
    
    try:
        model.load_state_dict(state_dict)
    except RuntimeError as e:
        print(f"Error loading state dict: {e}")
        model.load_state_dict(state_dict, strict=False)

    model.to(device)
    model.eval()
    
    # Storage for (Sigma, Amp) values per slot
    # Structure: slot_idx -> {'sigma': [], 'amp': []}
    slot_data = {k: {'sigma': [], 'amp': []} for k in range(k_max)}
    
    print(f"Running inference with threshold {threshold}...")
    with torch.no_grad():
        for batch in tqdm(dataloader):
            spectrum = batch['spectrum'].to(device)
            if spectrum.dim() == 2:
                spectrum = spectrum.unsqueeze(1)
            
            out = model(spectrum)
            logits = out['pred_logits'] # (B, K, 1)
            params = out['pred_params'] # (B, K, 3) -> (A, mu, sigma)
            
            probs = logits.sigmoid().squeeze(-1).cpu().numpy() # (B, K)
            params_np = params.cpu().numpy() # (B, K, 3)
            
            # Extract A and Sigma
            # A is index 0, Sigma is index 2
            A = params_np[..., 0]
            sigma = params_np[..., 2]
            
            for k in range(k_max):
                # Filter by threshold
                mask = probs[:, k] > threshold
                
                if np.any(mask):
                    valid_A = A[mask, k]
                    valid_sigma = sigma[mask, k]
                    
                    slot_data[k]['amp'].extend(valid_A)
                    slot_data[k]['sigma'].extend(valid_sigma)

    print("Plotting Sigma-Amplitude distributions...")
    
    # 1. Grid Scatter Plot
    cols = 4
    rows = (k_max + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(4 * cols, 4 * rows))
    axes = axes.flatten()
    
    # Global limits for better comparison
    all_sigmas = []
    all_amps = []
    for k in range(k_max):
        all_sigmas.extend(slot_data[k]['sigma'])
        all_amps.extend(slot_data[k]['amp'])
    
    if len(all_sigmas) > 0:
        max_sigma = np.percentile(all_sigmas, 99) * 1.1
        max_amp = np.percentile(all_amps, 99) * 1.1
        min_sigma = 0
        min_amp = 0
    else:
        max_sigma = 1.0
        max_amp = 1.0
    
    for k in range(k_max):
        ax = axes[k]
        sigmas = np.array(slot_data[k]['sigma'])
        amps = np.array(slot_data[k]['amp'])
        count = len(sigmas)
        
        if count > 0:
            # Scatter plot
            sns.scatterplot(x=sigmas, y=amps, ax=ax, alpha=0.3, s=15, color='blue', edgecolor=None)
            
            # Optional: Add KDE contours if enough points
            if count > 20:
                try:
                    sns.kdeplot(x=sigmas, y=amps, ax=ax, levels=5, color='black', alpha=0.5, linewidths=1)
                except:
                    pass
            
            ax.set_title(f'Slot {k} (n={count})')
            ax.set_xlabel('Sigma (Width)')
            ax.set_ylabel('Amplitude (Height)')
            ax.set_xlim(0, max_sigma)
            ax.set_ylim(0, max_amp)
            ax.grid(True, linestyle='--', alpha=0.5)
        else:
            ax.text(0.5, 0.5, f'No samples > {threshold}', ha='center', va='center')
            ax.set_title(f'Slot {k}')
            
    for i in range(k_max, len(axes)):
        axes[i].axis('off')
        
    plt.tight_layout()
    save_path = os.path.join(save_dir, f"sigma_amp_scatter_thresh{threshold}.png")
    plt.savefig(save_path)
    print(f"Saved scatter plot to {save_path}")
    plt.close()
    
    # 2. Combined Plot (Color-coded)
    plt.figure(figsize=(12, 10))
    palette = sns.color_palette("tab20", k_max)
    
    has_data = False
    for k in range(k_max):
        sigmas = np.array(slot_data[k]['sigma'])
        amps = np.array(slot_data[k]['amp'])
        if len(sigmas) > 10: # Only plot slots with enough data
            has_data = True
            plt.scatter(sigmas, amps, label=f'Slot {k}', alpha=0.4, s=20, color=palette[k])
            
    if has_data:
        plt.xlabel('Sigma (Width)')
        plt.ylabel('Amplitude (Height)')
        plt.title(f'Sigma vs Amplitude by Slot (Threshold > {threshold})')
        plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        save_path_combined = os.path.join(save_dir, f"sigma_amp_overlay_thresh{threshold}.png")
        plt.savefig(save_path_combined)
        print(f"Saved overlay plot to {save_path_combined}")
    plt.close()

if __name__ == "__main__":
    model_path = "/home/maixf/code/astro_dl/gaussian_decomp/checkpoints/last_model.pth"
    data_path = "/home/maixf/code/astro_dl/gaussian_decomp/sim_data/stage2_test_5k_blending.npz"
    
    analyze_sigma_amp(model_path, data_path, threshold=0.8)
