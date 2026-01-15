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

def analyze_slot_distributions(model_path, data_path, save_dir="visualization_results/distribution"):
    os.makedirs(save_dir, exist_ok=True)
    
    print(f"Loading data from {data_path}...")
    dataset = GaussianDataset(data_path)
    # Use batch size for faster inference
    dataloader = DataLoader(dataset, batch_size=256, shuffle=False, num_workers=4)
    
    # Load Model
    # Consistent with previous script
    k_max = 12
    l_seq = 512
    print(f"Initializing model with K_max={k_max}...")
    model = GaussianDETR1D(K_max=k_max, max_len=l_seq)
    
    print(f"Loading checkpoint from {model_path}...")
    checkpoint = torch.load(model_path, map_location=device)
    state_dict = checkpoint['model_state_dict'] if 'model_state_dict' in checkpoint else checkpoint
    
    # Handle potential shape mismatch if K is different, but assume 12 is correct based on history
    try:
        model.load_state_dict(state_dict)
    except RuntimeError as e:
        print(f"Error loading state dict: {e}")
        print("Attempting strict=False load...")
        model.load_state_dict(state_dict, strict=False)

    model.to(device)
    model.eval()
    
    # Storage for mu values per slot
    slot_mus = {k: [] for k in range(k_max)}
    all_mus = []
    
    print("Running inference...")
    with torch.no_grad():
        for batch in tqdm(dataloader):
            spectrum = batch['spectrum'].to(device)
            
            # Ensure correct shape (B, C, L)
            if spectrum.dim() == 2:
                spectrum = spectrum.unsqueeze(1) # (B, L) -> (B, 1, L)
            
            # Forward Pass
            out = model(spectrum)
            
            # Get Predictions
            logits = out['pred_logits'] # (B, K, 1)
            params = out['pred_params'] # (B, K, 3)
            
            probs = logits.sigmoid().squeeze(-1).cpu().numpy() # (B, K)
            mus = params[:, :, 1].cpu().numpy() # (B, K)
            
            # Collect data
            for k in range(k_max):
                # Identify successful predictions for this slot in this batch
                success_mask = probs[:, k] > 0.8
                valid_mus = mus[success_mask, k]
                
                if len(valid_mus) > 0:
                    slot_mus[k].extend(valid_mus)
                    all_mus.extend(valid_mus)

    print("Plotting distributions...")
    
    # 1. Combined Plot (All slots overlay)
    plt.figure(figsize=(8, 5))
    sns.set_style("whitegrid")
    
    # Color palette
    palette = sns.color_palette("husl", k_max)
    
    active_slots = 0
    for k in range(k_max):
        data = np.array(slot_mus[k])
        count = len(data)
        if count > 10: # Only plot if we have enough data points for KDE
            active_slots += 1
            sns.kdeplot(data, label=f'Slot {k} (n={count})', 
                        color=palette[k], fill=True, alpha=0.1, linewidth=2)
        else:
            print(f"Slot {k} has too few samples ({count}), skipping KDE.")

    plt.xlim(0, 1)
    # plt.title(f'Density of Predicted Mu for Each Slot (Confidence > 0.8)\nTotal Samples: {len(dataset)}, Total Valid Preds: {len(all_mus)}')
    plt.xlabel('Normalized Position', fontsize=15)
    plt.ylabel('Density', fontsize=15)
    plt.legend(loc='upper left')
    plt.grid(False)
    plt.tight_layout()
    
    save_path = os.path.join(save_dir, "slots_mu_density_overlay.png")
    plt.savefig(save_path)
    print(f"Saved overlay plot to {save_path}")
    plt.close()

    # 2. Ridge Plot (Joyplot style) or Separate Subplots
    # Let's do separate subplots for clarity if there are many slots
    cols = 3
    rows = (k_max + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(15, 4 * rows), sharex=True)
    axes = axes.flatten()
    
    for k in range(k_max):
        ax = axes[k]
        data = np.array(slot_mus[k])
        count = len(data)
        
        if count > 5:
            sns.histplot(data, ax=ax, color=palette[k], kde=True, bins=50, stat="density", element="step")
            ax.set_title(f'Slot {k} (n={count})')
            ax.set_xlim(0, 1)
        else:
            ax.text(0.5, 0.5, f'n={count}\n(Too few)', ha='center', va='center')
            ax.set_title(f'Slot {k}')
            
    for i in range(k_max, len(axes)):
        axes[i].axis('off')
        
    plt.tight_layout()
    save_path_grid = os.path.join(save_dir, "slots_mu_histograms_grid.png")
    plt.savefig(save_path_grid)
    print(f"Saved grid plot to {save_path_grid}")
    plt.close()

    # 3. Boxplot to show ranges more compactly
    plt.figure(figsize=(12, 6))
    data_for_box = []
    labels_for_box = []
    for k in range(k_max):
        if len(slot_mus[k]) > 0:
            data_for_box.append(slot_mus[k])
            labels_for_box.append(f"Slot {k}")
        else:
            data_for_box.append([])
            labels_for_box.append(f"Slot {k}")
            
    # Use a list of arrays/lists for boxplot
    plt.boxplot(data_for_box, labels=labels_for_box, patch_artist=True)
    plt.title('Distribution Ranges of Predicted Mu by Slot')
    plt.xlabel('Slot Index')
    plt.ylabel('Normalized Position')
    # plt.grid(axis='y', linestyle='--', alpha=0.7)
    
    save_path_box = os.path.join(save_dir, "slots_mu_boxplot.png")
    plt.savefig(save_path_box)
    print(f"Saved boxplot to {save_path_box}")
    plt.close()

if __name__ == "__main__":
    model_path = "/home/maixf/code/astro_dl/gaussian_decomp/checkpoints/last_model.pth"
    # model_path = "/home/maixf/code/astro_dl/gaussian_decomp/checkpoints/model_epoch_150.pth"
    # model_path = "/home/maixf/code/astro_dl/gaussian_decomp/checkpoints/model_epoch_300.pth"
    # model_path = "/home/maixf/code/astro_dl/gaussian_decomp/checkpoints/model_epoch_450.pth"
    data_path = "/home/maixf/code/astro_dl/gaussian_decomp/sim_data/stage2_test_5k_blending.npz"
    # data_path = "/home/maixf/code/astro_dl/gaussian_decomp/sim_data/stage1_test_k9.npz"
    
    analyze_slot_distributions(model_path, data_path)
