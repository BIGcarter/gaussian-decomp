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

def analyze_slot_correlations(model_path, data_path, save_dir="visualization_results/correlation"):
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
    
    # Initialize Co-occurrence Matrix
    # We will accumulate (B, K, K)
    co_occurrence_counts = torch.zeros((k_max, k_max), dtype=torch.float32, device=device)
    total_samples = 0
    
    # For Pearson Correlation, we need sums, sums of squares, and sums of products
    # E[XY] - E[X]E[Y] / ...
    # Let's collect all binary states to CPU for easier Pearson calculation using numpy/pandas or manual
    # Actually, accumulating sufficient stats is better for memory if dataset is huge, but 5k is small.
    # Let's just collect all activations.
    all_activations = [] # List of (B, K) boolean tensors
    
    print("Running inference...")
    with torch.no_grad():
        for batch in tqdm(dataloader):
            spectrum = batch['spectrum'].to(device)
            if spectrum.dim() == 2:
                spectrum = spectrum.unsqueeze(1)
            
            out = model(spectrum)
            logits = out['pred_logits'] # (B, K, 1)
            probs = logits.sigmoid().squeeze(-1) # (B, K)
            
            # Binary activation mask (> 0.5)
            active_mask = (probs > 0.8).float() # (B, K)
            
            # Update co-occurrence counts
            # (B, K, 1) * (B, 1, K) -> (B, K, K) -> sum dim 0 -> (K, K)
            batch_co_occurrence = torch.bmm(active_mask.unsqueeze(2), active_mask.unsqueeze(1)).sum(dim=0)
            co_occurrence_counts += batch_co_occurrence
            
            all_activations.append(active_mask.cpu())
            total_samples += spectrum.size(0)

    # Convert to numpy
    co_matrix = co_occurrence_counts.cpu().numpy() # (K, K)
    all_activations = torch.cat(all_activations, dim=0).numpy() # (N, K)
    
    # --- Plot 1: Raw Co-occurrence Counts ---
    plt.figure(figsize=(10, 8))
    sns.heatmap(co_matrix, annot=True, fmt='.0f', cmap='Blues', square=True)
    plt.title('Slot Co-occurrence Counts (Number of times both active)')
    plt.xlabel('Slot Index')
    plt.ylabel('Slot Index')
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, "co_occurrence_counts.png"))
    plt.close()
    
    # --- Plot 2: Conditional Probability P(Col | Row) ---
    # P(S_j | S_i) = Count(S_i and S_j) / Count(S_i)
    # Diagonal elements co_matrix[i, i] are the total counts for Slot i
    slot_counts = np.diag(co_matrix)
    
    # Avoid division by zero
    slot_counts_safe = slot_counts.copy()
    slot_counts_safe[slot_counts_safe == 0] = 1 
    
    # Divide each row i by count of i
    cond_prob_matrix = co_matrix / slot_counts_safe[:, None]
    
    plt.figure(figsize=(10, 8))
    sns.heatmap(cond_prob_matrix, annot=True, fmt='.2f', cmap='YlGnBu', square=True, vmin=0, vmax=1)
    plt.title('Conditional Probability P(Col Active | Row Active)\nRow: Condition, Col: Target')
    plt.xlabel('Target Slot (j)')
    plt.ylabel('Condition Slot (i)')
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, "conditional_probability.png"))
    plt.close()
    
    # --- Plot 3: Pearson Correlation Coefficient ---
    # Using numpy corrcoef
    # Handle constant columns (all zeros) which produce NaN in correlation
    # We will replace NaNs with 0 for visualization
    corr_matrix = np.corrcoef(all_activations, rowvar=False)
    corr_matrix = np.nan_to_num(corr_matrix) 
    
    plt.figure(figsize=(10, 8))
    # Use a diverging colormap centered at 0
    sns.heatmap(corr_matrix, annot=True, fmt='.2f', cmap='coolwarm', center=0, square=True, vmin=-1, vmax=1)
    plt.title('Pearson Correlation Coefficient between Slots')
    plt.xlabel('Slot Index')
    plt.ylabel('Slot Index')
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, "slot_correlation.png"))
    plt.close()

    print(f"Analysis complete. Results saved to {save_dir}")
    print("\nSlot Activation Counts:")
    for k in range(k_max):
        print(f"Slot {k}: {int(slot_counts[k])}")

if __name__ == "__main__":
    model_path = "/home/maixf/code/astro_dl/gaussian_decomp/checkpoints/last_model.pth"
    data_path = "/home/maixf/code/astro_dl/gaussian_decomp/sim_data/stage2_test_5k_blending.npz"
    
    analyze_slot_correlations(model_path, data_path)
