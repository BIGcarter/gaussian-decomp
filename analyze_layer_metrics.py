
import sys
import os

# Add the current directory to sys.path to ensure modules can be imported
current_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.append(current_dir)

import torch
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from tqdm import tqdm
import torch.nn.functional as F

from model import GaussianDETR1D
from utils import GaussianDataset

def load_model_and_data(device):
    """Loads the model and a subset of data."""
    # Based on checkpoint error, K_max should be 12
    model = GaussianDETR1D(K_max=12).to(device)
    
    # Use paths relative to this script
    script_dir = os.path.dirname(os.path.abspath(__file__))
    checkpoint_path = os.path.join(script_dir, "checkpoints/last_model.pth")
    data_path = os.path.join(script_dir, "sim_data/stage2_test_5k_blending.npz")
    
    print(f"Loading checkpoint from {checkpoint_path}")
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    
    print(f"Loading data from {data_path}")
    dataset = GaussianDataset(data_path)
    return model, dataset

def analyze_metrics(model, dataset, device, max_samples=200):
    print(f"--- Analyzing Metrics (Samples={max_samples}) ---")
    
    script_dir = os.path.dirname(os.path.abspath(__file__))
    save_dir = os.path.join(script_dir, "visualization_results/metrics_analysis")
    os.makedirs(save_dir, exist_ok=True)
    
    # Hooks
    captured_layers = {}
    def get_layer_hook(layer_idx):
        def hook(model, input, output):
            captured_layers[layer_idx] = output.detach().cpu()
        return hook

    handles = []
    for i, layer in enumerate(model.transformer.decoder.layers):
        handles.append(layer.register_forward_hook(get_layer_hook(i)))
    
    layer_centroids = [] # (L, K, D)
    
    # 1. Collect Data and Compute Centroids per Layer
    # We accumulate sum and count to compute mean on the fly (or batch)
    # To be safe and simple, let's collect all features first (N, L, K, D)
    
    all_features = []
    
    with torch.no_grad():
        for i in tqdm(range(min(len(dataset), max_samples))):
            # Dataset returns a dictionary. We need 'spectrum'.
            # Note: Dataset returns tensors on CPU or GPU depending on implementation.
            # GaussianDataset returns CPU tensors by default.
            item = dataset[i]
            spectrum_t = item['spectrum'].to(device)
            if spectrum_t.dim() == 1:
                spectrum_t = spectrum_t.unsqueeze(0).unsqueeze(0)
            elif spectrum_t.dim() == 2:
                spectrum_t = spectrum_t.unsqueeze(0)
            
            model(spectrum_t)
            
            sample_layers = []
            for l in range(len(captured_layers)):
                feat = captured_layers[l] # (K, 1, D) or (1, K, D) depending on batch
                # The hook captures output of shape (L, N, E) or (N, L, E)?
                # TransformerDecoderLayer output is (L, N, E) if batch_first=False (default in torch < 1.10? No, check model)
                # Let's check the shape.
                # Assuming batch_first=True in model?
                # Actually, standard nn.TransformerDecoderLayer output is (T, N, E) usually.
                # Let's assume (1, K, D) or (K, 1, D).
                
                # We need to squeeze to (K, D)
                if feat.dim() == 3:
                     # Heuristic to find K (12) and D (128)
                     # If (1, 12, 128) -> squeeze(0)
                     # If (12, 1, 128) -> squeeze(1)
                     if feat.shape[0] == 1: feat = feat.squeeze(0)
                     elif feat.shape[1] == 1: feat = feat.squeeze(1)
                
                sample_layers.append(feat.numpy())
            
            all_features.append(np.array(sample_layers))
            
    for h in handles: h.remove()
    
    all_features = np.array(all_features) # (N, L, K, D)
    N, L, K, D = all_features.shape
    print(f"Feature Shape: {all_features.shape}")
    
    # Compute Centroids: Mean vector for each slot at each layer
    centroids = np.mean(all_features, axis=0) # (L, K, D)
    
    # --- Analysis 1: Self-Evolution (Cosine Similarity between Layer i and i+1) ---
    # How much does Slot k change from layer to layer?
    
    evolution_sims = np.zeros((K, L-1))
    
    for k in range(K):
        for l in range(L-1):
            v_curr = torch.tensor(centroids[l, k, :])
            v_next = torch.tensor(centroids[l+1, k, :])
            
            sim = F.cosine_similarity(v_curr.unsqueeze(0), v_next.unsqueeze(0)).item()
            evolution_sims[k, l] = sim
            
    plt.figure(figsize=(12, 6))
    x_labels = [f"L{i}->L{i+1}" for i in range(L-1)]
    palette = sns.color_palette("tab20", K)
    
    for k in range(K):
        plt.plot(x_labels, evolution_sims[k], 'o-', label=f'Slot {k}', color=palette[k])
        
    plt.title("Slot Stability: Cosine Similarity between Consecutive Layers")
    plt.ylabel("Cosine Similarity (Higher = Less Change)")
    plt.grid(True, alpha=0.3)
    plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    plt.tight_layout()
    plt.savefig(f"{save_dir}/metric_self_evolution.png")
    plt.close()
    
    # --- Analysis 2: Cross-Slot Correlation (Differentiation) ---
    # At each layer, how similar are the slots to EACH OTHER?
    # Ideally, they should start similar (maybe) and end up orthogonal (dissimilar).
    
    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    axes = axes.flatten()
    
    avg_correlations = []
    
    for l in range(min(L, 6)):
        # Centroids at layer l: (K, D)
        feats = torch.tensor(centroids[l])
        # Normalize for cosine similarity
        feats_norm = F.normalize(feats, p=2, dim=1)
        # Compute cosine similarity matrix: (K, K)
        sim_matrix = torch.mm(feats_norm, feats_norm.t()).numpy()
        
        # Mask diagonal for visualization statistics
        mask = np.eye(K, dtype=bool)
        off_diag_sim = sim_matrix[~mask]
        avg_correlations.append(np.mean(np.abs(off_diag_sim)))
        
        ax = axes[l]
        sns.heatmap(sim_matrix, ax=ax, cmap="coolwarm", vmin=-1, vmax=1, square=True, cbar=(l==0))
        ax.set_title(f"Layer {l} Slot Correlation\nAvg Off-Diag Sim: {np.mean(np.abs(off_diag_sim)):.3f}")
        if l == 0:
            ax.set_ylabel("Slot ID")
            ax.set_xlabel("Slot ID")
            
    plt.suptitle("Evolution of Slot Independence (Cross-Correlation Matrix)", fontsize=16)
    plt.tight_layout()
    plt.savefig(f"{save_dir}/metric_cross_correlation.png")
    plt.close()

    # --- Analysis 3: Summary of Differentiation ---
    plt.figure(figsize=(8, 5))
    plt.plot(range(L), avg_correlations, 's-', color='purple', linewidth=2)
    plt.title("Average Inter-Slot Similarity per Layer")
    plt.xlabel("Decoder Layer")
    plt.ylabel("Avg Abs Cosine Similarity")
    plt.grid(True, alpha=0.3)
    plt.savefig(f"{save_dir}/metric_differentiation_trend.png")
    plt.close()
    
    print(f"Saved metric plots to {save_dir}")

def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    model, dataset = load_model_and_data(device)
    analyze_metrics(model, dataset, device)

if __name__ == "__main__":
    main()
