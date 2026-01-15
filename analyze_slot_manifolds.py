import torch
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from tqdm import tqdm
from sklearn.manifold import TSNE
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
import os
import sys

# Add current directory to path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from model import GaussianDETR1D
from utils import GaussianDataset

def load_model_and_data(device, k_max=12):
    script_dir = os.path.dirname(os.path.abspath(__file__))
    checkpoint_path = os.path.join(script_dir, "checkpoints/last_model.pth")
    data_path = os.path.join(script_dir, "sim_data/stage2_test_5k_blending.npz")
    
    print(f"Loading model from {checkpoint_path}...")
    model = GaussianDETR1D(K_max=k_max).to(device)
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    
    print(f"Loading data from {data_path}...")
    dataset = GaussianDataset(data_path)
    return model, dataset

def analyze_slot_manifolds(max_samples=2000, threshold=0.8, target_slot=4):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    model, dataset = load_model_and_data(device)
    
    # Hook to capture output
    captured_output = {}
    def get_output_hook():
        def hook(model, input, output):
            captured_output['out'] = output.detach().cpu()
        return hook
        
    handle = model.transformer.decoder.register_forward_hook(get_output_hook())
    
    # Storage
    # We will focus heavily on the target slot (e.g., Slot 4) but collect all for context
    target_data = {'features': [], 'mu': [], 'sigma': [], 'amp': [], 'context_mask': []}
    
    print(f"Collecting features from {max_samples} samples...")
    with torch.no_grad():
        for i in tqdm(range(min(len(dataset), max_samples))):
            item = dataset[i]
            spectrum_t = item['spectrum'].to(device)
            if spectrum_t.dim() == 1:
                spectrum_t = spectrum_t.unsqueeze(0).unsqueeze(0)
            
            # Forward
            outputs = model(spectrum_t)
            
            # Get Features
            feat = captured_output['out'] 
            
            # Shape normalization (same as before)
            if feat.dim() == 4:
                 feat = feat.squeeze(0).squeeze(1)
            elif feat.dim() == 3:
                  if feat.shape[0] == model.K_max:
                       feat = feat.squeeze(1)
                  elif feat.shape[1] == model.K_max:
                       feat = feat.squeeze(0)
            
            if feat.dim() != 2 or feat.shape[0] != model.K_max:
                 if feat.numel() == model.K_max * 128:
                     feat = feat.reshape(model.K_max, 128)
                 else:
                     continue
            
            feat = feat.numpy()
            
            # Get Predictions
            probs = outputs['pred_logits'].sigmoid().cpu().numpy().flatten()
            params = outputs['pred_params'].cpu().numpy().flatten().reshape(-1, 3)
            
            # Check if Target Slot is Active
            if probs[target_slot] > threshold:
                target_data['features'].append(feat[target_slot])
                target_data['amp'].append(params[target_slot, 0])
                target_data['mu'].append(params[target_slot, 1])
                target_data['sigma'].append(params[target_slot, 2])
                
                # Context: Which OTHER slots are active?
                # Store boolean mask of other active slots
                active_mask = probs > threshold
                target_data['context_mask'].append(active_mask)

    handle.remove()
    
    # --- Analysis for Target Slot ---
    save_dir = "visualization_results/slot_manifolds_detailed"
    os.makedirs(save_dir, exist_ok=True)
    
    X = np.array(target_data['features'])
    mus = np.array(target_data['mu'])
    sigmas = np.array(target_data['sigma'])
    context = np.array(target_data['context_mask']) # (N, K)
    
    n_samples = len(X)
    print(f"Target Slot {target_slot} has {n_samples} active samples.")
    
    if n_samples < 50:
        print("Not enough samples for clustering analysis.")
        return

    # 1. Dimensionality Reduction (PCA -> t-SNE)
    # Use PCA init for better global structure preservation
    pca = PCA(n_components=min(50, X.shape[1]))
    X_pca = pca.fit_transform(X)
    
    tsne = TSNE(n_components=2, perplexity=min(50, n_samples/10), init='pca', learning_rate='auto', random_state=42)
    embedding = tsne.fit_transform(X_pca)
    
    # 2. K-Means Clustering to identify Manifolds
    # Assume 2 manifolds based on user observation
    n_clusters = 2
    kmeans = KMeans(n_clusters=n_clusters, random_state=42)
    labels = kmeans.fit_predict(X) # Cluster on high-dim features, not t-SNE
    
    # 3. Visualization
    fig = plt.figure(figsize=(18, 10))
    gs = fig.add_gridspec(2, 4)
    
    # A. t-SNE colored by Cluster
    ax_tsne = fig.add_subplot(gs[0, 0:2])
    scatter = ax_tsne.scatter(embedding[:, 0], embedding[:, 1], c=labels, cmap='coolwarm', alpha=0.7)
    ax_tsne.set_title(f"Slot {target_slot} Manifolds (t-SNE)\nColored by K-Means Cluster")
    # Add centroids text if possible? No, centroids are high-dim.
    
    # B. Physical Meaning: Mu Distribution per Cluster
    ax_mu = fig.add_subplot(gs[0, 2])
    for c in range(n_clusters):
        sns.kdeplot(mus[labels==c], ax=ax_mu, fill=True, label=f'Cluster {c}', alpha=0.3)
    ax_mu.set_title("Position (Mu) Distribution")
    ax_mu.set_xlabel("Mu")
    ax_mu.legend()
    
    # C. Physical Meaning: Sigma Distribution per Cluster
    ax_sigma = fig.add_subplot(gs[0, 3])
    for c in range(n_clusters):
        sns.kdeplot(sigmas[labels==c], ax=ax_sigma, fill=True, label=f'Cluster {c}', alpha=0.3)
    ax_sigma.set_title("Width (Sigma) Distribution")
    ax_sigma.set_xlabel("Sigma")
    ax_sigma.legend()
    
    # D. Context Analysis: Co-occurrence Difference
    # Which slots appear with Cluster 0 vs Cluster 1?
    ax_context = fig.add_subplot(gs[1, :])
    
    context_freq = []
    for c in range(n_clusters):
        # Mean activation of other slots when this cluster is active
        # context shape (N_c, K)
        c_context = context[labels==c]
        freq = c_context.mean(axis=0) # (K,)
        context_freq.append(freq)
        
    context_freq = np.array(context_freq) # (2, K)
    
    # Identify the most distinguishing neighbors
    # We want slots where abs(freq[0] - freq[1]) is large
    diff = np.abs(context_freq[0] - context_freq[1])
    # Ignore the target slot itself (diff will be 0 anyway as it's always active)
    diff[target_slot] = 0
    top_diff_indices = np.argsort(diff)[-2:][::-1] # Top 2 distinguishing slots
    print(f"Top distinguishing neighbors: Slot {top_diff_indices[0]} and Slot {top_diff_indices[1]}")

    # Plot difference
    x = np.arange(model.K_max)
    width = 0.35
    ax_context.bar(x - width/2, context_freq[0], width, label='Cluster 0 Context', alpha=0.7, color='blue')
    ax_context.bar(x + width/2, context_freq[1], width, label='Cluster 1 Context', alpha=0.7, color='red')
    
    ax_context.set_title(f"Context Awareness: Active Neighbors for each Manifold")
    ax_context.set_xlabel("Other Slot IDs")
    ax_context.set_ylabel("Activation Frequency")
    ax_context.set_xticks(x)
    ax_context.legend()
    ax_context.grid(axis='y', alpha=0.3)
    
    # Highlight the Target Slot itself
    ax_context.axvline(target_slot, color='black', linestyle='--', alpha=0.5)
    
    # Highlight the distinguishing neighbors
    for idx in top_diff_indices:
        ax_context.get_xticklabels()[idx].set_color('red')
        ax_context.get_xticklabels()[idx].set_fontweight('bold')

    plt.tight_layout()
    save_path = f"{save_dir}/slot_{target_slot}_manifold_analysis.png"
    plt.savefig(save_path)
    print(f"Saved detailed analysis to {save_path}")

    # --- Extra Plot: Color t-SNE by Neighbor Activation ---
    # To prove continuity driven by neighbors
    if len(top_diff_indices) >= 1:
        fig_neighbor = plt.figure(figsize=(12, 5))
        
        # We need to fetch the actual activation values (probs) for these neighbors
        # But we only stored binary context_mask. 
        # For a quick visualization, binary mask is okay (0 or 1), 
        # but gradient would be better.
        # Since we didn't store raw probs of neighbors, we'll use the binary mask from context.
        # context shape: (N, K)
        
        for i, neighbor_idx in enumerate(top_diff_indices):
            ax = fig_neighbor.add_subplot(1, 2, i+1)
            neighbor_act = context[:, neighbor_idx].astype(float)
            
            # Add some jitter to binary values for better visualization if points overlap?
            # Or just color: active=Red, inactive=Grey
            
            # Better: scatter with color map
            sc = ax.scatter(embedding[:, 0], embedding[:, 1], c=neighbor_act, cmap='coolwarm', alpha=0.6, s=15)
            ax.set_title(f"Colored by Neighbor Slot {neighbor_idx} Active")
            plt.colorbar(sc, ax=ax, ticks=[0, 1], label='Active?')
            
        plt.suptitle(f"Slot {target_slot} Manifold Continuity: Driven by Neighbors?")
        plt.tight_layout()
        plt.savefig(f"{save_dir}/slot_{target_slot}_neighbor_gradient.png")
        print(f"Saved neighbor gradient plot.")

if __name__ == "__main__":
    analyze_slot_manifolds(target_slot=4)
