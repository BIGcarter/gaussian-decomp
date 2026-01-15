
import torch
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from tqdm import tqdm
from sklearn.manifold import TSNE
from sklearn.decomposition import PCA
import os
import sys
from matplotlib.lines import Line2D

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

def analyze_feature_evolution(max_samples=2000):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    model, dataset = load_model_and_data(device)
    
    # Hooks to capture output
    features = {'cnn': [], 'encoder': []}
    
    def get_cnn_hook():
        def hook(model, input, output):
            # output shape: (B, C, L) -> Global Average Pooling -> (B, C)
            # output is likely (B, 128, L/4)
            pooled = output.mean(dim=2) 
            features['cnn'].append(pooled.detach().cpu())
        return hook

    def get_encoder_hook():
        def hook(model, input, output):
            # output shape: (L, B, C) -> (B, C, L) -> Global Average Pooling -> (B, C)
            # output is (L, B, 128)
            # Permute to (B, 128, L) then mean
            pooled = output.permute(1, 2, 0).mean(dim=2)
            features['encoder'].append(pooled.detach().cpu())
        return hook
    
    # Register hooks
    # CNN: model.stage3 is the last part of backbone
    handle_cnn = model.stage3.register_forward_hook(get_cnn_hook())
    # Encoder: model.transformer.encoder is the encoder module
    handle_encoder = model.transformer.encoder.register_forward_hook(get_encoder_hook())
    
    # Metadata storage
    meta_k = []
    
    print(f"Collecting features from {max_samples} samples...")
    with torch.no_grad():
        for i in tqdm(range(min(len(dataset), max_samples))):
            item = dataset[i]
            spectrum_t = item['spectrum'].to(device)
            if spectrum_t.dim() == 1:
                spectrum_t = spectrum_t.unsqueeze(0).unsqueeze(0)
            
            # Metadata (Ground Truth)
            # K
            k_val = item['K'].item()
            meta_k.append(k_val)
            
            # Forward
            model(spectrum_t)
            
    handle_cnn.remove()
    handle_encoder.remove()
    
    # Process Data
    cnn_feats = torch.cat(features['cnn'], dim=0).numpy()
    enc_feats = torch.cat(features['encoder'], dim=0).numpy()
    
    meta_k = np.array(meta_k)
    
    print(f"CNN Features: {cnn_feats.shape}")
    print(f"Encoder Features: {enc_feats.shape}")
    
    # Dimensionality Reduction (PCA init for t-SNE)
    def compute_embedding(X):
        print("Running PCA...")
        pca = PCA(n_components=min(50, X.shape[1]))
        X_pca = pca.fit_transform(X)
        print("Running t-SNE...")
        tsne = TSNE(n_components=2, perplexity=30, init='pca', learning_rate='auto', random_state=42)
        return tsne.fit_transform(X_pca)
    
    print("Processing CNN features...")
    emb_cnn = compute_embedding(cnn_feats)
    
    print("Processing Encoder features...")
    emb_enc = compute_embedding(enc_feats)
    
    # Visualization
    save_dir = "visualization_results/feature_evolution"
    os.makedirs(save_dir, exist_ok=True)
    
    # 1 Row, 2 Columns (CNN vs Encoder)
    fig, axes = plt.subplots(1, 2, figsize=(20, 9))
    
    # Plot settings
    point_size = 15
    alpha = 0.7
    
    # Define distinct colors for K
    unique_k = np.sort(np.unique(meta_k))
    # Use tab10 for distinct colors
    cmap = plt.get_cmap('tab10')
    k_colors = {k: cmap(i % 10) for i, k in enumerate(unique_k)}
    
    # Map each sample to a color
    sample_colors = [k_colors[k] for k in meta_k]
    
    # --- Plot 1: CNN Backbone ---
    axes[0].scatter(emb_cnn[:, 0], emb_cnn[:, 1], c=sample_colors, s=point_size, alpha=alpha)
    axes[0].set_title("CNN Backbone Output (Perceptual Features)", fontsize=14)
    axes[0].set_xlabel("t-SNE Dim 1")
    axes[0].set_ylabel("t-SNE Dim 2")
    
    # --- Plot 2: Transformer Encoder ---
    axes[1].scatter(emb_enc[:, 0], emb_enc[:, 1], c=sample_colors, s=point_size, alpha=alpha)
    axes[1].set_title("Transformer Encoder Output (Semantic Features)", fontsize=14)
    axes[1].set_xlabel("t-SNE Dim 1")
    axes[1].set_ylabel("t-SNE Dim 2")
    
    # Add a shared legend
    legend_elements = [Line2D([0], [0], marker='o', color='w', label=f'K={k}',
                              markerfacecolor=k_colors[k], markersize=10) for k in unique_k]
    
    # Place legend outside or inside? Inside is cleaner if there's space, but outside is safer.
    # Let's put it on the upper right of the figure
    fig.legend(handles=legend_elements, title="Component Count (K)", loc='upper center', 
               bbox_to_anchor=(0.5, 1.05), ncol=len(unique_k), fontsize=12, title_fontsize=12)
    
    plt.tight_layout()
    save_path = os.path.join(save_dir, "cnn_vs_transformer_evolution_clean.png")
    plt.savefig(save_path, bbox_inches='tight')
    print(f"Comparison plot saved to {save_path}")

if __name__ == "__main__":
    analyze_feature_evolution()
