
import torch
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from tqdm import tqdm
from sklearn.manifold import TSNE
from sklearn.decomposition import PCA
import pandas as pd
import os

from model import GaussianDETR1D
from utils import GaussianDataset

# Set device
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}")

def extract_features(model, dataset, device, max_samples=5000):
    model.eval()
    
    features_list = []
    metadata_list = []
    
    # Hook to capture decoder output
    captured_features = {}
    
    def get_features_hook(name):
        def hook(model, input, output):
            # output is the decoder output
            # Usually (L, B, D) or (B, L, D)
            # We will handle shape in the loop
            captured_features[name] = output.detach().cpu()
        return hook

    # Register hook on the transformer decoder
    # model.transformer.decoder is the module
    handle = model.transformer.decoder.register_forward_hook(get_features_hook('decoder_out'))
    
    print(f"Extracting features for {min(len(dataset), max_samples)} samples...")
    
    with torch.no_grad():
        for i in tqdm(range(min(len(dataset), max_samples))):
            item = dataset[i]
            spectrum_t = item['spectrum'].to(device).unsqueeze(0).unsqueeze(0) # 1, 1, C
            
            # Forward pass
            out = model(spectrum_t)
            
            # Get features
            # feat shape depends on transformer implementation
            # Based on model.py, hs = hs[0] is passed to heads.
            # The decoder returns 'output'. 
            # If batch_first=False (default), it is (K, B, D).
            # If batch_first=True, it is (B, K, D).
            feat = captured_features['decoder_out'] 
            
            # Check shape and permute if necessary to get (B, K, D)
            # We have B=1
            if feat.shape[1] == 1 and feat.shape[0] == model.K_max:
                # (K, B, D) -> (B, K, D)
                feat = feat.permute(1, 0, 2)
            elif feat.shape[0] == 1 and feat.shape[1] == model.K_max:
                # (B, K, D) - ok
                pass
            
            feat = feat.numpy() # (1, K, 128)
            
            # Get Slot Activations
            logits = out['pred_logits'] # (1, K, 1) or (1, K, 2)
            probs = logits.sigmoid().squeeze(-1).squeeze(0).cpu().numpy() # (K,)
            
            # Get Predicted Parameters (for coloring/analysis)
            params = out['pred_params'].squeeze(0).cpu().numpy() # (K, 3) -> A, mu, sigma
            
            # Find which slots are active (> 0.8)
            active_indices = np.where(probs > 0.8)[0]
            
            # K_sim is the number of true components
            k_true = int(item['mask_sim'].sum().item())
            
            for slot_idx in active_indices:
                # Extract feature vector for this slot
                slot_vec = feat[0, slot_idx, :] # (128,)
                
                features_list.append(slot_vec)
                metadata_list.append({
                    'sample_index': i,
                    'slot_id': slot_idx,
                    'K_sim': k_true,
                    'prob': probs[slot_idx],
                    'pred_A': params[slot_idx, 0],
                    'pred_mu': params[slot_idx, 1],
                    'pred_sigma': params[slot_idx, 2],
                })
            
    handle.remove()
    
    return np.array(features_list), pd.DataFrame(metadata_list)

def plot_slot_tsne(df_meta, ax, palette, title, color_col='slot_id'):
    """
    Plots t-SNE colored by a specific column.
    """
    if color_col == 'slot_id':
        sns.scatterplot(
            data=df_meta, x='tsne_1', y='tsne_2', 
            hue='slot_id', palette=palette, ax=ax, 
            s=15, alpha=0.6, legend='full'
        )
        ax.legend(bbox_to_anchor=(1.05, 1), loc='upper left', borderaxespad=0., title="Slot ID")
    elif color_col == 'pred_mu':
        sc = ax.scatter(
            df_meta['tsne_1'], df_meta['tsne_2'], 
            c=df_meta['pred_mu'], cmap='viridis', 
            s=15, alpha=0.6
        )
        plt.colorbar(sc, ax=ax, label='Predicted Mu')
    elif color_col == 'K_sim':
        sns.scatterplot(
            data=df_meta, x='tsne_1', y='tsne_2', 
            hue='K_sim', palette='viridis', ax=ax, 
            s=15, alpha=0.6, legend='full'
        )
        ax.legend(bbox_to_anchor=(1.05, 1), loc='upper left', borderaxespad=0., title="K_sim")

    ax.set_title(title)
    ax.set_xlabel('t-SNE 1')
    ax.set_ylabel('t-SNE 2')

def main():
    # 1. Load Data
    data_path = "/home/maixf/code/astro_dl/gaussian_decomp/sim_data/stage2_test_5k_blending.npz"
    print(f"Loading data from {data_path}")
    dataset = GaussianDataset(data_path)
    
    # 2. Load Model
    model_path = "/home/maixf/code/astro_dl/gaussian_decomp/checkpoints/last_model.pth"
    print(f"Loading model from {model_path}")
    
    k_max = 12 
    l_seq = 512 
    
    model = GaussianDETR1D(K_max=k_max, max_len=l_seq)
    
    try:
        checkpoint = torch.load(model_path, map_location=device)
        if 'model_state_dict' in checkpoint:
            state_dict = checkpoint['model_state_dict']
        else:
            state_dict = checkpoint
            
        model.load_state_dict(state_dict, strict=False)
        print("Model loaded successfully.")
    except Exception as e:
        print(f"Error loading model: {e}")
        return

    model.to(device)
    
    # 3. Extract Features (Slot Vectors)
    features, df_meta = extract_features(model, dataset, device, max_samples=5000) 
    
    # Ensure features is 2D (N, D)
    if features.ndim == 3 and features.shape[1] == 1:
        features = features.squeeze(1)
    
    print(f"Extracted features shape: {features.shape}")
    
    if len(features) == 0:
        print("No active slots found.")
        return

    # 4. Dimensionality Reduction
    print("Running PCA (50 components) -> t-SNE (2 components)...")
    
    # PCA first to reduce noise
    pca = PCA(n_components=min(50, features.shape[1], features.shape[0]))
    features_pca = pca.fit_transform(features)
    
    # t-SNE
    tsne = TSNE(n_components=2, random_state=42, perplexity=30, verbose=1)
    features_tsne = tsne.fit_transform(features_pca)
    
    # Add to DataFrame
    df_meta['tsne_1'] = features_tsne[:, 0]
    df_meta['tsne_2'] = features_tsne[:, 1]
    
    # 5. Plotting
    save_dir = "visualization_results/features_analysis"
    os.makedirs(save_dir, exist_ok=True)
    print("Plotting results...")
    
    palette = sns.color_palette("tab20", 12)
    
    # Plot 1: Colored by Slot ID
    plt.figure(figsize=(12, 10))
    plot_slot_tsne(df_meta, plt.gca(), palette, "Slot Feature Space (Colored by Slot ID)", color_col='slot_id')
    plt.savefig(f"{save_dir}/tsne_slots_id.png")
    plt.close()
    
    # Plot 2: Colored by Predicted Mu
    plt.figure(figsize=(12, 10))
    plot_slot_tsne(df_meta, plt.gca(), palette, "Slot Feature Space (Colored by Predicted Mu)", color_col='pred_mu')
    plt.savefig(f"{save_dir}/tsne_slots_mu.png")
    plt.close()

    # Plot 3: Colored by K_sim
    plt.figure(figsize=(12, 10))
    plot_slot_tsne(df_meta, plt.gca(), palette, "Slot Feature Space (Colored by K_sim)", color_col='K_sim')
    plt.savefig(f"{save_dir}/tsne_slots_K.png")
    plt.close()
    
    # Plot 4: Grid View (One subplot per Slot)
    fig, axes = plt.subplots(3, 4, figsize=(20, 15), sharex=True, sharey=True)
    axes = axes.flatten()
    
    for i in range(12):
        ax = axes[i]
        
        # Plot background (all points in grey)
        sns.scatterplot(
            data=df_meta, x='tsne_1', y='tsne_2', 
            ax=ax, color='lightgrey', s=5, alpha=0.1
        )
        
        # Plot specific slot
        df_slot = df_meta[df_meta['slot_id'] == i]
        if len(df_slot) > 0:
            sns.scatterplot(
                data=df_slot, x='tsne_1', y='tsne_2', 
                ax=ax, color=palette[i], s=10, alpha=0.8,
                label=f'Slot {i}'
            )
            
            # Optional: Add KDE contour
            if len(df_slot) > 10:
                try:
                    sns.kdeplot(
                        data=df_slot, x='tsne_1', y='tsne_2', 
                        ax=ax, color=palette[i], levels=3, alpha=0.5, linewidths=1
                    )
                except:
                    pass
        
        ax.set_title(f"Slot {i}")
        ax.set_xlabel("")
        ax.set_ylabel("")
        ax.legend().remove()
        
    plt.suptitle("Slot Feature Distributions (Individual Views)", fontsize=16)
    plt.tight_layout(rect=[0, 0.03, 1, 0.95])
    plt.savefig(f"{save_dir}/tsne_slots_grid.png")
    plt.close()
    
    print(f"All plots saved to {save_dir}")
    
    # 6. Analyze Layer Evolution
    analyze_layer_evolution(model, dataset, device, max_samples=1000)

def analyze_layer_evolution(model, dataset, device, max_samples=100):
    """
    Analyzes how slot features evolve through the decoder layers.
    """
    print(f"\n--- Analyzing Layer Evolution (Samples={max_samples}) ---")
    
    # Hooks to capture output of each decoder layer
    captured_layers = {}
    handles = []
    
    def get_layer_hook(layer_idx):
        def hook(model, input, output):
            # output is (K, B, D)
            captured_layers[layer_idx] = output.detach().cpu()
        return hook

    # Register hooks on each layer of the decoder
    # model.transformer.decoder.layers is a ModuleList
    for i, layer in enumerate(model.transformer.decoder.layers):
        h = layer.register_forward_hook(get_layer_hook(i))
        handles.append(h)
        
    # We also want the final output (which might have an extra norm)
    # But usually the last layer output is close enough. 
    # Let's just use the layers.
    
    layer_features = [] # List of (N_layers, K, D) per sample
    metadata_list = []
    
    print("Extracting layer-wise features...")
    with torch.no_grad():
        for i in tqdm(range(min(len(dataset), max_samples))):
            item = dataset[i]
            spectrum_t = item['spectrum'].to(device).unsqueeze(0).unsqueeze(0) # 1, 1, C
            
            # Forward pass
            out = model(spectrum_t)
            
            # Collect features from all layers
            # captured_layers[0..5]
            # Each is (K, 1, D) -> squeeze to (K, D)
            sample_layers = []
            num_layers = len(captured_layers)
            
            for l in range(num_layers):
                feat = captured_layers[l] # (K, 1, D)
                if feat.shape[1] == 1:
                    feat = feat.squeeze(1) # (K, D)
                elif feat.shape[0] == 1: # Batch first?
                    feat = feat.squeeze(0)
                sample_layers.append(feat.numpy())
            
            # Stack: (N_layers, K, D)
            layer_features.append(np.array(sample_layers))
            
            # Metadata
            logits = out['pred_logits']
            probs = logits.sigmoid().squeeze(-1).squeeze(0).cpu().numpy()
            
            # K_sim
            k_true = int(item['mask_sim'].sum().item())
            
            metadata_list.append({
                'sample_index': i,
                'probs': probs,
                'K_sim': k_true
            })
            
    # Remove hooks
    for h in handles:
        h.remove()
        
    # Data Processing
    # Total points = N_samples * N_layers * K_slots
    # We need to flatten everything for t-SNE
    
    layer_features = np.array(layer_features) # (N, L, K, D)
    N, L, K, D = layer_features.shape
    
    print(f"Data shape: {layer_features.shape}")
    
    flattened_features = layer_features.reshape(-1, D) # (N*L*K, D)
    
    # Run t-SNE
    print("Running PCA -> t-SNE on layer trajectories...")
    pca = PCA(n_components=min(50, D))
    feat_pca = pca.fit_transform(flattened_features)
    
    tsne = TSNE(n_components=2, random_state=42, perplexity=30, verbose=1)
    feat_tsne = tsne.fit_transform(feat_pca) # (N*L*K, 2)
    
    # Reshape back
    tsne_reshaped = feat_tsne.reshape(N, L, K, 2)
    
    # Prepare Plotting Data
    # We want to plot:
    # 1. Centroid evolution: For each Slot ID, compute mean(x, y) at each layer.
    
    centroids = np.mean(tsne_reshaped, axis=0) # (L, K, 2) - Mean across samples
    
    save_dir = "visualization_results/features_analysis"
    os.makedirs(save_dir, exist_ok=True)
    palette = sns.color_palette("tab20", K)
    
    # --- Plot 1: Centroid Trajectories ---
    # User requested to remove centroid plot and only show scatter plots per layer
    
    # --- Plot 2: Layer Snapshots ---
    # 2 rows, 3 cols (for 6 layers)
    fig, axes = plt.subplots(2, 3, figsize=(24, 16), sharex=True, sharey=True)
    axes = axes.flatten()
    
    # Construct a DF for easier plotting with seaborn
    # We need to subset the flattened data
    
    # Create DF for all points
    # This is heavy but robust
    df_all = []
    for l in range(L):
        for k_idx in range(K):
            # Get points for this layer and slot
            points = tsne_reshaped[:, l, k_idx, :] # (N, 2)
            for p in points:
                df_all.append({
                    'layer': l,
                    'slot_id': k_idx,
                    'tsne_1': p[0],
                    'tsne_2': p[1]
                })
    df_all = pd.DataFrame(df_all)

    for l in range(min(L, 6)):
        ax = axes[l]
        data_layer = df_all[df_all['layer'] == l]
        
        # Plot background (all points in grey)
        sns.scatterplot(
            data=df_all, x='tsne_1', y='tsne_2',
            ax=ax, color='lightgrey', s=5, alpha=0.1
        )

        sns.scatterplot(
            data=data_layer, x='tsne_1', y='tsne_2',
            hue='slot_id', palette=palette, ax=ax,
            s=15, alpha=0.6, legend='full' if l==0 else False
        )
        ax.set_title(f"Decoder Layer {l+1} Output")
        ax.set_xlabel("t-SNE 1")
        ax.set_ylabel("t-SNE 2")
        if l == 0:
            ax.legend(bbox_to_anchor=(1.05, 1), loc='upper left', title="Slot ID", borderaxespad=0.)
            
    plt.suptitle("Evolution of Slot Features across Decoder Layers", fontsize=20)
    plt.tight_layout(rect=[0, 0.03, 1, 0.95])
    plt.savefig(f"{save_dir}/layer_evolution_scatter.png")
    plt.close()
    
    print(f"Saved layer evolution plots to {save_dir}")


if __name__ == "__main__":
    main()
