
import torch
import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.axes_grid1 import make_axes_locatable
from model import GaussianDETR1D
from utils import GaussianDataset
import os
import scipy.ndimage

# Set device
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

def visualize_encoder_self_attn(model_path, data_path, save_dir="visualization_results/encoder_attn"):
    os.makedirs(save_dir, exist_ok=True)
    
    # 1. Load Data
    dataset = GaussianDataset(data_path)
    
    # 2. Load Model
    k_max = 12
    # Load one sample to get length
    temp_item = dataset[0]
    l_data = temp_item['spectrum'].shape[0]
    print(f"Data length: {l_data}")
    l_seq = l_data
    
    # Initialize model with 6 encoder layers as determined from checkpoint inspection
    model = GaussianDETR1D(K_max=k_max, max_len=l_seq, num_encoder_layers=6)
    
    checkpoint = torch.load(model_path, map_location=device)
    state_dict = checkpoint['model_state_dict'] if 'model_state_dict' in checkpoint else checkpoint
    model.load_state_dict(state_dict)
    model.to(device)
    model.eval()

    # 3. Register Hooks
    attention_weights = {}
    handles = []
    
    def get_mha_hook(name):
        def hook(module, input, output):
            # output[1] is attn_weights. 
            # With average_attn_weights=False, shape is (B, NumHeads, L, S)
            if len(output) > 1 and output[1] is not None:
                attention_weights[name] = output[1].detach().cpu()
        return hook

    for i, layer in enumerate(model.transformer.encoder.layers):
        handle = layer.self_attn.register_forward_hook(get_mha_hook(f'encoder_layer_{i}'))
        handles.append(handle)

    # 4. Select samples
    np.random.seed(42)
    sample_indices = np.random.randint(0, len(dataset), size=10)
    print(f"Visualizing encoder self-attention for samples: {sample_indices}")

    for idx in sample_indices:
        item = dataset[idx]
        spectrum = item['spectrum'].numpy().squeeze()
        spectrum_t = item['spectrum'].to(device).unsqueeze(0).unsqueeze(0) # (1, 1, L)
        
        # Forward Pass
        out = model(spectrum_t)
        
        num_layers = len(model.transformer.encoder.layers)
        
        # Get number of heads from the first layer's attention weights
        # Shape: (1, NumHeads, L, L)
        first_layer_attn = attention_weights['encoder_layer_0']
        num_heads = first_layer_attn.shape[1]
        
        # Create figure
        # Layout: num_layers rows, num_heads + 1 columns (last column for Average).
        # Figure size: width = 4 * (num_heads + 1), height = 4 * num_layers
        fig, axes = plt.subplots(num_layers, num_heads + 1, figsize=(4 * (num_heads + 1), 4 * num_layers), squeeze=False)
        
        for i in range(num_layers):
            # attn_tensor: (1, NumHeads, L, L) -> (NumHeads, L, L)
            attn_tensor = attention_weights[f'encoder_layer_{i}'][0].numpy()
            L_enc = attn_tensor.shape[1]
            
            # Prepare Spectrum for marginals
            x_spec_aligned = np.linspace(0, L_enc, len(spectrum))
            
            # Plot individual heads
            for j in range(num_heads):
                ax_main = axes[i, j]
                attn_map = attn_tensor[j] # (L, L)
                
                # Use make_axes_locatable to create aligned marginal axes
                divider = make_axes_locatable(ax_main)
                ax_top = divider.append_axes("top", size="20%", pad=0.1)
                ax_right = divider.append_axes("right", size="20%", pad=0.1)
                
                # --- Main Plot (Attention Map) ---
                im = ax_main.imshow(attn_map, cmap='viridis', aspect='equal', 
                                    extent=[0, L_enc, L_enc, 0])
                
                ax_main.set_xlabel('Key')
                if j == 0:
                    ax_main.set_ylabel(f'Layer {i}\nQuery')
                
                # --- Top Plot (X-axis Spectrum) ---
                ax_top.plot(x_spec_aligned, spectrum, color='black', linewidth=0.8)
                
                # Compute mean and std attention over queries (axis 0)
                attn_mean = attn_map.mean(axis=0)
                attn_std = attn_map.std(axis=0)
                x_attn = np.arange(L_enc) + 0.5
                
                # Create twin axis for attention curve
                ax_top_twin = ax_top.twinx()
                ax_top_twin.plot(x_attn, attn_mean, color='tab:red', linewidth=1, alpha=0.9)
                ax_top_twin.fill_between(x_attn, attn_mean - attn_std, attn_mean + attn_std, 
                                         color='gray', alpha=0.3)
                
                # Clean up top axes
                ax_top_twin.set_yticks([])
                for sp in ax_top_twin.spines.values(): sp.set_visible(False)
                
                ax_top.set_xlim(0, L_enc)
                ax_top.set_xticks([]) 
                ax_top.set_yticks([]) 
                for sp in ax_top.spines.values(): sp.set_visible(False)
                
                ax_top.set_title(f'L{i} H{j}', fontsize=10)

                # --- Right Plot (Y-axis Spectrum) ---
                ax_right.plot(spectrum, x_spec_aligned, color='black', linewidth=0.8)
                ax_right.set_ylim(L_enc, 0)
                ax_right.set_xticks([])
                ax_right.set_yticks([])
                for sp in ax_right.spines.values(): sp.set_visible(False)
            
            # Plot Average Attention (Last Column)
            ax_avg = axes[i, num_heads]
            attn_avg = attn_tensor.mean(axis=0) # (L, L)
            
            divider_avg = make_axes_locatable(ax_avg)
            ax_top_avg = divider_avg.append_axes("top", size="20%", pad=0.1)
            ax_right_avg = divider_avg.append_axes("right", size="20%", pad=0.1)
            
            im_avg = ax_avg.imshow(attn_avg, cmap='viridis', aspect='equal', 
                                extent=[0, L_enc, L_enc, 0])
            
            ax_avg.set_xlabel('Key')
            
            # Top Plot
            ax_top_avg.plot(x_spec_aligned, spectrum, color='black', linewidth=0.8)
            attn_mean_avg = attn_avg.mean(axis=0)
            attn_std_avg = attn_avg.std(axis=0)
            
            ax_top_twin_avg = ax_top_avg.twinx()
            ax_top_twin_avg.plot(x_attn, attn_mean_avg, color='tab:red', linewidth=1, alpha=0.9)
            ax_top_twin_avg.fill_between(x_attn, attn_mean_avg - attn_std_avg, attn_mean_avg + attn_std_avg, 
                                        color='gray', alpha=0.3)
            
            ax_top_twin_avg.set_yticks([])
            for sp in ax_top_twin_avg.spines.values(): sp.set_visible(False)
            
            ax_top_avg.set_xlim(0, L_enc)
            ax_top_avg.set_xticks([]) 
            ax_top_avg.set_yticks([]) 
            for sp in ax_top_avg.spines.values(): sp.set_visible(False)
            
            ax_top_avg.set_title(f'L{i} Avg', fontsize=10)
            
            # Right Plot
            ax_right_avg.plot(spectrum, x_spec_aligned, color='black', linewidth=0.8)
            ax_right_avg.set_ylim(L_enc, 0)
            ax_right_avg.set_xticks([])
            ax_right_avg.set_yticks([])
            for sp in ax_right_avg.spines.values(): sp.set_visible(False)

        plt.tight_layout()
        save_path = f"{save_dir}/sample_{idx}_encoder_self_attn_heads.png"
        plt.savefig(save_path, bbox_inches='tight', dpi=150)
        plt.close()
        print(f"Saved encoder attention map (per head) to {save_path}")

    for h in handles:
        h.remove()

if __name__ == "__main__":
    model_path = "/home/maixf/code/astro_dl/gaussian_decomp/checkpoints/last_model.pth"
    # model_path = "/home/maixf/code/astro_dl/gaussian_decomp/checkpoints/best/last_model.pth"
    
    data_path = "/home/maixf/code/astro_dl/gaussian_decomp/sim_data/stage2_test_5k_blending.npz"
    # data_path = "/home/maixf/code/astro_dl/gaussian_decomp/sim_data/stage1_test_k9.npz"
    
    visualize_encoder_self_attn(model_path, data_path, save_dir="visualization_results/encoder_attn_new_model_heads")
