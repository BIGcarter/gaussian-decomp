
import torch
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from model import GaussianDETR1D
from utils import GaussianDataset
import os
import torch.nn.functional as F

# Set device
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

def visualize_cross_attention(model_path, data_path, save_dir="visualization_results/attention_with_preds"):
    os.makedirs(save_dir, exist_ok=True)
    
    # 1. Load Data
    dataset = GaussianDataset(data_path)
    
    # 2. Load Model
    k_max = 12
    l_seq = 512
    model = GaussianDETR1D(K_max=k_max, max_len=l_seq)
    
    checkpoint = torch.load(model_path, map_location=device)
    state_dict = checkpoint['model_state_dict'] if 'model_state_dict' in checkpoint else checkpoint
    model.load_state_dict(state_dict)
    model.to(device)
    model.eval()

    # 3. Register Hooks to capture Attention Weights AND Layer Outputs
    attention_weights = {}
    layer_outputs = {}
    handles = []
    
    def get_attn_hook(layer_idx):
        def hook(module, input, output):
            # output[1] is the attention weights (averaged over heads)
            # Shape: (Batch, Target_Len, Source_Len) -> (B, K_max, L_enc)
            attention_weights[f'layer_{layer_idx}'] = output[1].detach().cpu()
        return hook

    def get_output_hook(layer_idx):
        def hook(module, input, output):
            # output is the tensor returned by the layer
            # Shape in standard Transformer: (Target_Len, Batch, Embed_Dim) -> (K_max, B, D)
            layer_outputs[f'layer_{layer_idx}'] = output.detach().cpu()
        return hook

    # Loop through all decoder layers
    # model.transformer.decoder.layers is a ModuleList
    for i, layer in enumerate(model.transformer.decoder.layers):
        # Hook the cross-attention module (multihead_attn)
        handle_attn = layer.multihead_attn.register_forward_hook(get_attn_hook(i))
        handles.append(handle_attn)
        
        # Hook the layer itself to get the output
        handle_out = layer.register_forward_hook(get_output_hook(i))
        handles.append(handle_out)

    # 4. Select samples to visualize
    np.random.seed(42)
    sample_indices = np.random.choice(len(dataset), 10, replace=False)
    
    print(f"Visualizing attention for samples: {sample_indices}")

    for idx in sample_indices:
        item = dataset[idx]
        spectrum = item['spectrum'].numpy()
        
        # Ensure spectrum is 1D
        spectrum = spectrum.squeeze()
        
        spectrum_t = item['spectrum'].to(device).unsqueeze(0).unsqueeze(0) # (1, 1, L)
        
        # Ground Truth info
        mask_sim = item['mask_sim'].numpy()
        params_sim = np.stack([item['A_sim'].numpy(), item['mu_sim'].numpy(), item['sigma_sim'].numpy()], axis=-1)
        gt_count = int(mask_sim.sum())
        
        # Forward Pass
        out = model(spectrum_t)
        
        # Get Predictions (Final)
        logits = out['pred_logits'][0].sigmoid().detach().cpu().numpy() # (K_max, 1)
        params = out['pred_params'][0].detach().cpu().numpy() # (K_max, 3)
        
        # Filter high confidence predictions for overlay
        threshold = 0.5
        probs = logits.squeeze()
        keep_idx = probs > threshold
        pred_params = params[keep_idx]
        # Get indices and probabilities of winning slots
        original_indices = np.where(keep_idx)[0]
        pred_probs = probs[keep_idx]
        num_preds = len(pred_params)
        
        # Prepare Plotting
        num_layers = len(model.transformer.decoder.layers)
        fig, axes = plt.subplots(num_layers + 1, 1, figsize=(12, 18), sharex=True, 
                                 gridspec_kw={'height_ratios': [2] + [1]*num_layers, 'hspace': 0.15})
        
        # --- Top Plot: Spectrum + Predictions ---
        ax_spec = axes[0]
        L = spectrum.shape[0]
        x_pixel = np.arange(L)
        x_norm = np.linspace(0, 1, L)
        
        ax_spec.plot(x_pixel, spectrum, color='black', alpha=0.6, label='Input Spectrum', linewidth=1.0)
        
        # Plot GT components
        for k in range(len(params_sim)):
            if mask_sim[k]:
                A, mu, sigma = params_sim[k]
                y = A * np.exp(-0.5 * ((x_norm - mu) / sigma) ** 2)
                ax_spec.plot(x_pixel, y, 'g--', alpha=0.5, linewidth=1.0)

        # Plot Predicted components (only high confidence ones for the spectrum plot to avoid clutter)
        probs = logits.squeeze()
        for k in range(k_max):
            if probs[k] > 0.5:
                A, mu, sigma = params[k]
                y = A * np.exp(-0.5 * ((x_norm - mu) / sigma) ** 2)
                ax_spec.plot(x_pixel, y, 'r-', linewidth=1.5, alpha=0.8)
            
        ax_spec.set_title(f'Sample {idx}: GT Count={gt_count}')
        ax_spec.set_ylabel('Intensity')
        ax_spec.legend(['Spectrum', 'GT', 'Pred (>0.5)'], loc='upper right')
        
        # --- Attention Plots for each Layer ---
        import scipy.ndimage
        
        for i in range(num_layers):
            ax_attn = axes[i+1]
            
            # Get Attention Map for this layer
            attn_map = attention_weights[f'layer_{i}'][0].numpy() 
            
            # Upsample
            attn_map_up = scipy.ndimage.zoom(attn_map, (1, 4), order=1)
            
            im = ax_attn.imshow(attn_map_up, aspect='auto', cmap='viridis', 
                                extent=[0, L, k_max, 0], interpolation='nearest')
            
            ax_attn.set_ylabel(f'Layer {i}')
            
            # Show all slots on Y-axis
            import matplotlib.patches as patches
            
            ax_attn.set_yticks([k + 0.5 for k in range(k_max)])
            ax_attn.set_yticklabels([f'Slot {k}\n({probs[k]:.2f})' for k in range(k_max)], 
                                    fontsize=8)
            
            # Highlight high confidence slots with red box, but don't filter
            for k in range(k_max):
                if probs[k] > 0.5:
                    rect = patches.Rectangle((0, k), L, 1, linewidth=1.5, edgecolor='red', facecolor='none')
                    ax_attn.add_patch(rect)
                    # Color the tick label red
                    ax_attn.get_yticklabels()[k].set_color('red')
                    ax_attn.get_yticklabels()[k].set_fontweight('bold')

            # --- NEW: Draw vertical lines for predicted mu at THIS layer ---
            # 1. Get layer output: (K, B, D)
            layer_out = layer_outputs[f'layer_{i}']
            # 2. Permute to (B, K, D)
            layer_out = layer_out.permute(1, 0, 2).to(device)
            # 3. Pass through param_head
            # Note: We assume the head is applicable to intermediate layers
            with torch.no_grad():
                raw_params_layer = model.param_head(layer_out) # (B, K, 3)
                mu_layer_raw = raw_params_layer[..., 1]
                mu_layer = F.sigmoid(mu_layer_raw) # (B, K)
                
            mu_layer_np = mu_layer[0].cpu().numpy() # (K,)
            
            # Draw vertical lines for ALL slots at this layer
            for k in range(k_max):
                mu_val = mu_layer_np[k]
                mu_pixel = mu_val * L
                
                # Determine style based on final confidence
                # If high confidence, solid or bright white. If low, maybe dimmer?
                # User asked to draw all. I'll make them all visible.
                # Maybe distinguish high conf with solid, low with dashed?
                # User request: "不管最后有没有slot的输出分数... 画出来"
                # I will draw all uniformly or just slightly distinct to help visualization.
                # Let's use white for all.
                
                alpha_val = 0.9 if probs[k] > 0.5 else 0.5
                line_style = '--' if probs[k] > 0.5 else ':'
                
                # Draw vertical line
                ax_attn.axvline(x=mu_pixel, color='white', linestyle=line_style, linewidth=1.0, alpha=alpha_val)
                
                # Add a marker on the slot row
                ax_attn.plot(mu_pixel, k + 0.5, 'w*', markersize=6, alpha=alpha_val)

        axes[-1].set_xlabel('Spectral Channel (Pixel)')
        
        for ax in axes[:-1]:
            ax.tick_params(labelbottom=False)

        plt.tight_layout()
        save_path = f"{save_dir}/sample_{idx}_layers_attention.png"
        plt.savefig(save_path)
        plt.close()
        print(f"Saved multi-layer attention map with predictions to {save_path}")

    for h in handles:
        h.remove()

if __name__ == "__main__":
    model_path = "/home/maixf/code/astro_dl/gaussian_decomp/checkpoints/last_model.pth"
    data_path = "/home/maixf/code/astro_dl/gaussian_decomp/sim_data/stage2_test_5k_blending.npz"
    
    visualize_cross_attention(model_path, data_path)
