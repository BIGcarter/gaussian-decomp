
import torch
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from model import GaussianDETR1D
from utils import GaussianDataset
import os

# Set device
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

def visualize_cross_attention(model_path, data_path, save_dir="visualization_results/attention"):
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

    # 3. Register Hooks to capture Attention Weights from ALL decoder layers
    attention_weights = {}
    handles = []
    
    def get_attn_hook(layer_idx):
        def hook(module, input, output):
            # output[1] is the attention weights (averaged over heads)
            # Shape: (Batch, Target_Len, Source_Len) -> (B, K_max, L_enc)
            attention_weights[f'layer_{layer_idx}'] = output[1].detach().cpu()
        return hook

    # Loop through all decoder layers
    # model.transformer.decoder.layers is a ModuleList
    for i, layer in enumerate(model.transformer.decoder.layers):
        # Hook the cross-attention module (multihead_attn)
        # Note: In standard TransformerDecoderLayer, 'multihead_attn' is the cross-attention
        # 'self_attn' is the self-attention. We want cross-attention.
        handle = layer.multihead_attn.register_forward_hook(get_attn_hook(i))
        handles.append(handle)

    # 4. Select samples to visualize
    # sample_indices = [0, 5, 12, 42] 
    # randomly select 10 samples, but the result is reproducible.   
    sample_indices = np.random.seed(42)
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
        # Construct params_sim from A, mu, sigma
        params_sim = np.stack([item['A_sim'].numpy(), item['mu_sim'].numpy(), item['sigma_sim'].numpy()], axis=-1)
        valid_indices = mask_sim == 1
        gt_count = int(mask_sim.sum())
        
        # Forward Pass
        out = model(spectrum_t)
        
        # Get Predictions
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
        # Create figure with 1 row for spectrum + num_layers rows for attention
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

        # Plot Predicted components
        for k in range(num_preds):
            A, mu, sigma = pred_params[k]
            y = A * np.exp(-0.5 * ((x_norm - mu) / sigma) ** 2)
            ax_spec.plot(x_pixel, y, 'r-', linewidth=1.5, alpha=0.8)
            
        ax_spec.set_title(f'Sample {idx}: GT Count={gt_count}, Pred Count={num_preds}')
        ax_spec.set_ylabel('Intensity')
        # Only add legend once to avoid clutter
        ax_spec.legend(['Spectrum', 'GT', 'Pred'], loc='upper right')
        
        # --- Attention Plots for each Layer ---
        import scipy.ndimage
        
        for i in range(num_layers):
            ax_attn = axes[i+1]
            
            # Get Attention Map for this layer
            # Shape: (1, K_max, L_enc)
            attn_map = attention_weights[f'layer_{i}'][0].numpy() 
            
            # Upsample to match spectrum length L
            # Zoom factor for width: L / L_enc = 4
            attn_map_up = scipy.ndimage.zoom(attn_map, (1, 4), order=1)
            
            # Plot using imshow for strict alignment
            # extent=[0, L, K_max, 0] ensures x-axis matches 0-L pixels
            # aspect='auto' ensures it fills the subplot area
            im = ax_attn.imshow(attn_map_up, aspect='auto', cmap='viridis', 
                                extent=[0, L, k_max, 0], interpolation='nearest')
            
            ax_attn.set_ylabel(f'Layer {i}')
            
            # Highlight winning slots
            import matplotlib.patches as patches
            
            # Set y-ticks only for winning slots
            ax_attn.set_yticks([idx + 0.5 for idx in original_indices])
            ax_attn.set_yticklabels([f'Slot {idx}\n({p:.2f})' for idx, p in zip(original_indices, pred_probs)], 
                                    fontsize=8, color='red', fontweight='bold')
            
            # Draw red rectangles around winning rows
            for slot_idx in original_indices:
                # Rectangle(xy, width, height)
                # xy is top-left. Since y axis is inverted (0 at top), and we used extent=[..., k_max, 0] ?
                # Wait, extent=[left, right, bottom, top]. 
                # If we used extent=[0, L, k_max, 0], then bottom=k_max, top=0.
                # So y grows downwards.
                # Row 'slot_idx' starts at y=slot_idx and ends at y=slot_idx+1
                rect = patches.Rectangle((0, slot_idx), L, 1, linewidth=1.5, edgecolor='red', facecolor='none')
                ax_attn.add_patch(rect)

            # Draw vertical lines for predicted mu
            for k_pred in range(num_preds):
                # pred_params contains (A, mu, sigma) for the winning slots
                # We need to map mu (0-1) to pixel space (0-L)
                # Note: pred_params corresponds to the filtered predictions. 
                # If we want to show WHICH slot predicted WHICH mu, we can rely on the fact 
                # that match_predictions_to_gt returns them in some order? 
                # Actually, pred_params in this script is derived from:
                # pred_params = params[keep_idx]
                # So the order matches 'original_indices'.
                
                mu_val = pred_params[k_pred][1]
                mu_pixel = mu_val * L
                
                # Draw vertical line
                # color='white' stands out well on viridis
                ax_attn.axvline(x=mu_pixel, color='white', linestyle='--', linewidth=1.0, alpha=0.7)

        axes[-1].set_xlabel('Spectral Channel (Pixel)')
        
        # Remove x-ticks for upper plots
        for ax in axes[:-1]:
            ax.tick_params(labelbottom=False)

        plt.tight_layout()
        save_path = f"{save_dir}/sample_{idx}_layers_attention.png"
        plt.savefig(save_path)
        plt.close()
        print(f"Saved multi-layer attention map to {save_path}")

    for h in handles:
        h.remove()

def visualize_decoder_self_attention(model_path, data_path, save_dir="visualization_results/decoder_self_attn"):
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

    # 3. Register Hooks for Self-Attention
    attention_weights = {}
    handles = []
    
    def get_attn_hook(layer_idx):
        def hook(module, input, output):
            # output[1] is attention weights: (Batch, Target, Source) -> (B, K_max, K_max)
            attention_weights[f'layer_{layer_idx}'] = output[1].detach().cpu()
        return hook

    for i, layer in enumerate(model.transformer.decoder.layers):
        # Hook the self-attention module
        handle = layer.self_attn.register_forward_hook(get_attn_hook(i))
        handles.append(handle)

    # 4. Select samples
    # sample_indices = [0, 5, 12, 42]
    # randomly select 10 samples, but the result is reproducible.   
    sample_indices = np.random.seed(42)
    sample_indices = np.random.choice(len(dataset), 10, replace=False)
    print(f"Visualizing decoder self-attention for samples: {sample_indices}")

    for idx in sample_indices:
        item = dataset[idx]
        spectrum_t = item['spectrum'].to(device).unsqueeze(0).unsqueeze(0)
        
        # Forward Pass
        out = model(spectrum_t)
        
        # Get active slots info
        logits = out['pred_logits'][0].sigmoid().detach().cpu().numpy() # (K_max, 1)
        probs = logits.squeeze()
        active_indices = np.where(probs > 0.5)[0]
        
        num_layers = len(model.transformer.decoder.layers)
        
        # Create figure
        fig, axes = plt.subplots(1, num_layers, figsize=(4 * num_layers, 4.5))
        if num_layers == 1: axes = [axes]
        
        for i, ax in enumerate(axes):
            # (K_max, K_max)
            attn_map = attention_weights[f'layer_{i}'][0].numpy() 
            
            im = ax.imshow(attn_map, cmap='viridis', origin='upper', vmin=0, vmax=1)
            
            ax.set_title(f'Layer {i}')
            ax.set_xlabel('Key (Slot)')
            if i == 0:
                ax.set_ylabel('Query (Slot)')
            
            # Ticks
            ticks = np.arange(k_max)
            ax.set_xticks(ticks)
            ax.set_yticks(ticks)
            
            # Highlight active slots in red
            for t in ax.get_xticklabels():
                if int(t.get_text()) in active_indices:
                    t.set_color('red')
                    t.set_fontweight('bold')
            for t in ax.get_yticklabels():
                if int(t.get_text()) in active_indices:
                    t.set_color('red')
                    t.set_fontweight('bold')

            # Add colorbar for the last plot
            if i == num_layers - 1:
                plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

        plt.suptitle(f'Sample {idx} Decoder Self-Attention (Red = Active Slot)', fontsize=14)
        plt.tight_layout()
        save_path = f"{save_dir}/sample_{idx}_decoder_self_attn.png"
        plt.savefig(save_path)
        plt.close()
        print(f"Saved decoder self-attention map to {save_path}")

    for h in handles:
        h.remove()

if __name__ == "__main__":
    # model_path = "/home/maixf/code/astro_dl/gaussian_decomp/checkpoints/best_model.pth"
    model_path = "/home/maixf/code/astro_dl/gaussian_decomp/checkpoints/last_model.pth"
    data_path = "/home/maixf/code/astro_dl/gaussian_decomp/sim_data/stage2_test_5k_blending.npz"
    # data_path = "/home/maixf/code/astro_dl/gaussian_decomp/sim_data/stage1_test_k9.npz"
    
    visualize_cross_attention(model_path, data_path)
    visualize_decoder_self_attention(model_path, data_path)
