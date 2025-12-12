import torch
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from torch.utils.data import DataLoader

from model import GaussianDETR1D
from utils import Stage1Dataset, gaussian_profile_torch

import time 


def load_model(checkpoint_path: str, in_chs: int = 1, k_max: int = 6, device: torch.device = torch.device("cpu")):
    """Load trained model from checkpoint"""
    # Note: GaussianDETR1D hardcodes in_chs=1 in its stem, so we don't pass it.
    model = GaussianDETR1D(K_max=k_max).to(device)
    
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    # Print model parameters and memory usage
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Total parameters: {total_params:,}")
    print(f"Trainable parameters: {trainable_params:,}")
    
    # Estimate model size in MB (assuming float32 = 4 bytes)
    model_size_mb = total_params * 4 / (1024 * 1024)
    print(f"Model size: {model_size_mb:.2f} MB")
    
    print(f"Model loaded from {checkpoint_path}")
    print(f"Trained epoch: {checkpoint.get('epoch', 'unknown')}")
    
    test_loss = checkpoint.get('test_loss', 'unknown')
    if isinstance(test_loss, dict):
        print(f"Best test loss: {test_loss.get('total', 'unknown'):.4f}")
    else:
        print(f"Best test loss: {test_loss:.4f}")
    
    # 检查模型并行状态
    print(f"\n=== 模型并行状态 ===")
    print(f"模型类型: {type(model)}")
    print(f"是否DataParallel模型: {isinstance(model, torch.nn.DataParallel)}")
    print(f"是否DistributedDataParallel模型: {isinstance(model, torch.nn.parallel.DistributedDataParallel)}")
    print(f"模型设备: {next(model.parameters()).device}")
    
    # 显示模型参数数量
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"总参数数量: {total_params:,}")
    print(f"可训练参数数量: {trainable_params:,}")
    
    return model


def plot_decomposition_results(
    original_spectrum: np.ndarray,
    reconstructed_spectrum: np.ndarray,
    gaussian_components: np.ndarray,
    gt_gaussian_components: np.ndarray,
    noise_level: float,
    sample_idx: int,
    component_probabilities: np.ndarray = None,
    save_dir: str = "inference_results"
):
    """Plot original spectrum, Gaussian components (Pred vs GT), and reconstructed spectrum"""
    
    # Create save directory
    Path(save_dir).mkdir(exist_ok=True)
    
    plt.figure(figsize=(12, 12))  # Increased height for 3 subplots
    
    # Plot original spectrum
    plt.subplot(3, 1, 1)
    n_channels = len(original_spectrum)
    x = np.linspace(0, 1, n_channels)
    
    plt.step(x, original_spectrum, 'k-', linewidth=2, label='Original Spectrum', alpha=0.8)
    plt.xlabel('Frequency Channel')
    plt.ylabel('Intensity')
    plt.title(f'Sample {sample_idx}: Original Spectrum (Noise Level: {noise_level:.4f})')
    plt.grid(True, alpha=0.3)
    plt.legend()
    
    # Plot Predicted Gaussian components
    plt.subplot(3, 1, 2)
    plt.step(x, original_spectrum, 'k--', linewidth=1, label='Original Spectrum', alpha=0.3)
    
    colors = ['red', 'blue', 'green', 'orange', 'purple', 'cyan', 'magenta']
    for i, component in enumerate(gaussian_components):
        color = colors[i % len(colors)]
        label = f'Pred Gaussian {i+1}'
        if component_probabilities is not None and i < len(component_probabilities):
            label += f' (p={component_probabilities[i]:.2f})'
        plt.plot(x, component, color=color, linewidth=1.5, label=label, alpha=0.7)
    
    plt.plot(x, reconstructed_spectrum, 'k', linewidth=2, linestyle=':',
            label='Pred Reconstruction', alpha=0.8)
    
    plt.xlabel('Frequency Channel')
    plt.ylabel('Intensity')
    plt.title('Predicted Decomposition')
    plt.grid(True, alpha=0.3)
    plt.legend(loc='upper right', fontsize='small')
    
    # Plot Ground Truth Gaussian components
    plt.subplot(3, 1, 3)
    plt.step(x, original_spectrum, 'k--', linewidth=1, label='Original Spectrum', alpha=0.3)
    
    for i, component in enumerate(gt_gaussian_components):
        color = colors[i % len(colors)]
        plt.plot(x, component, color=color, linewidth=1.5, 
                label=f'GT Gaussian {i+1}', alpha=0.7, linestyle='--')

    # Calculate GT reconstruction for visualization
    if len(gt_gaussian_components) > 0:
        gt_reconstruction = np.sum(gt_gaussian_components, axis=0)
        plt.plot(x, gt_reconstruction, 'k', linewidth=2, linestyle=':',
                label='GT Reconstruction', alpha=0.8)
    
    plt.xlabel('Frequency Channel')
    plt.ylabel('Intensity')
    plt.title('Ground Truth Decomposition')
    plt.grid(True, alpha=0.3)
    plt.legend(loc='upper right', fontsize='small')
    
    plt.tight_layout()
    
    # Save figure
    save_path = f"{save_dir}/sample_{sample_idx:04d}_decomposition.png"
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    
    # print(f"Saved decomposition plot: {save_path}")


def run_inference(
    model: GaussianDETR1D,
    test_loader: DataLoader,
    device: torch.device,
    plot_interval: int = 20,
    save_dir: str = "inference_results"
):
    """Run inference on test set and generate visualizations"""
    
    model.eval()
    test_losses = []
    
    with torch.no_grad():
        for batch_idx, batch in enumerate(test_loader):
            # Move data to device
            spectrum = batch["spectrum"].to(device)
            # noise = batch["noise"].to(device) # Noise might not be needed for simple visualization/mse
            batch_size = spectrum.shape[0]
            if spectrum.dim() == 2:
                spectrum = spectrum.unsqueeze(1)
            
            # 显示GPU内存使用情况（每10个batch）
            if batch_idx % 10 == 0 and torch.cuda.is_available():
                print(f"\nBatch {batch_idx}:")
                print(f"  GPU内存已用: {torch.cuda.memory_allocated() / 1024**3:.1f} GB")
                print(f"  GPU内存缓存: {torch.cuda.memory_reserved() / 1024**3:.1f} GB")
                print(f"  当前batch大小: {batch_size}")
            
            # Forward pass
            outputs = model(spectrum)
            pred_logits = outputs["pred_logits"]
            pred_params = outputs["pred_params"]

            # Calculate probabilities
            prob = pred_logits.softmax(-1)
            p_peak = prob[..., 1] # B, K

            A_pred, mu_pred, sigma_pred = pred_params.unbind(dim=-1)
            
            # Reconstruction for loss/visualization
            n_chan_L = spectrum.shape[2]
            x_grid = torch.linspace(0.0, 1.0, n_chan_L, device=device).view(1, 1, -1) # 1, 1, L
            
            # B, K, L
            gaussians = gaussian_profile_torch(x_grid, A_pred.unsqueeze(-1), mu_pred.unsqueeze(-1), sigma_pred.unsqueeze(-1))
            
            # Filter by probability for reconstruction sum? Or just sum all weighted by p?
            # Standard DETR inference usually filters by threshold, but for reconstruction check let's sum valid ones.
            # Here we just sum all for simplicity, or weight by p_peak? 
            # Usually strict sum: sum(gaussians) 
            # But let's weight by p_peak for "soft" reconstruction or just take p>0.5
            
            # Let's do soft reconstruction for visualization:
            # reconstructed = (gaussians * p_peak.unsqueeze(-1)).sum(dim=1) # B, L
            
            # Or hard threshold 0.5:
            mask_active = p_peak > 0.5
            reconstructed = (gaussians * mask_active.unsqueeze(-1)).sum(dim=1)

            
            # Calculate simple MSE loss for reporting
            spectrum_squeezed = spectrum.squeeze(1)
            mse_loss = ((spectrum_squeezed - reconstructed) ** 2).mean()
            test_losses.append(mse_loss.item())
            
            # Plot every plot_interval samples
            if batch_idx % plot_interval == 0:
                # Process all samples in this batch
                x = torch.linspace(0.0, 1.0, n_chan_L, device=device)
                
                for sample_in_batch in range(batch_size):
                    sample_idx = batch_idx * test_loader.batch_size + sample_in_batch
                    
                    # Extract Ground Truth parameters for this sample
                    A_gt_sample = batch["A"][sample_in_batch].cpu().numpy()
                    mu_gt_sample = batch["mu"][sample_in_batch].cpu().numpy()
                    sigma_gt_sample = batch["sigma"][sample_in_batch].cpu().numpy()
                    mask_gt_sample = batch["mask"][sample_in_batch].cpu().numpy()
                    
                    gt_gaussian_components = []
                    for i in range(len(A_gt_sample)):
                         if mask_gt_sample[i]: # Only use active GT components
                            mu = mu_gt_sample[i]
                            sigma = sigma_gt_sample[i]
                            A = A_gt_sample[i]
                            # Gaussian formula: A * exp(-(x-mu)^2/(2*sigma^2))
                            component = A * torch.exp(-(x - mu)**2 / (2 * sigma**2 + 1e-12))
                            gt_gaussian_components.append(component.cpu().numpy())
                    
                    # Extract Predicted components (only those with p > 0.5 or top K)
                    pred_gaussian_components = []
                    probs_sample = []
                    
                    p_sample = p_peak[sample_in_batch]
                    A_sample = A_pred[sample_in_batch]
                    mu_sample = mu_pred[sample_in_batch]
                    sigma_sample = sigma_pred[sample_in_batch]
                    
                    for i in range(len(p_sample)):
                        # Visualizing all components but checking prob
                        p_val = p_sample[i].item()
                        if p_val > 0.3: # Visual threshold
                            component = A_sample[i] * torch.exp(-(x - mu_sample[i])**2 / (2 * sigma_sample[i]**2 + 1e-12))
                            pred_gaussian_components.append(component.cpu().numpy())
                            probs_sample.append(p_val)

                    plot_decomposition_results(
                        original_spectrum=spectrum_squeezed[sample_in_batch].cpu().numpy(),
                        reconstructed_spectrum=reconstructed[sample_in_batch].cpu().numpy(),
                        gaussian_components=np.array(pred_gaussian_components) if pred_gaussian_components else np.zeros((0, n_chan_L)),
                        gt_gaussian_components=np.array(gt_gaussian_components),
                        noise_level=0.0, # Placeholder
                        sample_idx=sample_idx,
                        component_probabilities=np.array(probs_sample),
                        save_dir=save_dir
                    )
            
            # Just do one batch for now if we want quick check, or remove break to run all
            # break 
            
    avg_loss = np.mean(test_losses)
    print(f"\nAverage Test MSE Loss: {avg_loss:.6f}")
    return avg_loss


if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    # Checkpoint path - change this to your model path
    checkpoint_path = "checkpoints/best_model.pth"
    
    if not Path(checkpoint_path).exists():
        print(f"Checkpoint not found: {checkpoint_path}")
        # Try to find any checkpoint
        ckpts = list(Path("checkpoints").glob("*.pth")) + list(Path("checkpoints").glob("*.pt"))
        if ckpts:
            checkpoint_path = str(ckpts[0])
            print(f"Using alternative checkpoint: {checkpoint_path}")
        else:
            print("No checkpoints found. Exiting.")
            exit(1)
    
    # Load model
    model = load_model(checkpoint_path,k_max=10, device=device)
    
    # Load test data
    # test_set_path = "./sim_data/stage1_debug_onebatch.npz"
    test_set_path = "./sim_data/stage1_dataset_1000sample_6c.npz"

    test_set = Stage1Dataset(test_set_path)
    test_loader = DataLoader(test_set, batch_size=32, shuffle=False)
    
    print(f"Test set size: {len(test_set)}")
    
    # Run inference
    run_inference(model, test_loader, device, plot_interval=64)


