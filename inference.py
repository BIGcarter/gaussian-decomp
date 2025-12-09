import torch
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from torch.utils.data import DataLoader

from model import GaussianSpliter1D
from utils import Stage1Dataset
from loss import gaussian_mixture_reconstruct

import time 


def load_model(checkpoint_path: str, in_chs: int = 1, k_max: int = 6, device: torch.device = torch.device("cpu")):
    """Load trained model from checkpoint"""
    model = GaussianSpliter1D(in_chs=in_chs, k_max=k_max).to(device)
    
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    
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
    model: GaussianSpliter1D,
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
            noise = batch["noise"].to(device)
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
            p_pred, A_pred, mu_pred, sigma_pred = outputs
            

            n_chan_L = spectrum.shape[2]
            v = torch.linspace(0.0, 1.0, n_chan_L, device=device).unsqueeze(0)
            reconstructed = gaussian_mixture_reconstruct(
                A_pred, mu_pred, sigma_pred, v
            )
            
            # Calculate loss - reshape noise to match spectrum dimensions
            # spectrum is [B, 1, L], need to squeeze for loss calc with reconstructed [B, L]
            spectrum_squeezed = spectrum.squeeze(1)
            
            eps = 1e-12
            noise_reshaped = noise.view(batch_size, 1)  # Reshape from [B] to [B, 1]
            chi2_loss = ((spectrum_squeezed - reconstructed) ** 2 / (noise_reshaped ** 2 + eps)).mean()
            test_losses.append(chi2_loss.item())
            
            # Plot every plot_interval samples
            if batch_idx % plot_interval == 0:
                # Process all samples in this batch
                n_channels = spectrum_squeezed.shape[1]
                x = torch.linspace(0.0, 1.0, n_channels, device=device)
                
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
                    
                    # Extract parameters for this sample
                    A_hat = A_pred[sample_in_batch].cpu().numpy()
                    mu_hat = mu_pred[sample_in_batch].cpu().numpy()
                    sigma_hat = sigma_pred[sample_in_batch].cpu().numpy()
                    p_hat = p_pred[sample_in_batch].cpu().numpy()
                    
                    # Generate individual Gaussian components with probability filtering
                    gaussian_components = []
                    component_probs = []  # Store probabilities for reliable components
                    
                    for i in range(len(A_hat)):
                        # Use both amplitude and probability thresholds
                        if A_hat[i] > 0.01 and p_hat[i] > 0.3:  # Reliable components only
                            mu = mu_hat[i]
                            sigma = sigma_hat[i]
                            A = A_hat[i]
                            
                            # Gaussian formula: A * exp(-(x-mu)^2/(2*sigma^2))
                            component = A * torch.exp(-(x - mu)**2 / (2 * sigma**2 + 1e-12))
                            gaussian_components.append(component.cpu().numpy())
                            component_probs.append(p_hat[i])  # Store probability
                    
                    # Plot results for this sample
                    original = spectrum_squeezed[sample_in_batch].cpu().numpy()
                    reconstructed_np = reconstructed[sample_in_batch].cpu().numpy()
                    noise_level = noise[sample_in_batch].item()
                    
                    plot_decomposition_results(
                        original, reconstructed_np, gaussian_components, gt_gaussian_components,
                        noise_level, sample_idx, component_probs, save_dir
                    )
    
    avg_test_loss = np.mean(test_losses)
    print(f"\nAverage test loss: {avg_test_loss:.4f}")
    print(f"Total samples processed: {len(test_loader.dataset)}")
    print(f"Visualizations saved to: {save_dir}/")
    
    return avg_test_loss


def main():
    # Configuration
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    show_info = False
    
    # 详细的GPU使用状态检查
    if show_info:
        if torch.cuda.is_available():
            print(f"\n=== GPU 使用状态检查 ===")
            print(f"CUDA 可用: {torch.cuda.is_available()}")
            print(f"CUDA 版本: {torch.version.cuda}")
            print(f"PyTorch CUDA 版本: {torch.backends.cudnn.version()}")
            print(f"GPU 数量: {torch.cuda.device_count()}")
            
            for i in range(torch.cuda.device_count()):
                print(f"\nGPU {i}:")
                print(f"  名称: {torch.cuda.get_device_name(i)}")
                print(f"  内存总量: {torch.cuda.get_device_properties(i).total_memory / 1024**3:.1f} GB")
                print(f"  已用内存: {torch.cuda.memory_allocated(i) / 1024**3:.1f} GB")
                print(f"  缓存内存: {torch.cuda.memory_reserved(i) / 1024**3:.1f} GB")
                print(f"  多处理器数量: {torch.cuda.get_device_properties(i).multi_processor_count}")
            
            # 检查当前设备
            print(f"\n当前设备: {device}")
            if device.type == 'cuda':
                print(f"当前GPU索引: {device.index}")
                print(f"当前GPU名称: {torch.cuda.get_device_name(device)}")
        else:
            print("没有可用的GPU，使用CPU")
        
        print(f"\n=== 并行推理状态 ===")
        print(f"是否使用DataParallel: {hasattr(torch.nn, 'DataParallel')}")
        print(f"是否使用DistributedDataParallel: {hasattr(torch.nn.parallel, 'DistributedDataParallel')}")
    
    n_chan = 512
    k_max = 6
    batch_size = 32
    
    # Paths
    checkpoint_path = "./checkpoints/best_debug.pt"
    
    # Load test dataset
    print("Loading test dataset...")
    # test_set_path = "./sim_data/stage1_dataset_debug.npz"
    # test_set_path = "./sim_data/stage1_dataset_1000sample_1c.npz"
    test_set_path = "./sim_data/stage1_dataset_1sample_3c.npz"
    test_set = Stage1Dataset(test_set_path)
    test_loader = DataLoader(test_set, batch_size=batch_size, shuffle=False)
    
    # Load model
    print("Loading model...")
    model = load_model(checkpoint_path, in_chs=1, k_max=k_max, device=device)
    
    # Run inference
    print("Running inference...")
    since = time.time()
    avg_loss = run_inference(model, test_loader, device, plot_interval=batch_size, save_dir="1sample")
    
    print(f"\nInference completed!")
    print(f"Average test loss: {avg_loss:.4f}")

    now = time.time()
    total_time = now - since
    total_samples = len(test_loader.dataset)
    
    print(f"\n=== 推理性能统计 ===")
    print(f"总推理时间: {total_time:.2f} 秒")
    print(f"总样本数: {total_samples}")
    print(f"平均速度: {total_samples / total_time:.2f} spectrum/s")
    print(f"平均每个样本时间: {total_time / total_samples * 1000:.2f} ms")
    
    if torch.cuda.is_available():
        print(f"\n=== GPU 最终状态 ===")
        print(f"最终GPU内存已用: {torch.cuda.memory_allocated() / 1024**3:.1f} GB")
        print(f"最终GPU内存缓存: {torch.cuda.memory_reserved() / 1024**3:.1f} GB")
        print(f"峰值GPU内存已用: {torch.cuda.max_memory_allocated() / 1024**3:.1f} GB")


if __name__ == "__main__":

    main()


