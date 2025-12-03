import torch
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from torch.utils.data import DataLoader

from model import GaussianFitter1DCNN
from utils import GaussianMixtureSpectrumDataset
from loss import gaussian_mixture_reconstruct

import time 


def load_model(checkpoint_path: str, n_chan: int = 256, k_max: int = 5, device: torch.device = torch.device("cpu")):
    """Load trained model from checkpoint"""
    model = GaussianFitter1DCNN(n_chan=n_chan, k_max=k_max).to(device)
    
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    
    print(f"Model loaded from {checkpoint_path}")
    print(f"Trained epoch: {checkpoint.get('epoch', 'unknown')}")
    print(f"Best test loss: {checkpoint.get('test_loss', 'unknown'):.4f}")
    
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
    noise_level: float,
    sample_idx: int,
    component_probabilities: np.ndarray = None,
    save_dir: str = "inference_results"
):
    """Plot original spectrum, Gaussian components, and reconstructed spectrum"""
    
    # Create save directory
    Path(save_dir).mkdir(exist_ok=True)
    
    plt.figure(figsize=(12, 8))
    
    # Plot original spectrum
    plt.subplot(2, 1, 1)
    n_channels = len(original_spectrum)
    x = np.linspace(0, 1, n_channels)
    
    plt.step(x, original_spectrum, 'k-', linewidth=2, label='Original Spectrum', alpha=0.8)
    plt.xlabel('Frequency Channel')
    plt.ylabel('Intensity')
    plt.title(f'Sample {sample_idx}: Original Spectrum (Noise Level: {noise_level:.4f})')
    plt.grid(True, alpha=0.3)
    plt.legend()
    
    # Plot Gaussian components and reconstruction
    plt.subplot(2, 1, 2)
    
    # Plot original spectrum again for comparison
    plt.step(x, original_spectrum, 'k--', linewidth=1, label='Original Spectrum', alpha=0.6)
    
    # Plot individual Gaussian components
    colors = ['red', 'blue', 'green', 'orange', 'purple']
    for i, component in enumerate(gaussian_components):
        if i < len(colors):
            # Include probability in label if available
            label = f'Gaussian {i+1}'
            if component_probabilities is not None and i < len(component_probabilities):
                label += f' (p={component_probabilities[i]:.2f})'
            plt.plot(x, component, color=colors[i], linewidth=1.5, 
                    label=label, alpha=0.7)
    
    # Plot reconstructed spectrum
    plt.plot(x, reconstructed_spectrum, 'magenta', linewidth=2, 
            label='Reconstructed Spectrum', alpha=0.8)
    
    plt.xlabel('Frequency Channel')
    plt.ylabel('Intensity')
    plt.grid(True, alpha=0.3)
    plt.legend()
    
    plt.tight_layout()
    
    # Save figure
    save_path = f"{save_dir}/sample_{sample_idx:04d}_decomposition.png"
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    
    print(f"Saved decomposition plot: {save_path}")


def run_inference(
    model: GaussianFitter1DCNN,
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
            
            # 显示GPU内存使用情况（每10个batch）
            if batch_idx % 10 == 0 and torch.cuda.is_available():
                print(f"\nBatch {batch_idx}:")
                print(f"  GPU内存已用: {torch.cuda.memory_allocated() / 1024**3:.1f} GB")
                print(f"  GPU内存缓存: {torch.cuda.memory_reserved() / 1024**3:.1f} GB")
                print(f"  当前batch大小: {batch_size}")
            
            # Forward pass
            outputs = model(spectrum)
            
            # Calculate reconstruction
            v = torch.linspace(0.0, 1.0, spectrum.shape[1], device=device).unsqueeze(0)
            reconstructed = gaussian_mixture_reconstruct(
                outputs["A_hat"], outputs["mu_hat"], outputs["sigma_hat"], v
            )
            
            # Calculate loss - reshape noise to match spectrum dimensions
            eps = 1e-12
            noise_reshaped = noise.view(batch_size, 1)  # Reshape from [B] to [B, 1]
            chi2_loss = ((spectrum - reconstructed) ** 2 / (noise_reshaped ** 2 + eps)).mean()
            test_losses.append(chi2_loss.item())
            
            # Plot every plot_interval samples
            if batch_idx % plot_interval == 0:
                # Process all samples in this batch
                n_channels = spectrum.shape[1]
                x = torch.linspace(0.0, 1.0, n_channels, device=device)
                
                for sample_in_batch in range(batch_size):
                    sample_idx = batch_idx * test_loader.batch_size + sample_in_batch
                    
                    # Extract parameters for this sample
                    A_hat = outputs["A_hat"][sample_in_batch].cpu().numpy()
                    mu_hat = outputs["mu_hat"][sample_in_batch].cpu().numpy()
                    sigma_hat = outputs["sigma_hat"][sample_in_batch].cpu().numpy()
                    p_hat = outputs["p_hat"][sample_in_batch].cpu().numpy()
                    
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
                    original = spectrum[sample_in_batch].cpu().numpy()
                    reconstructed_np = reconstructed[sample_in_batch].cpu().numpy()
                    noise_level = noise[sample_in_batch].item()
                    
                    # plot_decomposition_results(
                    #     original, reconstructed_np, gaussian_components, 
                    #     noise_level, sample_idx, component_probs, save_dir
                    # )
    
    avg_test_loss = np.mean(test_losses)
    print(f"\nAverage test loss: {avg_test_loss:.4f}")
    print(f"Total samples processed: {len(test_loader.dataset)}")
    print(f"Visualizations saved to: {save_dir}/")
    
    return avg_test_loss


def main():
    # Configuration
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    # 详细的GPU使用状态检查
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
    
    # Dataset parameters (should match training)
    n_chan = 256
    k_max = 5
    batch_size = 256
    
    # Paths
    # checkpoint_path = "checkpoints/best_chi2_only.pt"
    checkpoint_path = "checkpoints/best_chi2_paramloss_bce.pt"
    
    # Load test dataset
    print("Loading test dataset...")
    test_set_path = "./sim_data/testing_1k.npz"
    test_set = GaussianMixtureSpectrumDataset(test_set_path)
    test_loader = DataLoader(test_set, batch_size=batch_size, shuffle=False)
    
    # Load model
    print("Loading model...")
    model = load_model(checkpoint_path, n_chan=n_chan, k_max=k_max, device=device)
    
    # Run inference
    print("Running inference...")
    since = time.time()
    avg_loss = run_inference(model, test_loader, device, plot_interval=25, save_dir="infer_chi2_paramloss_bce")
    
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


