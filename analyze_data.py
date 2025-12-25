import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

def analyze_dataset(file_path):
    print(f"Loading dataset from {file_path}...")
    data = np.load(file_path)
    
    # Extract data
    K = data['K']
    A = data['A']
    mu = data['mu']
    sigma = data['sigma']
    mask = data['mask'].astype(bool)
    max_snr = data['max_snr']
    min_snr = data['min_snr']
    
    n_samples = len(K)
    print(f"Total samples: {n_samples}")
    
    # 1. Component Count Distribution (K)
    
    active_A = A[mask]
    active_mu = mu[mask]
    active_sigma = sigma[mask]
    
    separations = []
    
    print("Calculating peak separations...")
    for i in range(n_samples):
        k_i = K[i]
        if k_i < 2:
            continue
            
        # Get active components for this sample
        current_mask = mask[i]
        current_mu = mu[i][current_mask]
        current_sigma = sigma[i][current_mask]
        
        # Calculate pairwise separations
        n_comps = len(current_mu)
        for j in range(n_comps):
            for l in range(j + 1, n_comps):
                mu1, mu2 = current_mu[j], current_mu[l]
                sigma1, sigma2 = current_sigma[j], current_sigma[l]
                
                # Distance between peaks
                dist = np.abs(mu1 - mu2)
                
                # Normalize by larger sigma
                max_sigma = max(sigma1, sigma2)
                
                if max_sigma > 0:
                    sep_sigma = dist / max_sigma
                    separations.append(sep_sigma)

    separations = np.array(separations)

    fig = plt.figure(figsize=(20, 12))
    gs = fig.add_gridspec(2, 4)

    # Component Count (K) 
    ax1 = fig.add_subplot(gs[0, 0])
    sns.histplot(K, discrete=True, stat='probability', ax=ax1, color='skyblue')
    ax1.set_title('Distribution of Component Counts (K)')
    ax1.set_xlabel('Number of Components')
    ax1.set_ylabel('Probability')

    # Amplitude (A) 
    ax2 = fig.add_subplot(gs[0, 1])
    sns.histplot(active_A, ax=ax2, kde=True, bins=50, color='orange')
    ax2.set_title('Amplitude (A) Distribution')
    ax2.set_xlabel('A')

    # Position (mu)
    ax3 = fig.add_subplot(gs[0, 2])
    sns.histplot(active_mu, ax=ax3, kde=True, bins=50, color='purple')
    ax3.set_title('Position (mu) Distribution')
    ax3.set_xlabel('mu (normalized)')

    # width (sigma)
    ax4 = fig.add_subplot(gs[0, 3])
    sns.histplot(active_sigma, ax=ax4, kde=True, bins=50, color='teal')
    ax4.set_title('Width (sigma) Distribution')
    ax4.set_xlabel('sigma (normalized)')

    # Max SNR
    ax5 = fig.add_subplot(gs[1, 0])
    sns.histplot(max_snr, ax=ax5, kde=True, bins=50, color='green')
    ax5.set_title('Max SNR Distribution')
    ax5.set_xlabel('SNR')

    # Min SNR
    ax6 = fig.add_subplot(gs[1, 1])
    sns.histplot(min_snr, ax=ax6, kde=True, bins=50, color='red')
    ax6.set_title('Min SNR Distribution')
    ax6.set_xlabel('SNR')

    # Peak Separation
    ax7 = fig.add_subplot(gs[1, 2:])
    sns.histplot(separations, kde=True, bins=100, ax=ax7, color='gray')
    ax7.set_title('Peak Separation Distribution (units of larger sigma)')
    ax7.set_xlabel('Separation (Delta mu / max_sigma)')
    ax7.set_ylabel('Count')
    ax7.set_xlim(0, max(10, np.percentile(separations, 95)) if len(separations) > 0 else 10)
    
    ax7.axvline(x=1.0, color='r', linestyle='--', label='1 sigma')
    ax7.axvline(x=2.0, color='orange', linestyle='--', label='2 sigma')
    ax7.axvline(x=3.0, color='g', linestyle='--', label='3 sigma')
    ax7.legend()

    # Save figure
    dataset_name = Path(file_path).stem
    save_path = f"./sim_data/{dataset_name}_parameter_dis.png"
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"Plot saved to {save_path}")
    
    # Print Summary Stats
    print("\n=== Dataset Statistics Summary ===")
    print(f"K (Components): Mean={np.mean(K):.2f}, Median={np.median(K)}, Min={np.min(K)}, Max={np.max(K)}")
    print(f"A (Amplitude):  Mean={np.mean(active_A):.4f}, Std={np.std(active_A):.4f}, Range=[{np.min(active_A):.4f}, {np.max(active_A):.4f}]")
    print(f"mu (Position):  Mean={np.mean(active_mu):.4f}, Std={np.std(active_mu):.4f}")
    print(f"sigma (Width):  Mean={np.mean(active_sigma):.4f}, Std={np.std(active_sigma):.4f}, Range=[{np.min(active_sigma):.4f}, {np.max(active_sigma):.4f}]")
    print(f"Max SNR:        Mean={np.mean(max_snr):.2f}, Median={np.median(max_snr):.2f}, Range=[{np.min(max_snr):.2f}, {np.max(max_snr):.2f}]")
    print(f"Min SNR:        Mean={np.mean(min_snr):.2f}, Median={np.median(min_snr):.2f}, Range=[{np.min(min_snr):.2f}, {np.max(min_snr):.2f}]")
    
    if len(separations) > 0:
        print(f"\nPeak Separation (units of larger sigma):")
        print(f"  Mean:   {np.mean(separations):.4f}")
        print(f"  Median: {np.median(separations):.4f}")
        print(f"  Min:    {np.min(separations):.4f}")
        print(f"  Max:    {np.max(separations):.4f}")
        print(f"  < 1.0 sigma: {np.mean(separations < 1.0)*100:.2f}%")
        print(f"  < 2.0 sigma: {np.mean(separations < 2.0)*100:.2f}%")
        print(f"  < 3.0 sigma: {np.mean(separations < 3.0)*100:.2f}%")

if __name__ == "__main__":
    dataset_path = "./sim_data/stage1_dataset_50k.npz"
    analyze_dataset(dataset_path)
