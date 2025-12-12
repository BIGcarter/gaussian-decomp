import numpy as np
import matplotlib.pyplot as plt
import os

def check_dataset_stats(name, path):
    print(f"--- Checking {name} ({path}) ---")
    if not os.path.exists(path):
        print(f"File not found: {path}")
        return None
    
    data = np.load(path)
    print(f"Keys: {list(data.keys())}")
    
    spectra = data['spectra']
    print(f"Spectra shape: {spectra.shape}")
    print(f"Spectra mean: {np.mean(spectra):.4f}, std: {np.std(spectra):.4f}")
    print(f"Spectra min: {np.min(spectra):.4f}, max: {np.max(spectra):.4f}")
    
    # Check parameters
    A = data['A']
    mu = data['mu']
    sigma = data['sigma']
    mask = data['mask'].astype(bool)
    
    # Filter only valid components
    A_valid = A[mask]
    mu_valid = mu[mask]
    sigma_valid = sigma[mask]
    
    print(f"Valid Components: {len(A_valid)}")
    print(f"A: mean={np.mean(A_valid):.4f}, std={np.std(A_valid):.4f}, range=[{np.min(A_valid):.4f}, {np.max(A_valid):.4f}]")
    print(f"mu: mean={np.mean(mu_valid):.4f}, std={np.std(mu_valid):.4f}, range=[{np.min(mu_valid):.4f}, {np.max(mu_valid):.4f}]")
    print(f"sigma: mean={np.mean(sigma_valid):.4f}, std={np.std(sigma_valid):.4f}, range=[{np.min(sigma_valid):.4f}, {np.max(sigma_valid):.4f}]")
    
    # Check noise/SNR if available
    if 'max_snr' in data:
        max_snr = data['max_snr']
        print(f"Max SNR: mean={np.mean(max_snr):.4f}, range=[{np.min(max_snr):.4f}, {np.max(max_snr):.4f}]")

    return {
        "spectra_mean": np.mean(spectra),
        "A_mean": np.mean(A_valid),
        "mu_mean": np.mean(mu_valid),
        "sigma_mean": np.mean(sigma_valid)
    }

def main():
    # Adjusted paths to be relative to where the script is likely run or absolute
    # Assuming running from project root:
    train_path = "gaussian_decomp/sim_data/stage1_dataset_50k.npz"
    test_path = "gaussian_decomp/sim_data/stage1_dataset_testing_5k.npz"
    
    stats_train = check_dataset_stats("Train", train_path)
    print("\n")
    stats_test = check_dataset_stats("Test", test_path)
    
    if stats_train and stats_test:
        print("\n--- Comparison ---")
        for key in stats_train:
            diff = abs(stats_train[key] - stats_test[key])
            rel_diff = diff / (abs(stats_train[key]) + 1e-9)
            print(f"{key}: Train={stats_train[key]:.4f}, Test={stats_test[key]:.4f}, Rel Diff={rel_diff:.4%}")

if __name__ == "__main__":
    main()
