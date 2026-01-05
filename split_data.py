
import numpy as np
import os
from pathlib import Path

def sample_and_save(input_path, output_path, sample_size, seed=42):
    print(f"Processing {input_path}...")
    if not os.path.exists(input_path):
        print(f"Error: File not found: {input_path}")
        return

    data = np.load(input_path)
    total_samples = data['spectra'].shape[0]
    print(f"  Total samples: {total_samples}")
    
    if total_samples < sample_size:
        print(f"  Warning: Requested {sample_size} samples but only {total_samples} available. Taking all.")
        sample_size = total_samples
    
    # Set seed for reproducibility
    rng = np.random.default_rng(seed)
    indices = rng.choice(total_samples, size=sample_size, replace=False)
    indices.sort() # Keep original order roughly
    
    # Create new dictionary for sampled data
    sampled_data = {}
    for key in data.files:
        try:
            # Check if the array has the same length as total_samples (first dimension)
            if data[key].shape[0] == total_samples:
                sampled_data[key] = data[key][indices]
            else:
                # If not (e.g., metadata like 'v' axis which is 512), keep it as is
                sampled_data[key] = data[key]
        except Exception as e:
            print(f"    Skipping key '{key}' due to error: {e}")
            sampled_data[key] = data[key]
        
    # Save
    np.savez(output_path, **sampled_data)
    print(f"  Saved {sample_size} samples to {output_path}")

def main():
    # Task 1: Stage 1 - 5k samples
    input_s1 = "/home/maixf/code/astro_dl/gaussian_decomp/sim_data/stage1_50k_noblending.npz"
    output_s1 = "/home/maixf/code/astro_dl/gaussian_decomp/sim_data/stage1_val_5k.npz"
    sample_and_save(input_s1, output_s1, 5000)

    # Task 2: Stage 2 - 2k samples
    input_s2 = "/home/maixf/code/astro_dl/gaussian_decomp/sim_data/stage2_20k_blending.npz"
    output_s2 = "/home/maixf/code/astro_dl/gaussian_decomp/sim_data/stage2_val_2k.npz"
    sample_and_save(input_s2, output_s2, 2000)

if __name__ == "__main__":
    main()
