import os 
import numpy as np
from numpy import ndarray
import matplotlib.pyplot as plt
from typing import Dict, Tuple, Optional
from utils import gaussian_profile, log_uniform, default_config_stage1





def generate_stage1_dataset(
    num_sample: int,
    n_chan: int = 512,
    k_max: int = 6,
    seed: Optional[int] = 42,
    data_config: Optional[Dict[str, float]] = None
) -> Tuple[ndarray, Dict[str, ndarray]]:

    if data_config is None:
        cfg = default_config_stage1
    else:
        cfg = {**default_config_stage1, **data_config}

    rng = np.random.default_rng(seed)
    v = np.linspace(0, 1, n_chan, dtype = np.float32)
    spectra = np.zeros((num_sample, n_chan), dtype = np.float32)
    K_all   = np.zeros(num_sample, dtype = np.int32)
    A_all   = np.zeros((num_sample, k_max), dtype = np.float32)
    mu_all  = np.zeros((num_sample, k_max), dtype = np.float32)
    sigma_all = np.zeros((num_sample, k_max), dtype = np.float32)
    mask_all  = np.zeros((num_sample, k_max), dtype = np.float32)
    noise_all = np.zeros(num_sample, dtype = np.float32)
    max_snr_all = np.zeros(num_sample, dtype = np.float32)
    min_snr_all = np.zeros(num_sample, dtype = np.float32)

    for i in range(num_sample):
        K = rng.integers(1, k_max + 1)
        peak_mus = []
        peak_sigmas = []
        peak_amps = []
        max_try_mu = 30

        for k in range(K):
            sigma_chan = float(log_uniform(cfg["sigma_min"], cfg["sigma_max"], rng=rng, size = 1)[0])
            sigma = sigma_chan / float(n_chan)
            v_min = 0.0 + cfg["edge_k"]*sigma
            v_max = 1.0 - cfg["edge_k"]*sigma

            accepted = False

            for _ in range(max_try_mu):
                mu_candidate = rng.uniform(v_min, v_max)
                if all(
                    abs(mu_candidate - mu_j) >= cfg["sep_k"] * max(sigma, sigma_j)
                    for mu_j, sigma_j in zip(peak_mus, peak_sigmas)
                ):
                    accepted = True
                    break
            if not accepted:
                continue
            
            A = rng.uniform(cfg["A_min"], cfg["A_max"])
            peak_mus.append(mu_candidate)
            peak_sigmas.append(sigma)
            peak_amps.append(A)
        
        peak_amps /= np.max(peak_amps)
        A_min_sample = float(np.min(peak_amps))
        target_snr = rng.uniform(cfg["minsnr_min"], cfg["minsnr_max"])
        noise_rms = A_min_sample / target_snr

        clean_spectrum = np.zeros_like(v, dtype=np.float32)
        for mu_k, sigma_k, A_k in zip(peak_mus, peak_sigmas, peak_amps):
            clean_spectrum += gaussian_profile(v, A_k, mu_k, sigma_k)
        noise = rng.normal(0.0, noise_rms, size = n_chan)
        spectra[i, :] = clean_spectrum + noise
        
        # Sort by mu
        peak_mus_array = np.array(peak_mus)
        peak_sigmas_array = np.array(peak_sigmas)
        peak_amps_array = np.array(peak_amps)
        order = np.argsort(peak_mus_array)
        peak_mus_sorted = peak_mus_array[order]
        peak_sigmas_sorted = peak_sigmas_array[order]
        peak_amps_sorted = peak_amps_array[order]

        K = len(peak_mus_sorted)
        K_all[i] = K
        A_all[i, :K] = peak_amps_sorted
        mu_all[i, :K] = peak_mus_sorted
        sigma_all[i, :K] = peak_sigmas_sorted
        mask_all[i, :K] = True
        noise_all[i] = noise_rms
        
        # Calculate max and min SNR for this spectrum
        if K > 0:
            max_snr_all[i] = np.max(peak_amps_sorted) / noise_rms
            min_snr_all[i] = np.min(peak_amps_sorted) / noise_rms
        else:
            max_snr_all[i] = 0.0
            min_snr_all[i] = 0.0

    meta: Dict[str, ndarray] = {
        "K": K_all,
        "A": A_all,
        "mu": mu_all,
        "sigma": sigma_all,
        "mask": mask_all,
        "noise": noise_all,
        "max_snr": max_snr_all,
        "min_snr": min_snr_all,
        "v": v,
    } 

    return spectra, meta







if __name__ == "__main__":
    # Generate a dataset
    # spectra, param = generate_gaussian_mixture_dataset(
    #     num_sample=5000,
    #     n_chan=256,
    #     k_max=5,
    #     seed=42,
    # )
    
    # generate stage1 dataset

    config_stage1 = {
        "A_min": 0.1,
        "A_max": 1.0,
        "mu_k": 1,
        "sep_k": 4,
        "edge_k": 10,
        "sigma_min": 3.0 / 2.355,
        "sigma_max": 20.0 / 2.355,
        "minsnr_min": 5.0,
        "minsnr_max": 10.0,
    }

    spectra, param = generate_stage1_dataset(
        num_sample=5000,
        n_chan=512,
        k_max=6,
        seed=42,
        data_config = config_stage1,
    )
    np.savez("./sim_data/stage1_dataset_testing_5k.npz", spectra=spectra, **param)


    data = np.load("./sim_data/stage1_dataset_testing_5k.npz")
    spectra = data["spectra"]
    param = {k: data[k] for k in data.files if k != "spectra"}

    # --- Plot 1: Parameter Distributions ---
    A = param["A"]
    mu = param["mu"]
    sigma = param["sigma"]
    K = param["K"]
    mask = param["mask"].astype(bool)
    max_snr = param["max_snr"]
    min_snr = param["min_snr"]

    k_max = 6

    A_flat = A[mask]
    mu_flat = mu[mask]
    sigma_flat = sigma[mask]

    os.makedirs("./sim_data/stage1_data_example", exist_ok=True)

    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    fig.suptitle('Parameter Distributions')

    axes[0, 0].hist(A_flat, bins=50, color='skyblue', edgecolor='black')
    axes[0, 0].set_title('Distribution of A')
    axes[0, 0].set_xlabel('A')
    axes[0, 0].set_ylabel('Frequency')

    axes[0, 1].hist(mu_flat, bins=50, color='salmon', edgecolor='black')
    axes[0, 1].set_title('Distribution of mu')
    axes[0, 1].set_xlabel('mu')
    axes[0, 1].set_ylabel('Frequency')

    axes[0, 2].hist(sigma_flat, bins=50, color='lightgreen', edgecolor='black')
    axes[0, 2].set_title('Distribution of sigma')
    axes[0, 2].set_xlabel('sigma')
    axes[0, 2].set_ylabel('Frequency')

    axes[1, 0].hist(K, bins=range(1, k_max + 2), align='left', rwidth=0.8, color='plum', edgecolor='black')
    axes[1, 0].set_title('Distribution of K')
    axes[1, 0].set_xlabel('K (Number of Components)')
    axes[1, 0].set_ylabel('Frequency')
    axes[1, 0].set_xticks(range(1, k_max + 1))

    axes[1, 1].hist(max_snr, bins=50, color='gold', edgecolor='black')
    axes[1, 1].set_title('Distribution of Max SNR')
    axes[1, 1].set_xlabel('Max SNR')
    axes[1, 1].set_ylabel('Frequency')

    axes[1, 2].hist(min_snr, bins=50, color='orange', edgecolor='black')
    axes[1, 2].set_title('Distribution of Min SNR')
    axes[1, 2].set_xlabel('Min SNR')
    axes[1, 2].set_ylabel('Frequency')

    plt.tight_layout(rect=[0, 0.03, 1, 0.95])
    plt.savefig("./sim_data/stage1_data_example/parameter_distributions_testing.png")

    pick = 10
    for i in range(pick):
        idx = np.random.randint(0, spectra.shape[0])
        y = spectra[idx]
        A_i = param["A"][idx]
        mu_i = param["mu"][idx]
        sigma_i = param["sigma"][idx]
        mask_i = param["mask"][idx].astype(bool)
        n_chan = y.shape[0]
        v = np.linspace(0, 1, n_chan)

        plt.figure(figsize=(12, 7))
        
        true_spectrum = np.zeros_like(v)
        for k in range(A_i.shape[0]):
            if mask_i[k]:
                comp = gaussian_profile(v, A_i[k], mu_i[k], sigma_i[k])
                true_spectrum += comp
                plt.plot(v, comp, '--', label=f"Component {k+1}")

        plt.plot(v, true_spectrum, color='red', linewidth=2, label="True Spectrum")
        plt.step(v, y, color='black', linewidth=1, label=f"Noisy Spectrum (Index: {idx})")
        
        plt.xlabel("v")
        plt.ylabel("Intensity")
        plt.legend()
        # plt.show()
        plt.savefig(f"./sim_data/stage1_data_example/show_noisy_spectrum_testing_{i}.png")


