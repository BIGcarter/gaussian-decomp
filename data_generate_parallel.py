import os 
import sys

# Single thread usage. 
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"

import numpy as np
from numpy import ndarray
import matplotlib.pyplot as plt
from typing import Dict, Optional
from utils import gaussian_profile, log_uniform
import multiprocessing as mp
from joblib import Parallel, delayed
import time

import warnings
warnings.filterwarnings('ignore')

from data_generate import (
    default_config_stage2, 
    fit_bic_1toK, 
    select_K_true_parsimony,
)

def generate_single_sample_stage2(
    seed_offset: int,
    base_seed: int,
    cfg: Dict[str, float],
    n_chan: int,
    k_max: int,
    k_min_belend: int,
    k_max_belend: int,
    K_fit_max: int,
) -> Dict:
    """
    Generate a single sample for Stage 2.
    Returns a dictionary containing spectrum and all meta data for this sample.
    """
    rng = np.random.default_rng(base_seed + seed_offset)
    K_sim = rng.integers(max(2, k_min_belend), k_max_belend + 1)

    # sample sigma in channels
    sigmas = []
    for _ in range(K_sim):
        sigma_chan = float(log_uniform(cfg["sigma_min"], cfg["sigma_max"], rng=rng, size=1)[0])
        sigmas.append(sigma_chan / float(n_chan))
    sigmas = np.array(sigmas, dtype=np.float32)

    # sample A
    amps = rng.uniform(cfg["A_min"], cfg["A_max"], size=K_sim).astype(np.float32)

    # sample position
    sigma_max_local = np.max(sigmas)
    v_min0 = 0.0 + cfg["edge_k"] * sigma_max_local
    v_max0 = 1.0 - cfg["edge_k"] * sigma_max_local
    if v_max0 < v_min0:
        v_min0, v_max0 = 0.05, 0.95
    mus = [float(rng.uniform(v_min0, v_max0))]
    
    for k in range(1, K_sim):
        accepted = False
        for _ in range(int(cfg["max_try_place"])):
            d = float(rng.uniform(cfg["d_min"], cfg["d_max"]))
            step = d * np.sqrt(sigmas[k]**2 + sigmas[k-1]**2)  # separation
            sign = -1 if rng.random() < 0.5 else 1
            mu_cand = mus[-1] + sign * step 

            vmin = v_min0 + sigmas[k]
            vmax = v_max0 - sigmas[k]
            if not (vmin <= mu_cand <= vmax):
                continue
            
            too_close_far = False
            for j, mu_prev in enumerate(mus):
                sep_metric = abs(mu_cand - mu_prev) / np.sqrt(sigmas[k]**2 + sigmas[j]**2)
                if sep_metric < cfg["d_min"] or sep_metric > cfg["d_max"]:
                    too_close_far = True
                    break
            
            if too_close_far:
                continue

            mus.append(mu_cand)
            accepted = True
            break
        
        if not accepted:
            # fallback
            for _ in range(50):
                mu_cand = float(rng.uniform(v_min0, v_max0))
                too_close = False
                for j, mu_prev in enumerate(mus):
                        sep_metric = abs(mu_cand - mu_prev) / np.sqrt(sigmas[k]**2 + sigmas[j]**2)
                        if sep_metric < cfg["d_min"]:
                            too_close = True
                            break
                if not too_close:
                    mus.append(mu_cand)
                    accepted = True
                    break
            if not accepted:
                    mus.append(mu_cand) 
    
    mus = np.array(mus, dtype=np.float32)
    
    # Sort by mu
    order = np.argsort(mus)
    mus = mus[order]
    amps = amps[order]
    sigmas = sigmas[order]

    # Add noise
    A_min_sample = np.min(amps)
    target_snr = rng.uniform(cfg["minsnr_min"], cfg["minsnr_max"])
    noise_rms = A_min_sample / target_snr
    noise = rng.normal(0, noise_rms, size=n_chan).astype(np.float32)
    
    v = np.linspace(0, 1.0, n_chan, dtype=np.float32)
    clean = np.zeros_like(v, dtype=np.float32)
    for A_k, mu_k, sigma_k in zip(amps, mus, sigmas):
        clean += gaussian_profile(v, A_k, mu_k, sigma_k)
        
    scale_factor = float(np.max(clean))
    clean = clean / scale_factor
    y = clean + noise / scale_factor
    amps = amps / scale_factor
    noise_rms = noise_rms / scale_factor
    
    # 2. Perform Statistical Inference (BIC)
    bic_1toK, delta_1toK, best_popts, rss_list = fit_bic_1toK(
        v,
        y.astype(np.float64),
        K_fit_max=K_fit_max,
        rng=rng,
        n_restart=int(cfg["n_restart_fit"]),
        maxfev=int(cfg["maxfev"]),
        fit_sigma_min_chan=float(cfg["fit_sigma_min_chan"]),
        fit_sigma_max_chan=float(cfg["fit_sigma_max_chan"]),
    )
    
    K_true = select_K_true_parsimony(bic_1toK, threshold=float(cfg["delta_bic_accept"]))
    
    # QC
    best_rss = rss_list[K_true-1]
    if np.isnan(best_rss):
        return None # reject invalid sample, just in case
        
    chi2 = best_rss / (noise_rms**2)
    n_free_params = 3 * K_true
    dof = n_chan - n_free_params
    reduced_chi2 = chi2 / dof if dof > 0 else float('inf')
    
    chi2_thr = 1.3
    if reduced_chi2 > chi2_thr:
        return None # reject cases hard to fit

    if (K_sim - K_true) > 1 or (K_true > K_sim):
        # print(f"Rejected: K_sim={K_sim}, K_true={K_true}")
        return None # Reject statistically indistinguishable cases
        
    A_stat = np.zeros(k_max, dtype=np.float32)
    mu_stat = np.zeros(k_max, dtype=np.float32)
    sigma_stat = np.zeros(k_max, dtype=np.float32)
    mask_stat = np.zeros(k_max, dtype=np.float32)
    
    if best_popts[K_true-1] is not None:
        popt_stat = best_popts[K_true-1]
        params = []
        for k in range(K_true):
            params.append(popt_stat[k*3 : k*3+3])
        params = np.array(params)
        # sort by mu
        order_stat = np.argsort(params[:, 1])
        params = params[order_stat]
        
        num_fill = min(K_true, k_max)
        for k in range(num_fill):
            A_stat[k] = params[k, 0]
            mu_stat[k] = params[k, 1]
            sigma_stat[k] = params[k, 2]
            mask_stat[k] = 1.0

    # Pack things up  (physical parameters)
    A_sim = np.zeros(k_max, dtype=np.float32)
    mu_sim = np.zeros(k_max, dtype=np.float32)
    sigma_sim = np.zeros(k_max, dtype=np.float32)
    mask_sim = np.zeros(k_max, dtype=np.float32)
    
    num_fill_sim = min(K_sim, k_max)
    A_sim[:num_fill_sim] = amps[:num_fill_sim]
    mu_sim[:num_fill_sim] = mus[:num_fill_sim]
    sigma_sim[:num_fill_sim] = sigmas[:num_fill_sim]
    mask_sim[:num_fill_sim] = 1.0

    return {
        "spectrum": y.astype(np.float32),
        "K_sim": int(K_sim),
        "K_true": int(K_true),
        "BIC_1toK": bic_1toK.astype(np.float32),
        "delta_BIC_1toK": delta_1toK.astype(np.float32),
        "A": A_stat,
        "mu": mu_stat,
        "sigma": sigma_stat,
        "mask": mask_stat,
        "A_sim": A_sim,
        "mu_sim": mu_sim,
        "sigma_sim": sigma_sim,
        "mask_sim": mask_sim,
        "noise": float(noise_rms),
        "max_snr": float(np.max(amps) / noise_rms),
        "min_snr": float(np.min(amps) / noise_rms),
        "chi2": float(reduced_chi2),
        "v": v
    }

def generate_stage2_dataset_parallel(
    num_sample: int,
    n_chan: int = 512,
    k_max: int = 6,
    k_min_belend: int = 2,
    k_max_belend: int = 6,
    K_fit_max: Optional[int] = None,
    seed = 42,
    dataconfig: Optional[Dict[str, float]] = None,
    n_jobs: int = -1
):
    print(f"Generating Stage 2 data in parallel with {n_jobs} jobs...")
    
    cfg = dict(default_config_stage2)
    if dataconfig is not None:
        cfg.update(dataconfig)
    if K_fit_max is None:
        K_fit_max = k_max_belend
        
    valid_samples = []
    current_seed_offset = 0
    batch_size = max(100, num_sample // (mp.cpu_count() * 2)) 
    estimated_needed = num_sample * 2 
    
    while len(valid_samples) < num_sample:
        needed = num_sample - len(valid_samples)
        batch_to_gen = int(needed * 1.5) # Generate 1.5x what we need
        batch_to_gen = max(batch_to_gen, 100) # Minimum batch
        
        print(f"Generating batch of {batch_to_gen} candidates (Need {needed} more)...")
        
        # Use return_as="generator" to yield results as they complete
        # This requires joblib >= 1.0.0
        results_gen = Parallel(n_jobs=n_jobs, return_as="generator")(
            delayed(generate_single_sample_stage2)(
                seed_offset=current_seed_offset + i,
                base_seed=seed,
                cfg=cfg,
                n_chan=n_chan,
                k_max=k_max,
                k_min_belend=k_min_belend,
                k_max_belend=k_max_belend,
                K_fit_max=K_fit_max
            ) for i in range(batch_to_gen)
        )
        
        current_seed_offset += batch_to_gen
        
        # Filter None results
        for res in results_gen:
            if res is not None:
                valid_samples.append(res)
                # Print progress every 10%
                if len(valid_samples) % (max(1, num_sample // 10)) == 0:
                     print(f"Progress: {len(valid_samples)}/{num_sample} ({len(valid_samples)/num_sample*100:.1f}%)")
                if len(valid_samples) >= num_sample:
                    break
        
        print(f"Batch finished. Total valid: {len(valid_samples)}/{num_sample}")

    # Truncate to exact number
    valid_samples = valid_samples[:num_sample]
    
    # Aggregate results
    print("Aggregating results...")
    spectra = np.stack([s["spectrum"] for s in valid_samples])
    
    # Initialize meta arrays
    meta = {
        "K_sim": np.zeros(num_sample, dtype=np.int32),
        "K_true": np.zeros(num_sample, dtype=np.int32),
        "BIC_1toK": np.zeros((num_sample, K_fit_max), dtype=np.float32),
        "delta_BIC_1toK": np.zeros((num_sample, K_fit_max), dtype=np.float32),
        "A": np.zeros((num_sample, k_max), dtype=np.float32),
        "mu": np.zeros((num_sample, k_max), dtype=np.float32),
        "sigma": np.zeros((num_sample, k_max), dtype=np.float32),
        "mask": np.zeros((num_sample, k_max), dtype=np.float32),
        "A_sim": np.zeros((num_sample, k_max), dtype=np.float32),
        "mu_sim": np.zeros((num_sample, k_max), dtype=np.float32),
        "sigma_sim": np.zeros((num_sample, k_max), dtype=np.float32),
        "mask_sim": np.zeros((num_sample, k_max), dtype=np.float32),
        "noise": np.zeros(num_sample, dtype=np.float32),
        "max_snr": np.zeros(num_sample, dtype=np.float32),
        "min_snr": np.zeros(num_sample, dtype=np.float32),
        "chi2": np.zeros(num_sample, dtype=np.float32),
        "v": valid_samples[0]["v"]
    }
    
    for i, s in enumerate(valid_samples):
        meta["K_sim"][i] = s["K_sim"]
        meta["K_true"][i] = s["K_true"]
        meta["BIC_1toK"][i] = s["BIC_1toK"]
        meta["delta_BIC_1toK"][i] = s["delta_BIC_1toK"]
        meta["A"][i] = s["A"]
        meta["mu"][i] = s["mu"]
        meta["sigma"][i] = s["sigma"]
        meta["mask"][i] = s["mask"]
        meta["A_sim"][i] = s["A_sim"]
        meta["mu_sim"][i] = s["mu_sim"]
        meta["sigma_sim"][i] = s["sigma_sim"]
        meta["mask_sim"][i] = s["mask_sim"]
        meta["noise"][i] = s["noise"]
        meta["max_snr"][i] = s["max_snr"]
        meta["min_snr"][i] = s["min_snr"]
        meta["chi2"][i] = s["chi2"]
        
    return spectra, meta

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--num_sample", type=int, default=None, help="Number of samples to generate")
    parser.add_argument("--output_dir", type=str, default="./sim_data", help="Output directory")
    parser.add_argument("--prefix", type=str, default="stage2_parallel", help="Output file prefix")
    parser.add_argument("--n_jobs", type=int, default=-1, help="Number of parallel jobs")
    parser.add_argument("--add_number", type=int, default=0, help="Number of samples to add to existing file")
    parser.add_argument("--seed", type=int, default=42, help="Base random seed")
    parser.add_argument("--check", default=False, action="store_true", help="List the info of the existing dataset")
    args = parser.parse_args()

    
    os.makedirs(args.output_dir, exist_ok=True)
    save_path = os.path.join(args.output_dir, f"{args.prefix}.npz")

    if args.check:
        dataset = np.load(save_path)
        print(f"Dataset info: {dataset.files}")
        print(f"Number of samples: {dataset['spectra'].shape[0]}")
        print(f"Number of channels: {dataset['spectra'].shape[1]}")
        sys.exit(0)
    
    assert args.num_sample is not None or args.add_number > 0, "Please specify --num_sample or --add_number"

    
    start_time = time.time()
    
    # Stage 2 Config
    config = {
        "A_min": 0.1,
        "A_max": 1.0,
        "sigma_min": 5.0 / 2.355, 
        "sigma_max": 40.0 / 2.355,
        "edge_k": 10, 
        "r_min": 0.2,
        "minsnr_min": 4.0,
        "minsnr_max": 10.0,
        "delta_bic_accept": 10.0,
        "n_restart_fit": 5,
        "maxfev": 10000,
        "fit_sigma_min_chan": 0.5,
        "fit_sigma_max_chan": 80.0,
        "max_try_place": 100,
        "min_mu_sep_eps": 1e-4,
        "d_min": 1.5,
        "d_max": 6,
    }

    # num_sample and base_seed
    num_to_generate = args.num_sample
    base_seed = args.seed
    existing_data = None

    if args.add_number > 0:
        if os.path.exists(save_path):
            print(f"Loading existing data from {save_path} to append {args.add_number} samples...")
            existing_data = np.load(save_path)
            num_existing = existing_data["spectra"].shape[0]
            print(f"Existing samples: {num_existing}")
            num_to_generate = args.add_number
            base_seed = args.seed + num_existing 
        else:
            print(f"Warning: File {save_path} not found. Ignoring --add_number and generating {args.num_sample} new samples.")
            args.add_number = 0

    spectra, param = generate_stage2_dataset_parallel(
        num_sample=num_to_generate,
        n_chan=512,
        k_max=6,
        k_min_belend=2,
        k_max_belend=4,
        K_fit_max=6,
        seed=base_seed,
        dataconfig=config,
        n_jobs=args.n_jobs
    )
    
    if args.add_number > 0 and existing_data is not None:
        print("Merging with existing data...")
        spectra = np.concatenate([existing_data["spectra"], spectra], axis=0)
        
        new_param = {}
        for key in param:
            if key in existing_data:
                if isinstance(param[key], np.ndarray):
                    if param[key].shape[1:] == existing_data[key].shape[1:]:
                         new_param[key] = np.concatenate([existing_data[key], param[key]], axis=0)
                    else:
                         print(f"Warning: Shape mismatch for key {key}. Skipping merge for this key.")
                else:
                    new_param[key] = param[key]
            else:
                 new_param[key] = param[key]
        
        if "v" in existing_data:
            new_param["v"] = existing_data["v"]
            
        param = new_param
        total_samples = spectra.shape[0]
        print(f"Total samples after merge: {total_samples}")
    
    np.savez(save_path, spectra=spectra, **param)
    end_time = time.time()
    
    print(f"Generated/Added {num_to_generate} samples in {end_time - start_time:.2f} seconds.")
    print(f"Saved to {save_path}")

    print("Plotting validation figures...")
    data = np.load(save_path)
    spectra = data["spectra"]
    param = {k: data[k] for k in data.files if k != "spectra"}

    # plot 1
    if "A" in param:
        A = param["A"]
        mu = param["mu"]
        sigma = param["sigma"]
        mask = param["mask"].astype(bool)
        
        # Handle K
        if "K_true" in param:
             K = param["K_true"]
             K_label = "K_true"
        elif "K" in param:
            K = param["K"]
            K_label = "K"
        elif "K_sim" in param:
            K = param["K_sim"]
            K_label = "K_sim"
        else:
            K = np.sum(mask, axis=1)
            K_label = "K"

        k_max = A.shape[1]
        colors = ['blue', 'green', 'purple', 'orange', 'cyan', 'magenta']

        A_flat = A[mask]
        mu_flat = mu[mask]
        sigma_flat = sigma[mask]
        
        vis_dir = os.path.join(args.output_dir, f"{args.prefix}_vis_example")
        os.makedirs(vis_dir, exist_ok=True)

        fig, axes = plt.subplots(2, 3, figsize=(18, 10))
        fig.suptitle(f'{args.prefix} Parameter Distributions')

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
        axes[1, 0].set_title(f'Distribution of {K_label}')
        axes[1, 0].set_xlabel(K_label)
        axes[1, 0].set_ylabel('Frequency')
        
        if "max_snr" in param:
             axes[1, 1].hist(param["max_snr"], bins=50, color='gold', edgecolor='black')
             axes[1, 1].set_title('Distribution of Max SNR')
        
        if "min_snr" in param:
             axes[1, 2].hist(param["min_snr"], bins=50, color='orange', edgecolor='black')
             axes[1, 2].set_title('Distribution of Min SNR')

        plt.tight_layout()
        plt.savefig(os.path.join(vis_dir, "parameter_distributions.png"))
        plt.close()

        # plot 2: Individual Samples
        num_show = min(10, args.num_sample)
        print(f"Plotting {num_show} samples...")
        
        v = np.linspace(0, 1, spectra.shape[1])
        if "v" in param:
            v = param["v"]

        for i in range(num_show):
            fig, (ax_up, ax_down) = plt.subplots(2, 1, figsize=(10, 8), sharex=True)
            
            spectrum = spectra[i]
            
            # GT (Simulation Truth)
            ax_up.step(v, spectrum, color='black', alpha=0.3, where='mid', label='Noisy Spectrum', linewidth=1.5)
            
            # Use A_sim for upper plot if available, otherwise A
            if "A_sim" in param:
                 mask_sim = param["mask_sim"][i].astype(bool)
                 A_sim = param["A_sim"][i]
                 mu_sim = param["mu_sim"][i]
                 sigma_sim = param["sigma_sim"][i]
                 K_val = param["K_sim"][i] if "K_sim" in param else K[i]
                 K_lab = "K_sim" if "K_sim" in param else K_label
            else:
                 mask_sim = param["mask"][i].astype(bool)
                 A_sim = param["A"][i]
                 mu_sim = param["mu"][i]
                 sigma_sim = param["sigma"][i]
                 K_val = K[i]
                 K_lab = K_label

            clean_sum = np.zeros_like(v)
            comp_idx = 0
            for k in range(k_max):
                if mask_sim[k]:
                    comp = gaussian_profile(v, A_sim[k], mu_sim[k], sigma_sim[k])
                    clean_sum += comp
                    ax_up.plot(v, comp, linestyle='--', alpha=0.7, color=colors[comp_idx % len(colors)], label=f'Sim {comp_idx+1}')
                    comp_idx += 1
            
            ax_up.plot(v, clean_sum, color='red', alpha=0.5, linewidth=1.5, linestyle=':', label='Sim Sum')
            ax_up.set_title(f'Sample {i} (Sim GT): {K_lab}={K_val}')
            ax_up.legend(loc='upper right', fontsize='small', ncol=2)
            
            # low plot (Statistical / Training Target)
            ax_down.step(v, spectrum, color='black', alpha=0.3, where='mid', label='Noisy Spectrum', linewidth=1.5)
            
            # Plot A (Training Target)
            mask_stat = param["mask"][i].astype(bool)
            A_stat = param["A"][i]
            mu_stat = param["mu"][i]
            sigma_stat = param["sigma"][i]
            
            stat_sum = np.zeros_like(v)
            comp_idx_stat = 0
            for k in range(k_max):
                if mask_stat[k]:
                    comp = gaussian_profile(v, A_stat[k], mu_stat[k], sigma_stat[k])
                    stat_sum += comp
                    ax_down.plot(v, comp, linestyle='-', alpha=0.7, color=colors[comp_idx_stat % len(colors)], label=f'Target {comp_idx_stat+1}')
                    comp_idx_stat += 1
            
            ax_down.plot(v, stat_sum, color='blue', alpha=0.5, linewidth=1.5, linestyle='-.', label='Target Sum')
            
            # Add BIC Info Box
            if "BIC_1toK" in param:
                bic_vals = param['BIC_1toK'][i]
                bic_strs = []
                for k_idx, val in enumerate(bic_vals):
                    if np.isfinite(val):
                        bic_strs.append(f"K={k_idx+1}: {val:.1f}")
                bic_text = "BIC:\n" + "\n".join(bic_strs)
                props = dict(boxstyle='round', facecolor='wheat', alpha=0.5)
                ax_down.text(0.02, 0.95, bic_text, transform=ax_down.transAxes, fontsize=8, verticalalignment='top', bbox=props)
                
            if "K_true" in param:
                title_str = f'Sample {i} (Target/Stat): K_true={param["K_true"][i]}'
                if "chi2" in param:
                        title_str += f', Chi2={param["chi2"][i]:.2f}'
                ax_down.set_title(title_str)
            else:
                ax_down.set_title(f'Sample {i} (Target)')

            ax_down.legend(loc='upper right', fontsize='small', ncol=2)
            
            out_name = f"{args.prefix}_vis_sample_{i}.png"
            plt.tight_layout()
            plt.savefig(os.path.join(vis_dir, out_name))
            plt.close()
            
    print("Done.")
