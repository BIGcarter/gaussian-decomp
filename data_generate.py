import os 
import numpy as np
from numpy import ndarray
import matplotlib.pyplot as plt
from typing import Dict, Tuple, Optional
from utils import gaussian_profile, log_uniform, default_config_stage1
from scipy.optimize import curve_fit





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
            sigma_chan = float(rng.uniform(cfg["sigma_min"], cfg["sigma_max"], size = 1)[0])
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
        "K_true": K_all,
        "K_sim": K_all,
        "A": A_all,
        "mu": mu_all,
        "sigma": sigma_all,
        "mask": mask_all,
        "A_sim": A_all,
        "mu_sim": mu_all,
        "sigma_sim": sigma_all,
        "mask_sim": mask_all,
        "noise": noise_all,
        "max_snr": max_snr_all,
        "min_snr": min_snr_all,
        "v": v,
    } 

    return spectra, meta



def _multi_gauss_model(x: ndarray, *p: float) -> ndarray:
    y = np.zeros_like(x, dtype=np.float64)
    for j in range(0, len(p), 3):
        A_j, mu_j, sigma_j = p[j:j+3]
        y += gaussian_profile(x, A_j, mu_j, sigma_j)
    return y

def bic_from_rss(rss: float, n: int, k: int) -> float:
    return n * np.log(rss / n) + k * np.log(n)

def fit_bic_1toK(
    x: ndarray,
    y: ndarray,
    K_fit_max: int,
    rng: np.random.Generator,
    n_restart: int = 10,
    maxfev: int = 30000,
    fit_sigma_min_chan: float = 0.5,
    fit_sigma_max_chan: float = 80.0,
):
    n = x.size
    bic = np.full((K_fit_max,), np.nan, dtype=np.float64)
    delta_bic = np.zeros((K_fit_max,), dtype=np.float64)
    best_popts = [None] * K_fit_max
    rss_list = np.full((K_fit_max,), np.nan, dtype=np.float64) # Add RSS list
    x_min, x_max = float(x.min()), float(x.max())
    n_chan = int(n)

    sigma_min = fit_sigma_min_chan / float(n_chan)
    sigma_max = fit_sigma_max_chan / float(n_chan)

    A_ub = float(max(y)*2.0)
    
    # seeds for mu, top K points
    top_idx = np.argsort(y)[-K_fit_max:]
    mu_seeds = np.sort(x[top_idx])

    def _bound_for_K(K: int): # bounds for curve_fit
        lb, ub = [], []
        for _ in range(K):
            lb += [0, x_min, sigma_min]
            ub += [A_ub, x_max, sigma_max]
        return (lb, ub)
    
    def _init_p0(K: int):  # initialize p0 for curve_fit
        ypeak = np.max(y)
        p0 = []
        for i in range(K):
            mu0 = float(mu_seeds[min(i, len(mu_seeds) - 1)])
            s0 = 0.02
            A0 = ypeak / (i+1)
            p0 += [A0, mu0, s0]
        return np.array(p0, dtype=np.float64)
    
    for K in range(1, K_fit_max+1):
        best_rss = np.inf
        best_popt = None
        lb, ub = _bound_for_K(K) # Unpack bounds
        bnb = (lb, ub)

        for _ in range(int(n_restart)):
            p0 = _init_p0(K)
            # jitter init
            p0[0::3] *= np.exp(rng.normal(0.0, 0.25, size=K))
            p0[1::3] += rng.uniform(-0.05, 0.05, size=K) # Use additive jitter with small range
            p0[2::3] *= np.exp(rng.normal(0.0, 0.35, size=K))
            
            # Clip p0 to bounds to avoid "Initial guess is outside of provided bounds"
            p0 = np.clip(p0, np.array(lb) + 1e-6, np.array(ub) - 1e-6)

            try:
                popt, _ = curve_fit(
                    _multi_gauss_model, x, y,
                    p0=p0,
                    bounds = bnb,
                    maxfev = maxfev,
                )
                y_hat = _multi_gauss_model(x, *popt)
                rss = float(np.sum((y - y_hat)**2))
                if best_rss > rss:
                    best_rss = rss
                    best_popt = popt
            except Exception as e:
                # print(f"error={e}") # Suppress error printing
                continue
        
        if best_popt is None:
            bic[K-1] = np.nan
            rss_list[K-1] = np.nan
        else:
            bic[K-1] = bic_from_rss(best_rss, n, K*3)
            best_popts[K-1] = best_popt
            rss_list[K-1] = best_rss
    
    for K in range(2, K_fit_max+1): # calc delta_bic
        b_prev, b_now = bic[K-2], bic[K-1]
        if np.isfinite(b_prev) and np.isfinite(b_now):
            delta_bic[K-1] = b_prev - b_now
        else:
            delta_bic[K-1] = 0.0
    
    return bic.astype(np.float32), delta_bic.astype(np.float32), best_popts, rss_list.astype(np.float32)

def select_K_true_parsimony(bic_1toK: ndarray, threshold: float = 10.0):
    # Select K_true by Parsimony Principle (Occam's Razor)
    # 1. Find global minimum BIC
    # 2. Find all "acceptable" models (BIC <= min_bic + threshold)
    # 3. Select the simplest model (smallest K) among acceptable ones
    
    # Ignore NaNs (failed fits)
    if np.all(np.isnan(bic_1toK)):
        return 1
        
    min_bic = np.nanmin(bic_1toK)
    
    # Find candidates where BIC is close enough to the minimum
    # Note: K corresponds to index + 1
    # np.where returns tuple of arrays, we take the first array (indices)
    candidates_idx = np.where(bic_1toK <= (min_bic + threshold))[0]
    
    if len(candidates_idx) == 0:
        # Should not happen if min_bic is from the array, but for safety
        return np.nanargmin(bic_1toK) + 1
        
    # Pick the smallest K (smallest index)
    best_idx = candidates_idx[0]
    K = best_idx + 1
    return K


default_config_stage2 = {
    "A_min": 0.1,
    "A_max": 1.0,
    "sigma_min": 5.0 / 2.355, # in channel unit
    "sigma_max": 50.0 / 2.355, # in channel unit
    "edge_k": 10, 
    "r_min": 0.2,
    "minsnr_min": 5.0,
    "minsnr_max": 10.0,
    "delta_bic_accept": 10.0,  # BIC config below
    "n_restart_fit": 5,
    "maxfev": 10000,
    "fit_sigma_min_chan": 0.5,
    "fit_sigma_max_chan": 80.0,
    "max_try_place": 100,   # prevent identical placement
    "min_mu_sep_eps": 1e-4,
    "d_min": 1.0,   # relative separation in the unit of sigma, i.e. delta mu = d * sigma
    "d_max": 2.5,
}

def generate_stage2_dataset(
    num_sample: int,
    n_chan: int = 512,
    k_max: int = 6,
    k_min_belend: int = 2,
    k_max_belend: int = 6,
    K_fit_max: Optional[int] = None,
    seed = 42,
    dataconfig: Optional[Dict[str, float]] = None,
):
    # Stage2: Blending peaks
    cfg = dict(default_config_stage2)
    if dataconfig is not None:
        cfg.update(dataconfig)
    if K_fit_max is None:
        K_fit_max = k_max_belend
    
    rng = np.random.default_rng(seed)
    v = np.linspace(0, 1.0, n_chan, dtype = np.float32)
    spectra = np.zeros((num_sample, n_chan), dtype=np.float32)

    # spetral meta data
    K_sim_all = np.zeros(num_sample, dtype=np.int32)
    A_sim_all = np.zeros((num_sample, k_max), dtype=np.float32)
    mu_sim_all = np.zeros((num_sample, k_max), dtype=np.float32)
    sigma_sim_all = np.zeros((num_sample, k_max), dtype=np.float32)
    mask_sim_all = np.zeros((num_sample, k_max), dtype=np.float32)

    noise_all = np.zeros(num_sample, dtype=np.float32)
    max_snr_all = np.zeros(num_sample, dtype=np.float32)
    min_snr_all = np.zeros(num_sample, dtype=np.float32)

    # BIC outputs 
    K_true_all = np.zeros(num_sample, dtype=np.int32)
    bic_1toK_all = np.zeros((num_sample, K_fit_max), dtype=np.float32)
    delta_bic_1toK_all = np.zeros((num_sample, K_fit_max), dtype=np.float32)
    chi2_all = np.zeros(num_sample, dtype=np.float32) # Store chi2

    # Statistical Truth (BIC-based)
    A_all = np.zeros((num_sample, k_max), dtype=np.float32)
    mu_all = np.zeros((num_sample, k_max), dtype=np.float32)
    sigma_all = np.zeros((num_sample, k_max), dtype=np.float32)
    mask_all = np.zeros((num_sample, k_max), dtype=np.float32)

    # sampling starts.
    i = 0
    
    total_rejects = 0
    
    while i < num_sample:
        if total_rejects > 100000:
             print("Warning: Too many rejections in data generation.")
             break

        K_sim = rng.integers(max(2, k_min_belend), k_max_belend + 1)

        # sample sigma in channels
        sigmas = []
        for _ in range(K_sim):
            sigma_chan = float(rng.uniform(cfg["sigma_min"], cfg["sigma_max"], size=1)[0])
            sigmas.append(sigma_chan / float(n_chan))
        sigmas = np.array(sigmas, dtype=np.float32)

        # sample A
        # Modified: Generate amplitudes independently to avoid sequential decay
        amps = rng.uniform(cfg["A_min"], cfg["A_max"], size=K_sim).astype(np.float32)
        # amps = amps/(float(np.max(amps)) + 1e-5) 

        # sample position
        sigma_max_local = np.max(sigmas)
        v_min0 = 0.0 + cfg["edge_k"] * sigma_max_local
        v_max0 = 1.0 - cfg["edge_k"] * sigma_max_local
        if v_max0 < v_min0:
            v_min0, v_max0 = 0.05, 0.95
        mus = [float(rng.uniform(v_min0, v_max0))]
        for k in range(1, K_sim):
            accepted = False
            for _ in range(cfg["max_try_place"]):
                d = float(rng.uniform(cfg["d_min"], cfg["d_max"], size=1))
                step = d * np.sqrt(sigmas[k]**2 + sigmas[k-1]**2)  # separation
                sign = -1 if rng.random() < 0.5 else 1
                mu_cand = mus[-1] + sign * step 

                vmin = v_min0 + sigmas[k]
                vmax = v_max0 - sigmas[k]
                if not (vmin <= mu_cand <= vmax):
                    continue
                
                # Check separation against ALL existing components
                # We require that the new component is at least d_min away from ALL existing components
                # Distance metric: |mu_i - mu_j| / sqrt(sigma_i^2 + sigma_j^2) >= d_min
                too_close_far = False
                for j, mu_prev in enumerate(mus):
                    # separation check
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
                # Fallback: try uniform sampling if random walk fails
                for _ in range(50): # try a few times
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
                continue

        mus = np.array(mus, dtype=np.float32)
        # sort by mu
        order = np.argsort(mus)
        mus = mus[order]
        amps = amps[order]
        sigmas = sigmas[order]

        # add noise from snr_min
        A_min_sample = np.min(amps)
        target_snr = rng.uniform(cfg["minsnr_min"], cfg["minsnr_max"])
        noise_rms = A_min_sample / target_snr
        noise = rng.normal(0, noise_rms, size=n_chan).astype(np.float32)
        clean = np.zeros_like(v, dtype=np.float32)
        for A_k, mu_k, sigma_k in zip(amps, mus, sigmas):
            clean += gaussian_profile(v, A_k, mu_k, sigma_k)
        scale_factor = float(np.max(clean))
        clean = clean / scale_factor
        y = clean + noise / scale_factor
        amps = amps / scale_factor
        noise_rms = noise_rms / scale_factor # Sync noise level
        spectra[i, :] = y

        # fill meta
        # lessson: Clear buffer first.
        A_sim_all[i, :] = 0.0
        mu_sim_all[i, :] = 0.0
        sigma_sim_all[i, :] = 0.0
        mask_sim_all[i, :] = 0.0

        K_sim_all[i] = K_sim
        A_sim_all[i, :K_sim] = amps
        mu_sim_all[i, :K_sim] = mus
        sigma_sim_all[i, :K_sim] = sigmas
        mask_sim_all[i, :K_sim] = 1.0

        noise_all[i] = noise_rms
        max_snr_all[i] = np.max(amps) / noise_rms
        min_snr_all[i] = np.min(amps) / noise_rms

        # calc BIC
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
        bic_1toK_all[i, :] = bic_1toK
        delta_bic_1toK_all[i, :] = delta_1toK
        
        # Use Parsimony BIC selection
        K_true = select_K_true_parsimony(bic_1toK, threshold=float(cfg["delta_bic_accept"]))
        
        # Reduced Chi-Square Check for Quality Control
        best_rss = rss_list[K_true-1]
        if np.isnan(best_rss):
            # should not happen, but no harm to check
            total_rejects += 1
            # print(f"Rejected: Fit failed (NaN RSS) (Total Rejects: {total_rejects})")
            continue
            
        chi2 = best_rss / (noise_rms**2)
        n_free_params = 3 * K_true
        dof = n_chan - n_free_params
        reduced_chi2 = chi2 / dof if dof > 0 else float('inf')
        
        # Reject if reduced chi2 is too high (poor fit)
        chi2_thr = 1.3
        if reduced_chi2 > chi2_thr:
            total_rejects += 1
            # print(f"Rejected: Poor fit (Reduced Chi2={reduced_chi2:.2f} > {chi2_thr:.1f}) (Total Rejects: {total_rejects})")
            continue

        # Rejection Sampling:
        if (K_sim - K_true) > 1 or (K_true > K_sim):
            total_rejects += 1
            print(f"Rejected: K_sim={K_sim}, K_true={K_true} (Total Rejects: {total_rejects})")
            continue
            
        K_true_all[i] = int(K_true)
        chi2_all[i] = reduced_chi2 
        
        # Store statistical truth
        if best_popts[K_true-1] is not None:
            popt_stat = best_popts[K_true-1]
            # popt format: [A0, mu0, s0, A1, mu1, s1, ...]
            params = []
            for k in range(K_true):
                params.append(popt_stat[k*3 : k*3+3])
            params = np.array(params)
            # sort by mu
            order_stat = np.argsort(params[:, 1])
            params = params[order_stat]
            
            # Fill into stat arrays
            num_fill = min(K_true, k_max)
            for k in range(num_fill):
                A_all[i, k] = params[k, 0]
                mu_all[i, k] = params[k, 1]
                sigma_all[i, k] = params[k, 2]
                mask_all[i, k] = 1.0
        
        i += 1
        
        if i%100==0: print(f"Sample {i}/{num_sample} generated.")

        meta: Dict[str, ndarray] = {
        "K_sim": K_sim_all,
        "K_true": K_true_all,
        "BIC_1toK": bic_1toK_all,
        "delta_BIC_1toK": delta_bic_1toK_all,

        "A": A_all,
        "mu": mu_all,
        "sigma": sigma_all,
        "mask": mask_all,
        
        "A_sim": A_sim_all,
        "mu_sim": mu_sim_all,
        "sigma_sim": sigma_sim_all,
        "mask_sim": mask_sim_all,

        "noise": noise_all,
        "max_snr": max_snr_all,
        "min_snr": min_snr_all,
        "chi2": chi2_all,
        "v": v,
    }
    

    
    return spectra, meta
                    












if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", type=str, choices=["stage1", "stage2"], default="stage1", help="Data generation stage")
    parser.add_argument("--num_sample", type=int, default=32, help="Number of samples to generate")
    parser.add_argument("--output_dir", type=str, default="./sim_data", help="Output directory")
    parser.add_argument("--prefix", type=str, default="debug_onebatch", help="Output file prefix")
    parser.add_argument("--justshow", type=str, default=None, help="Just show the sample and exit.")
    parser.add_argument("--shownum", type=int, default=10, help="Number of samples to show.")
    parser.add_argument("--visdir", type=str, default=None, help="Output directory for visualization images when using --justshow.")
    args = parser.parse_args()

    if args.justshow:
        if not os.path.exists(args.justshow):
            print(f"Error: File {args.justshow} not found.")
            exit(1)
        
        print(f"Loading data from {args.justshow} for visualization...")
        data = np.load(args.justshow)
        spectra = data["spectra"]
        param = {k: data[k] for k in data.files if k != "spectra"}
        
        num_sample = spectra.shape[0]
        num_show = min(args.shownum, num_sample)
        
        if args.visdir:
             vis_dir = args.visdir
             os.makedirs(vis_dir, exist_ok=True)
        else:
             vis_dir = os.path.dirname(args.justshow)

        vis_prefix = os.path.basename(args.justshow).replace(".npz", "")
        
        v = np.linspace(0, 1, spectra.shape[1])
        if "v" in param:
            v = param["v"]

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
            K = np.sum(param["mask"], axis=1)
            K_label = "K"
            
        k_max = param["A"].shape[1]
        colors = ['blue', 'green', 'purple', 'orange', 'cyan', 'magenta']

        print(f"Plotting {num_show} samples...")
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
            
            out_name = f"{vis_prefix}_vis_sample_{i}.png"
            plt.tight_layout()
            plt.savefig(os.path.join(vis_dir, out_name))
            plt.close()
            
        print(f"Visualization saved to {vis_dir}")
        exit(0)

    os.makedirs(args.output_dir, exist_ok=True)
    save_path = os.path.join(args.output_dir, f"{args.stage}_{args.prefix}.npz")

    if args.stage == "stage1":
        print(f"Generating Stage 1 data... ({args.num_sample} samples)")
        config_stage1 = {
            "A_min": 0.1,
            "A_max": 1.0,
            "mu_k": 1,
            "sep_k": 3,
            "edge_k": 5,
            "sigma_min": 5.0 / 2.355,
            "sigma_max": 40.0 / 2.355,
            "minsnr_min": 3.0,
            "minsnr_max": 10.0,
        }

        spectra, param = generate_stage1_dataset(
            num_sample=args.num_sample,
            n_chan=512,
            k_max=9,
            seed=5661412,
            data_config = config_stage1,
        )
        # Standardize keys for Stage 1 to match expectations if needed
        # But for now, we just save what we have.
        
    elif args.stage == "stage2":
        print(f"Generating Stage 2 data... ({args.num_sample} samples)")
        # Use default config or override
        config = {
            "A_min": 0.1,
            "A_max": 1.0,
            "sigma_min": 5.0 / 2.355, # in channel unit
            "sigma_max": 40.0 / 2.355, # in channel unit
            "edge_k": 10, 
            "r_min": 0.2,
            "minsnr_min": 4.0,
            "minsnr_max": 10.0,
            "delta_bic_accept": 10.0,  # BIC config below
            "n_restart_fit": 5,
            "maxfev": 10000,
            "fit_sigma_min_chan": 0.5,
            "fit_sigma_max_chan": 80.0,
            "max_try_place": 100,   # prevent identical placement
            "min_mu_sep_eps": 1e-4,
            "d_min": 1.5,
            "d_max": 6,
        }

        spectra, param = generate_stage2_dataset(
            num_sample=args.num_sample,
            n_chan=512,
            k_max=6,
            k_min_belend=2,
            k_max_belend=4,
            K_fit_max=6,
            seed=42,
            dataconfig = config,
        )
        
    np.savez(save_path, spectra=spectra, **param)
    print(f"Saved to {save_path}")

    # 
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
        
        # Handle K: Stage 1 uses 'K', Stage 2 uses 'K_sim' (and 'K_true')
        if "K" in param:
            K = param["K"]
        elif "K_sim" in param:
            K = param["K_sim"]
        else:
            K = np.sum(mask, axis=1)

        k_max = A.shape[1]

        A_flat = A[mask]
        mu_flat = mu[mask]
        sigma_flat = sigma[mask]
        
        vis_dir = os.path.join(args.output_dir, f"{args.stage}_vis_example")
        os.makedirs(vis_dir, exist_ok=True)

        fig, axes = plt.subplots(2, 3, figsize=(18, 10))
        fig.suptitle(f'{args.stage} Parameter Distributions')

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
        axes[1, 0].set_title('Distribution of K (Sim)')
        axes[1, 0].set_xlabel('K')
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

        # plot 2
        for i in range(min(10, args.num_sample)):
            plt.figure(figsize=(10, 6))
            v = np.linspace(0, 1, spectra.shape[1])
            plt.step(v, spectra[i], color='black', alpha=0.5, where='mid', label='Noisy Spectrum')
            
            for k in range(k_max):
                if mask[i, k]:
                    comp = gaussian_profile(v, A[i, k], mu[i, k], sigma[i, k])
                    # plt.plot(v, comp, linestyle='--', alpha=0.7, label=f'Comp {k+1}')
            
            if args.stage == "stage2" and "A_stat" in param:
                mask_stat = param["mask_stat"].astype(bool)
                for k in range(k_max):
                    if mask_stat[i, k]:
                        comp = gaussian_profile(v, param["A_stat"][i, k], param["mu_stat"][i, k], param["sigma_stat"][i, k])
                        plt.plot(v, comp, linestyle=':', linewidth=2, color='blue', alpha=0.5, label=f'Stat {k+1}' if k==0 else "")

            plt.title(f"Sample {i} (K={K[i]})")
            plt.legend()
            plt.savefig(os.path.join(vis_dir, f"sample_{i}.png"))
            plt.close()
            
    print("Done.")


