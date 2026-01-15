import torch
import numpy as np
import time
import argparse
import os
import sys
import pandas as pd
from tqdm import tqdm
from torch.utils.data import DataLoader

# Ensure we can import modules from the current directory
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from model import GaussianDETR1D
from LM_torch import GaussianLMFitter, inverse_softplus, inv_sigmoid
from utils import GaussianDataset

def physical_to_raw(p, xmin, xmax, sig_min, sig_max, use_positive_amplitude):
    """
    Convert physical parameters to raw parameters for LM fitter.
    p: (N, K, 3) -> (A, mu, sigma)
    """
    r = torch.zeros_like(p)
    
    # A
    if use_positive_amplitude:
        p_A = torch.clamp(p[..., 0], min=1e-6)
        r[..., 0] = inverse_softplus(p_A)
    else:
        r[..., 0] = p[..., 0]
        
    # mu
    span_x = xmax - xmin
    val_mu = (p[..., 1] - xmin) / span_x
    val_mu = torch.clamp(val_mu, 1e-6, 1-1e-6)
    r[..., 1] = inv_sigmoid(val_mu)
    
    # sigma
    span_s = sig_max - sig_min
    val_sig = (p[..., 2] - sig_min) / span_s
    val_sig = torch.clamp(val_sig, 1e-6, 1-1e-6)
    r[..., 2] = inv_sigmoid(val_sig)
    
    return r

def run_benchmark(model, dataset, device, model_batch_size, lm_batch_size, k_max):
    # Clear cache to ensure fair comparison
    torch.cuda.empty_cache()
    
    loader = DataLoader(dataset, batch_size=model_batch_size, shuffle=False)
    
    all_spectra = []
    all_pred_params = []
    
    # --- Model Inference ---
    t_start_inference = time.time()
    try:
        with torch.no_grad():
            for batch in loader:
                spectrum = batch["spectrum"].to(device)
                if spectrum.dim() == 1: spectrum = spectrum.unsqueeze(0)
                if spectrum.dim() == 2: input_tensor = spectrum.unsqueeze(1)
                else: 
                    input_tensor = spectrum
                    spectrum = spectrum.squeeze(1)

                outputs = model(input_tensor)
                pred_params = outputs["pred_params"] # (B, K, 3)
                
                all_spectra.append(spectrum)
                all_pred_params.append(pred_params)
    except RuntimeError as e:
        if "out of memory" in str(e):
            print(f"  [OOM] Model Batch Size {model_batch_size} caused OOM during inference.")
            return None
        else:
            raise e
            
    t_end_inference = time.time()
    inference_duration = t_end_inference - t_start_inference
    
    # Concatenate
    spectrum = torch.cat(all_spectra, dim=0)
    pred_params = torch.cat(all_pred_params, dim=0)
    B, L = spectrum.shape
    
    # --- Prepare for LM ---
    pred_params_phys = pred_params.clone()
    pred_params_phys[..., 1] = pred_params[..., 1] * L # mu
    pred_params_phys[..., 2] = pred_params[..., 2] * L # sigma
    
    x_grid = torch.arange(L, device=device, dtype=torch.float32)
    xmin, xmax = 0.0, float(L)
    sig_min, sig_max = 0.5, 50.0
    
    fitter = GaussianLMFitter(x_grid, kmax=k_max, xmin=xmin, xmax=xmax, sig_min=sig_min, sig_max=sig_max, device=device)
    
    initial_guess_raw = physical_to_raw(pred_params_phys, xmin, xmax, sig_min, sig_max, use_positive_amplitude=True)
    initial_guess_raw = initial_guess_raw.view(B, -1)
    
    # --- LM Refinement ---
    t_start_lm = time.time()
    try:
        # We don't need the results for benchmark, just the execution
        _, _, _ = fitter.fit(
            spectrum, 
            initial_guess_raw, 
            batch_size=lm_batch_size,
            max_iters=50,
            verbose=False
        )
    except RuntimeError as e:
        if "out of memory" in str(e):
            print(f"  [OOM] LM Batch Size {lm_batch_size} caused OOM during refinement.")
            return None
        else:
            raise e

    t_end_lm = time.time()
    lm_duration = t_end_lm - t_start_lm
    
    return {
        "model_batch_size": model_batch_size,
        "lm_batch_size": lm_batch_size,
        "inference_time": inference_duration,
        "inference_throughput": B / inference_duration,
        "lm_time": lm_duration,
        "lm_throughput": B / lm_duration,
        "total_time": inference_duration + lm_duration,
        "total_throughput": B / (inference_duration + lm_duration)
    }

def main():
    parser = argparse.ArgumentParser(description="Benchmark Batch Sizes")
    parser.add_argument("--checkpoint", type=str, default="checkpoints/best_model.pth")
    parser.add_argument("--data_path", type=str, default="sim_data/stage1_test_5k_noblending.npz")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--k_max", type=int, default=12)
    args = parser.parse_args()
    
    device = torch.device(args.device)
    
    # Load Model (Once)
    print("Loading model...")
    model = GaussianDETR1D(K_max=args.k_max, num_decoder_layers=6).to(device)
    if os.path.exists(args.checkpoint):
        checkpoint = torch.load(args.checkpoint, map_location=device)
        if "model_state_dict" in checkpoint:
            model.load_state_dict(checkpoint["model_state_dict"])
        else:
            model.load_state_dict(checkpoint)
    model.eval()
    
    # Load Data (Once)
    print("Loading data...")
    dataset = GaussianDataset(args.data_path)
    print(f"Data size: {len(dataset)}")
    
    # Define Grid
    model_batch_sizes = [32, 64, 128, 256, 512, 1024]
    lm_batch_sizes = [512, 1024, 2048, 4096, 8192]
    
    results = []
    
    print("\nStarting Grid Search...")
    print(f"{'Model BS':<10} | {'LM BS':<10} | {'Inf Tput':<10} | {'LM Tput':<10} | {'Total Tput':<10}")
    print("-" * 60)
    
    # Since Model Inference and LM Refinement are sequential and independent in terms of batch size performance 
    # (except for memory pressure if we kept everything), we can actually optimize them separately?
    # No, because we want to see if there are any interactions or just to find the best pair.
    # Actually, Inference depends ONLY on model_batch_size.
    # LM Refinement depends ONLY on lm_batch_size.
    # So we can benchmark Inference for list of model_batch_sizes.
    # And benchmark LM for list of lm_batch_sizes.
    # Then combine them.
    # BUT, to be safe and simple, let's just run the full combinations or decoupled.
    # Decoupled is faster.
    
    # 1. Benchmark Model Inference
    print("\nPhase 1: Benchmarking Model Inference...")
    best_model_bs = model_batch_sizes[0]
    best_model_tput = 0
    model_results = {}
    
    for bs in model_batch_sizes:
        # Use a dummy LM BS just to run the function, or refactor. 
        # I'll refactor logic inside the loop to be efficient.
        
        # Clear cache
        torch.cuda.empty_cache()
        loader = DataLoader(dataset, batch_size=bs, shuffle=False)
        
        t_start = time.time()
        try:
            with torch.no_grad():
                for batch in loader:
                    spectrum = batch["spectrum"].to(device)
                    if spectrum.dim() == 1: spectrum = spectrum.unsqueeze(0)
                    if spectrum.dim() == 2: input_tensor = spectrum.unsqueeze(1)
                    else: input_tensor = spectrum
                    _ = model(input_tensor)
            
            duration = time.time() - t_start
            tput = len(dataset) / duration
            model_results[bs] = tput
            print(f"Model BS: {bs:<5} -> Tput: {tput:.2f} samples/s")
            
            if tput > best_model_tput:
                best_model_tput = tput
                best_model_bs = bs
                
        except RuntimeError as e:
            if "out of memory" in str(e):
                print(f"Model BS: {bs:<5} -> OOM")
            else:
                print(f"Model BS: {bs:<5} -> Error: {e}")
                
    print(f"Best Model Batch Size: {best_model_bs} (Tput: {best_model_tput:.2f})")
    
    # 2. Benchmark LM Refinement
    # For LM benchmark, we need the initial guess from the model. 
    # We can run inference ONCE with best model BS to get params, then benchmark LM.
    print("\nPhase 2: Preparing data for LM Benchmark...")
    # Run inference once
    loader = DataLoader(dataset, batch_size=best_model_bs, shuffle=False)
    all_spectra = []
    all_pred_params = []
    with torch.no_grad():
        for batch in loader:
            spectrum = batch["spectrum"].to(device)
            if spectrum.dim() == 1: spectrum = spectrum.unsqueeze(0)
            if spectrum.dim() == 2: input_tensor = spectrum.unsqueeze(1)
            else: input_tensor = spectrum
            outputs = model(input_tensor)
            all_spectra.append(spectrum)
            all_pred_params.append(outputs["pred_params"])
            
    spectrum = torch.cat(all_spectra, dim=0)
    pred_params = torch.cat(all_pred_params, dim=0)
    B, L = spectrum.shape
    
    # Prepare LM inputs
    pred_params_phys = pred_params.clone()
    pred_params_phys[..., 1] = pred_params[..., 1] * L
    pred_params_phys[..., 2] = pred_params[..., 2] * L
    x_grid = torch.arange(L, device=device, dtype=torch.float32)
    xmin, xmax = 0.0, float(L)
    sig_min, sig_max = 0.5, 50.0
    fitter = GaussianLMFitter(x_grid, kmax=args.k_max, xmin=xmin, xmax=xmax, sig_min=sig_min, sig_max=sig_max, device=device)
    initial_guess_raw = physical_to_raw(pred_params_phys, xmin, xmax, sig_min, sig_max, use_positive_amplitude=True)
    initial_guess_raw = initial_guess_raw.view(B, -1)
    
    print("Phase 3: Benchmarking LM Refinement...")
    best_lm_bs = lm_batch_sizes[0]
    best_lm_tput = 0
    lm_results = {}
    
    for bs in lm_batch_sizes:
        torch.cuda.empty_cache()
        t_start = time.time()
        try:
            _, _, _ = fitter.fit(
                spectrum, 
                initial_guess_raw, 
                batch_size=bs,
                max_iters=50,
                verbose=False
            )
            duration = time.time() - t_start
            tput = len(dataset) / duration
            lm_results[bs] = tput
            print(f"LM BS: {bs:<5} -> Tput: {tput:.2f} samples/s")
            
            if tput > best_lm_tput:
                best_lm_tput = tput
                best_lm_bs = bs
        except RuntimeError as e:
            if "out of memory" in str(e):
                print(f"LM BS: {bs:<5} -> OOM")
            else:
                print(f"LM BS: {bs:<5} -> Error: {e}")

    print(f"Best LM Batch Size: {best_lm_bs} (Tput: {best_lm_tput:.2f})")
    
    # Summary
    print("\n" + "="*40)
    print("Grid Search Results")
    print("="*40)
    print(f"Best Model Batch Size: {best_model_bs}")
    print(f"Best LM Batch Size:    {best_lm_bs}")
    
    # Calculate Theoretical Max Total Throughput
    # Time per sample = 1/Model_Tput + 1/LM_Tput
    time_per_sample = (1/best_model_tput) + (1/best_lm_tput)
    total_tput = 1 / time_per_sample
    print(f"Estimated Max Total Throughput: {total_tput:.2f} samples/s")
    print("="*40)

if __name__ == "__main__":
    main()
