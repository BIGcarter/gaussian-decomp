
import torch
import numpy as np
import matplotlib.pyplot as plt
from torch.utils.data import Dataset, DataLoader
from scipy.optimize import linear_sum_assignment
import os
from tqdm import tqdm
import importlib.util
import time

# Reuse existing code
from utils import gaussian_profile, gaussian_profile_torch
from model import GaussianDETR1D
from LM_torch import GaussianLMFitter, inverse_softplus, inv_sigmoid

# Set random seed for reproducibility
np.random.seed(42)
torch.manual_seed(42)

def physical_to_raw(p, xmin, xmax, sig_min, sig_max, use_positive_amplitude):
    """
    Convert physical parameters to raw parameters for LM fitter.
    p: (N, K, 3) -> (A, mu, sigma)
    """
    r = torch.zeros_like(p)
    
    # A
    if use_positive_amplitude:
        # inverse softplus: log(exp(y) - 1)
        # Avoid numerical issues for very small A
        p_A = torch.clamp(p[..., 0], min=1e-6)
        r[..., 0] = inverse_softplus(p_A)
    else:
        r[..., 0] = p[..., 0]
        
    # mu
    span_x = xmax - xmin
    val_mu = (p[..., 1] - xmin) / span_x
    # Clamp to avoid nan in logit (sigmoid inverse)
    val_mu = torch.clamp(val_mu, 1e-6, 1-1e-6)
    r[..., 1] = inv_sigmoid(val_mu)
    
    # sigma
    span_s = sig_max - sig_min
    val_sig = (p[..., 2] - sig_min) / span_s
    val_sig = torch.clamp(val_sig, 1e-6, 1-1e-6)
    r[..., 2] = inv_sigmoid(val_sig)
    
    return r

def load_model(checkpoint_path: str, k_max: int = 6, device: torch.device = torch.device("cpu")):
    """Load trained model from checkpoint"""
    
    # Try to load model architecture from snapshot
    ckpt_dir = os.path.dirname(checkpoint_path)
    arch_path = os.path.join(ckpt_dir, "model_arch.py")
    
    if os.path.exists(arch_path):
        print(f"Loading model architecture from snapshot: {arch_path}")
        spec = importlib.util.spec_from_file_location("dynamic_model", arch_path)
        dynamic_model_module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(dynamic_model_module)
        GaussianDETR1D_CLS = dynamic_model_module.GaussianDETR1D
    else:
        print("Snapshot not found, using current model.py")
        GaussianDETR1D_CLS = GaussianDETR1D

    checkpoint = torch.load(checkpoint_path, map_location=device)
    
    # Infer K_max from checkpoint if possible
    state_dict = checkpoint["model_state_dict"]
    if "query_embed.weight" in state_dict:
        k_max_ckpt = state_dict["query_embed.weight"].shape[0]
        print(f"Inferred K_max from checkpoint: {k_max_ckpt}")
        k_max = k_max_ckpt
    
    # Infer num_encoder_layers and num_decoder_layers from checkpoint
    num_encoder_layers = 0
    num_decoder_layers = 0
    
    for key in state_dict.keys():
        if "transformer.encoder.layers." in key:
            try:
                # Key format: transformer.encoder.layers.X. ...
                layer_idx = int(key.split(".")[3])
                num_encoder_layers = max(num_encoder_layers, layer_idx + 1)
            except (ValueError, IndexError):
                pass
        elif "transformer.decoder.layers." in key:
            try:
                # Key format: transformer.decoder.layers.X. ...
                layer_idx = int(key.split(".")[3])
                num_decoder_layers = max(num_decoder_layers, layer_idx + 1)
            except (ValueError, IndexError):
                pass

    if num_encoder_layers == 0: 
        print("Could not infer encoder layers, defaulting to 4")
        num_encoder_layers = 4
    if num_decoder_layers == 0:
        print("Could not infer decoder layers, defaulting to 4")
        num_decoder_layers = 4
        
    print(f"Initializing model with: K_max={k_max}, Encoder Layers={num_encoder_layers}, Decoder Layers={num_decoder_layers}")
    
    model = GaussianDETR1D_CLS(K_max=k_max, num_encoder_layers=num_encoder_layers, num_decoder_layers=num_decoder_layers).to(device)
    
    model.load_state_dict(state_dict)
    model.eval()
    return model

class PaddingTestDataset(Dataset):
    def __init__(self, num_samples=1000, max_len=512, min_len=100, k_max=6):
        self.num_samples = num_samples
        self.max_len = max_len
        self.min_len = min_len
        self.k_max = k_max # Model's max K
        
    def __len__(self):
        return self.num_samples
    
    def __getitem__(self, idx):
        # 1. Determine valid length
        current_len = np.random.randint(self.min_len, self.max_len)
        
        # 2. Determine number of components (1 to 4)
        K = np.random.randint(1, 5)
        
        # 3. Generate Gaussian parameters in pixel space
        # Avoid edges
        mu_pixels = np.random.uniform(0.1 * current_len, 0.9 * current_len, K)
        # Sigma range: small enough to resolve, large enough to be visible
        sigma_pixels = np.random.uniform(2.0, current_len * 0.1, K)
        # Amplitude
        A_vals = np.random.uniform(0.1, 1.0, K)
        
        # 4. Generate Spectrum
        x = np.arange(current_len)
        spectrum = np.zeros(current_len)
        
        for i in range(K):
            spectrum += gaussian_profile(x, A_vals[i], mu_pixels[i], sigma_pixels[i])
            
        # Add some noise? User didn't explicitly ask for noise, but models usually expect it.
        # Let's add small noise to be realistic
        noise_level = 0.01
        noise = np.random.normal(0, noise_level, current_len)
        spectrum += noise
        
        # 5. Normalize to [0, 1]
        spec_min = spectrum.min()
        spec_max = spectrum.max()
        if spec_max > spec_min:
            spectrum = (spectrum - spec_min) / (spec_max - spec_min)
            # Adjust Amplitudes? No, A is relative to the peak. 
            # If we normalize the whole spectrum, the Gaussian amplitudes are scaled.
            # But the model predicts A directly. 
            # If we normalize spectrum to [0,1], the peaks will be <= 1.
            # Let's re-fit or just assume A is scaled.
            # Better approach: Generate clean Gaussians, Normalize clean sum to [0,1], then add small noise.
            # But let's follow the simpler path:
            # We need Ground Truth A to match the input spectrum.
            # If I scale spectrum, I must scale A.
            scale_factor = 1.0 / (spec_max - spec_min)
            A_vals = A_vals * scale_factor
            # Also baseline shift? usually we subtract min.
            # Let's do: spectrum = (spectrum - min) / (max - min)
            # This is complex because Gaussians sit on 0. 
            # If we just generate positive Gaussians, min is near 0 (or noise floor).
            
        # Re-generation for consistency:
        # Generate pure signal
        x = np.arange(current_len)
        pure_signal = np.zeros(current_len)
        for i in range(K):
            pure_signal += gaussian_profile(x, A_vals[i], mu_pixels[i], sigma_pixels[i])
        
        # Normalize pure signal to peak 1.0
        max_val = pure_signal.max()
        if max_val > 0:
            pure_signal /= max_val
            A_vals /= max_val
        
        # Add noise
        noise = np.random.normal(0, 0.02, current_len) # SNR ~ 50
        spectrum = pure_signal + noise
        
        # Clip to [0, 1] as per user request "归一化到0，1"
        # Usually we don't clip noise, but we scale.
        # Let's just keep it as is, it's roughly 0-1.
        
        # 6. Pad to 512
        padded_spectrum = np.zeros(self.max_len)
        padded_spectrum[:current_len] = spectrum
        
        # 7. Prepare GT parameters aligned with 512
        # mu and sigma are normalized by 512
        mu_norm = mu_pixels / self.max_len
        sigma_norm = sigma_pixels / self.max_len
        
        # Sort by mu for consistency
        indices = np.argsort(mu_norm)
        mu_norm = mu_norm[indices]
        sigma_norm = sigma_norm[indices]
        A_vals = A_vals[indices]
        
        # Create tensors
        # Padding GT to k_max
        A_gt = torch.zeros(self.k_max)
        mu_gt = torch.zeros(self.k_max)
        sigma_gt = torch.ones(self.k_max) # padding sigma with 1 usually
        mask_gt = torch.zeros(self.k_max, dtype=torch.bool)
        
        A_gt[:K] = torch.from_numpy(A_vals).float()
        mu_gt[:K] = torch.from_numpy(mu_norm).float()
        sigma_gt[:K] = torch.from_numpy(sigma_norm).float()
        mask_gt[:K] = True
        
        return {
            "spectrum": torch.from_numpy(padded_spectrum).float().unsqueeze(0), # (1, 512)
            "A": A_gt,
            "mu": mu_gt,
            "sigma": sigma_gt,
            "mask": mask_gt,
            "K": torch.tensor(K),
            "original_len": current_len
        }

def match_components(pred, target):
    """
    Match predicted components to ground truth using Hungarian algorithm.
    Cost is L1 distance of (mu).
    """
    # pred: dict of arrays (K_pred,)
    # target: dict of arrays (K_gt,)
    
    # Filter valid components
    # For pred, we use threshold or mask if available. Model outputs mask logits usually, 
    # but here we might just use A > threshold or the top K.
    # Assuming 'pred' contains raw output for all queries.
    
    # Simple matching based on position (mu)
    p_mu = pred['mu']
    t_mu = target['mu']
    
    cost_matrix = np.abs(p_mu[:, None] - t_mu[None, :])
    row_ind, col_ind = linear_sum_assignment(cost_matrix)
    
    return row_ind, col_ind

def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    # 1. Dataset
    dataset = PaddingTestDataset(num_samples=1000, max_len=512)
    dataloader = DataLoader(dataset, batch_size=32, shuffle=False)
    
    # 2. Load Model
    # Assuming path based on memory
    checkpoint_path = "./gaussian_decomp/checkpoints/best/last_model.pth" 
    if not os.path.exists(checkpoint_path):
        # Fallback to search
        print(f"Checkpoint {checkpoint_path} not found, searching...")
        found = False
        for root, dirs, files in os.walk("."):
            for f in files:
                if f.endswith(".pth"):
                    checkpoint_path = os.path.join(root, f)
                    print(f"Found checkpoint: {checkpoint_path}")
                    found = True
                    break
            if found: break
        if not found:
            print("No checkpoint found!")
            return

    model = load_model(checkpoint_path, device=device)
    
    # 3. Inference
    all_preds = {'A': [], 'mu': [], 'sigma': []}
    all_gts = {'A': [], 'mu': [], 'sigma': []}
    
    lm_preds = {'A': [], 'mu': [], 'sigma': []}
    lm_gts = {'A': [], 'mu': [], 'sigma': []}
    
    # Store some examples for plotting
    examples = []
    
    print("Running inference and LM refinement...")
    
    # LM Fitter setup
    L = 512
    x_grid = torch.arange(L, device=device, dtype=torch.float32)
    xmin, xmax = 0.0, float(L)
    sig_min, sig_max = 0.5, 50.0
    
    # We need to know K_max from model to setup LM fitter, assuming k_max used in load_model is correct
    # load_model might have updated k_max, let's retrieve it from model
    k_max_model = model.K_max
    
    fitter = GaussianLMFitter(
        x_grid=x_grid, 
        kmax=k_max_model,
        xmin=xmin, 
        xmax=xmax, 
        sig_min=sig_min, 
        sig_max=sig_max,
        device=device
    )

    with torch.no_grad():
        for i, batch in enumerate(tqdm(dataloader)):
            spectra = batch['spectrum'].to(device) # (B, 1, 512)
            B = spectra.shape[0]
            
            # Forward
            outputs = model(spectra)
            
            pred_params = outputs['pred_params'] # (B, Q, 3)
            pred_logits = outputs['pred_logits'] # (B, Q, 1) usually based on model code
            
            # Check logits shape
            if pred_logits.shape[-1] == 1:
                scores = pred_logits.sigmoid().squeeze(-1)
            else:
                # If 2 classes (bg/fg), take softmax
                prob = pred_logits.softmax(dim=-1)
                scores = prob[:, :, 0] # Assuming class 0 is object

            # --- LM Refinement ---
            # 1. Prepare initial guess
            # Model output is normalized: mu in [0, 1], sigma in [0, ?] (softplus)
            # We need to convert to pixel coordinates for LM
            pred_params_phys = pred_params.clone()
            pred_params_phys[..., 1] = pred_params[..., 1] * L # mu
            pred_params_phys[..., 2] = pred_params[..., 2] * L # sigma
            
            # Filter low confidence components for LM initialization
            prob_mask = (scores > 0.5).float().unsqueeze(-1) # (B, Q, 1)
            pred_params_phys[..., 0] = pred_params_phys[..., 0] * prob_mask[..., 0]
            
            initial_guess_raw = physical_to_raw(
                pred_params_phys, 
                xmin, xmax, sig_min, sig_max, 
                use_positive_amplitude=True
            ).view(B, -1)
            
            # 2. Run LM
            # Remove channel dim for LM: (B, 1, L) -> (B, L)
            spectrum_lm = spectra.squeeze(1) 
            
            p_fit_phys_flat, y_fit, metrics = fitter.fit(
                spectrum_lm, 
                initial_guess_raw, 
                batch_size=B,
                max_iters=20,
                verbose=False
            )
            
            # Reshape back to (B, K, 3)
            p_fit_phys = p_fit_phys_flat.view(B, k_max_model, 3)
            
            # --- Collection ---

            for j in range(B):
                # Per sample processing
                
                # Get valid ground truth
                mask_gt = batch['mask'][j]
                gt_A = batch['A'][j][mask_gt].numpy()
                gt_mu = batch['mu'][j][mask_gt].numpy()
                gt_sigma = batch['sigma'][j][mask_gt].numpy()
                
                # Get predictions (Model)
                p_scores = scores[j]
                keep = p_scores > 0.5 # Threshold
                
                if keep.sum() == 0:
                     keep_idx = torch.argmax(p_scores).unsqueeze(0)
                else:
                    keep_idx = torch.where(keep)[0]
                
                # Extract params: [A, mu, sigma] per model definition
                pred_raw = pred_params[j][keep_idx].cpu().numpy()
                p_A = pred_raw[:, 0]
                p_mu = pred_raw[:, 1]
                p_sigma = pred_raw[:, 2]
                
                # Get predictions (LM)
                lm_raw = p_fit_phys[j].cpu().numpy()
                lm_A_all = lm_raw[:, 0]
                lm_keep = lm_A_all > 1e-3 # Filter out effectively zero components
                
                lm_A = lm_raw[lm_keep, 0]
                lm_mu = lm_raw[lm_keep, 1] / L
                lm_sigma = lm_raw[lm_keep, 2] / L
                
                # Match Model Preds
                cost_matrix = np.abs(p_mu[:, None] - gt_mu[None, :])
                if cost_matrix.size > 0:
                    row_ind, col_ind = linear_sum_assignment(cost_matrix)
                    for r, c in zip(row_ind, col_ind):
                        all_preds['mu'].append(p_mu[r])
                        all_preds['sigma'].append(p_sigma[r])
                        all_preds['A'].append(p_A[r])
                        
                        all_gts['mu'].append(gt_mu[c])
                        all_gts['sigma'].append(gt_sigma[c])
                        all_gts['A'].append(gt_A[c])

                # Match LM Preds
                cost_matrix_lm = np.abs(lm_mu[:, None] - gt_mu[None, :])
                if cost_matrix_lm.size > 0:
                    row_ind, col_ind = linear_sum_assignment(cost_matrix_lm)
                    for r, c in zip(row_ind, col_ind):
                        lm_preds['mu'].append(lm_mu[r])
                        lm_preds['sigma'].append(lm_sigma[r])
                        lm_preds['A'].append(lm_A[r])
                        
                        lm_gts['mu'].append(gt_mu[c])
                        lm_gts['sigma'].append(gt_sigma[c])
                        lm_gts['A'].append(gt_A[c])
                
                # Save first 10 examples
                if len(examples) < 10:
                    examples.append({
                        'spectrum': spectra[j, 0].cpu().numpy(),
                        'orig_len': batch['original_len'][j].item(),
                        'gt': {'A': gt_A, 'mu': gt_mu, 'sigma': gt_sigma},
                        'pred': {'A': p_A, 'mu': p_mu, 'sigma': p_sigma},
                        'lm': {'A': lm_A, 'mu': lm_mu, 'sigma': lm_sigma}
                    })

    # 4. Plot Statistics
    from inference_stat import plot_kde_comparison
    print("Plotting Model Predictions vs GT...")
    plot_kde_comparison(all_preds, all_gts, save_dir="padding_test_results/model_vs_gt")
    
    print("Plotting LM Refined vs GT...")
    plot_kde_comparison(lm_preds, lm_gts, save_dir="padding_test_results/lm_vs_gt")
    
    # 5. Plot 10 Examples
    plot_examples(examples, save_dir="padding_test_results")

def plot_examples(examples, save_dir):
    os.makedirs(save_dir, exist_ok=True)
    x = np.linspace(0, 1, 512)
    
    for i, ex in enumerate(examples):
        plt.figure(figsize=(12, 6))
        
        # Plot Original Spectrum (with padding visible)
        plt.plot(x, ex['spectrum'], 'k-', alpha=0.3, label='Input Spectrum (Padded)')
        
        # Mark valid region
        valid_frac = ex['orig_len'] / 512.0
        plt.axvline(valid_frac, color='gray', linestyle='--', label='Original Length')
        
        # Plot GT Components
        gt = ex['gt']
        gt_sum = np.zeros_like(x)
        for j in range(len(gt['A'])):
            comp = gaussian_profile(x, gt['A'][j], gt['mu'][j], gt['sigma'][j])
            plt.plot(x, comp, 'g--', alpha=0.5)
            gt_sum += comp
        plt.plot(x, gt_sum, 'g-', label='GT Sum', linewidth=2)
        
        # Plot Pred Components
        pred = ex['pred']
        pred_sum = np.zeros_like(x)
        for j in range(len(pred['A'])):
            comp = gaussian_profile(x, pred['A'][j], pred['mu'][j], pred['sigma'][j])
            plt.plot(x, comp, 'r:', alpha=0.5)
            pred_sum += comp
        plt.plot(x, pred_sum, 'r:', label='Pred Sum', linewidth=2)
        
        # Plot LM Components
        lm = ex['lm']
        lm_sum = np.zeros_like(x)
        for j in range(len(lm['A'])):
            comp = gaussian_profile(x, lm['A'][j], lm['mu'][j], lm['sigma'][j])
            plt.plot(x, comp, 'b--', alpha=0.5)
            lm_sum += comp
        plt.plot(x, lm_sum, 'b--', label='LM Sum', linewidth=1.5)
        
        plt.legend()
        plt.title(f"Sample {i}: Original Len {ex['orig_len']}")
        plt.savefig(f"{save_dir}/sample_{i}.png")
        plt.close()
    print(f"Saved example plots to {save_dir}")

if __name__ == "__main__":
    main()
