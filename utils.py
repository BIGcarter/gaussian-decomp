import numpy as np 
import torch 
from torch.utils.data import Dataset
from typing import Optional, Union, Tuple


def gaussian_profile(
    v: np.array,
    A: float,
    mu: float,
    sigma: float,
    eps: float = 1e-12
) -> np.array:
    return A * np.exp(-(v - mu)**2 / (2 * (sigma**2 + eps)))

def gaussian_profile_torch(
    v: torch.Tensor,
    A: torch.Tensor,
    mu: torch.Tensor,
    sigma: torch.Tensor,
    eps: float = 1e-12
) -> torch.Tensor:
    return A * torch.exp(-(v - mu)**2 / (2 * (sigma**2 + eps)))

def calculate_overlap_ratio(
    mu: np.ndarray,
    sigma: np.ndarray,
    mask: np.ndarray = None
) -> float:
    """
    Calculate the maximum pairwise overlap ratio for a set of Gaussian components.
    Overlap between i and j is approximated by: exp(- (mu_i - mu_j)^2 / (2 * (sigma_i^2 + sigma_j^2)))
    
    Args:
        mu: [K] array of positions
        sigma: [K] array of widths
        mask: [K] boolean mask of active components (optional)
        
    Returns:
        float: Maximum overlap ratio (0.0 to 1.0). Returns 0.0 if K < 2.
    """
    if mask is not None:
        mu = mu[mask]
        sigma = sigma[mask]
    
    K = len(mu)
    if K < 2:
        return 0.0
    
    max_overlap = 0.0
    # Vectorized computation of pairwise differences
    # mu_diff: (K, K)
    mu_diff = mu[:, None] - mu[None, :]
    # sigma_sq_sum: (K, K)
    sigma_sq_sum = sigma[:, None]**2 + sigma[None, :]**2
    
    # Calculate overlap matrix
    # Avoid division by zero (though sigma should be positive)
    overlap_matrix = np.exp(- (mu_diff**2) / (2 * sigma_sq_sum + 1e-9))
    
    # Fill diagonal with 0 to ignore self-overlap
    np.fill_diagonal(overlap_matrix, 0.0)
    
    return float(np.max(overlap_matrix))


def log_uniform(
    low: float,
    high: float,
    size: int = 256,
    rng: Optional[np.random.Generator] = None,
) -> np.array:
    if rng is None:
        rng = np.random.default_rng()
    log_low, log_high = np.log(low), np.log(high)
    u = rng.uniform(0.0, 1.0, size=size)
    return np.exp(log_low + (log_high - log_low) * u)


class GaussianDataset(Dataset):
    # dataset combines stage1 and stage2 data
    def __init__(self, data_file: str, fixed_k: int = None):
        super().__init__()
        data = np.load(data_file)
        
        # Core spectral data
        self.spectra = torch.from_numpy(data["spectra"]).float()
        self.n_chan = self.spectra.shape[1]
        
        # Gaussian parameters
        self.A = torch.from_numpy(data["A"]).float()
        self.mu = torch.from_numpy(data["mu"]).float()
        self.sigma = torch.from_numpy(data["sigma"]).float()
        self.mask = torch.from_numpy(data["mask"]).bool()
        
        current_k = self.A.shape[1]
        if fixed_k is not None and fixed_k > current_k:
            # Pad parameters
            pad_size = fixed_k - current_k
            self.A = torch.cat([self.A, torch.zeros(len(self.A), pad_size)], dim=1)
            self.mu = torch.cat([self.mu, torch.zeros(len(self.mu), pad_size)], dim=1)
            self.sigma = torch.cat([self.sigma, torch.ones(len(self.sigma), pad_size)], dim=1) # sigma padding with 1 (arbitrary, but safer)
            self.mask = torch.cat([self.mask, torch.zeros(len(self.mask), pad_size, dtype=torch.bool)], dim=1)
            self.k_max = fixed_k
        else:
            self.k_max = current_k

        if "K_true" in data:
            self.K = torch.from_numpy(data["K_true"]).long()
        elif "K" in data:
            self.K = torch.from_numpy(data["K"]).long()
        elif "K_sim" in data:
            self.K = torch.from_numpy(data["K_sim"]).long()
        else:
            self.K = self.mask.sum(dim=1).long()
        
        # Load simulated parameters if available
        if "A_sim" in data:
            self.A_sim = torch.from_numpy(data["A_sim"]).float()
            self.mu_sim = torch.from_numpy(data["mu_sim"]).float()
            self.sigma_sim = torch.from_numpy(data["sigma_sim"]).float()
            self.mask_sim = torch.from_numpy(data["mask_sim"]).bool()
            
            # Pad Sim params if needed
            current_k_sim = self.A_sim.shape[1]
            if fixed_k is not None and fixed_k > current_k_sim:
                pad_size = fixed_k - current_k_sim
                self.A_sim = torch.cat([self.A_sim, torch.zeros(len(self.A_sim), pad_size)], dim=1)
                self.mu_sim = torch.cat([self.mu_sim, torch.zeros(len(self.mu_sim), pad_size)], dim=1)
                self.sigma_sim = torch.cat([self.sigma_sim, torch.ones(len(self.sigma_sim), pad_size)], dim=1)
                self.mask_sim = torch.cat([self.mask_sim, torch.zeros(len(self.mask_sim), pad_size, dtype=torch.bool)], dim=1)
        else:
            # Fallback for old data or Stage 1 where Sim = Target
            self.A_sim = self.A
            self.mu_sim = self.mu
            self.sigma_sim = self.sigma
            self.mask_sim = self.mask
            
        if "K_sim" in data:
             self.K_sim = torch.from_numpy(data["K_sim"]).long()
        else:
             self.K_sim = self.K


        # Noise and SNR information
        self.noise = torch.from_numpy(data["noise"]).float()
        self.max_snr = torch.from_numpy(data["max_snr"]).float()
        self.min_snr = torch.from_numpy(data["min_snr"]).float()
        
        # Velocity axis (if present)
        self.v = torch.from_numpy(data["v"]).float() if "v" in data else None
        
        self.num_samples = self.spectra.shape[0]
        self.k_max = self.A.shape[1]

    def __len__(self):
        return self.num_samples
    
    def __getitem__(self, idx: int):
        """Return a dictionary with all data for one spectrum."""
        item = {
            "spectrum": self.spectra[idx],
            "A": self.A[idx],
            "mu": self.mu[idx],
            "sigma": self.sigma[idx],
            "mask": self.mask[idx],
            "K": self.K[idx],
            "noise": self.noise[idx],
            "max_snr": self.max_snr[idx],
            "min_snr": self.min_snr[idx],
            "A_sim": self.A_sim[idx],
            "mu_sim": self.mu_sim[idx],
            "sigma_sim": self.sigma_sim[idx],
            "mask_sim": self.mask_sim[idx],
            "K_sim": self.K_sim[idx],
        }
        
        if self.v is not None:
            item["v"] = self.v
            
        return item
    
    def get_snr_stats(self):
        """Get SNR statistics across the dataset."""
        return {
            "max_snr_mean": self.max_snr.mean().item(),
            "max_snr_std": self.max_snr.std().item(),
            "min_snr_mean": self.min_snr.mean().item(),
            "min_snr_std": self.min_snr.std().item(),
            "snr_range_mean": (self.max_snr - self.min_snr).mean().item(),
        }

class GaussianDatasetGPU(Dataset):
    # dataset combines stage1 and stage2 data
    # Pre-loads all data to GPU for faster training
    def __init__(self, data_file: str, device: torch.device, fixed_k: int = None):
        super().__init__()
        print(f"Loading {data_file} to {device}...")
        data = np.load(data_file)
        
        # Core spectral data
        self.spectra = torch.from_numpy(data["spectra"]).float().to(device)
        self.n_chan = self.spectra.shape[1]
        
        # Gaussian parameters
        self.A = torch.from_numpy(data["A"]).float().to(device)
        self.mu = torch.from_numpy(data["mu"]).float().to(device)
        self.sigma = torch.from_numpy(data["sigma"]).float().to(device)
        self.mask = torch.from_numpy(data["mask"]).bool().to(device)
        
        current_k = self.A.shape[1]
        if fixed_k is not None and fixed_k > current_k:
            # Pad parameters
            pad_size = fixed_k - current_k
            self.A = torch.cat([self.A, torch.zeros(len(self.A), pad_size, device=device)], dim=1)
            self.mu = torch.cat([self.mu, torch.zeros(len(self.mu), pad_size, device=device)], dim=1)
            self.sigma = torch.cat([self.sigma, torch.ones(len(self.sigma), pad_size, device=device)], dim=1)
            self.mask = torch.cat([self.mask, torch.zeros(len(self.mask), pad_size, dtype=torch.bool, device=device)], dim=1)
            self.k_max = fixed_k
        else:
            self.k_max = current_k

        if "K_true" in data:
            self.K = torch.from_numpy(data["K_true"]).long().to(device)
        elif "K" in data:
            self.K = torch.from_numpy(data["K"]).long().to(device)
        elif "K_sim" in data:
            self.K = torch.from_numpy(data["K_sim"]).long().to(device)
        else:
            self.K = self.mask.sum(dim=1).long().to(device)
        
        # Load simulated parameters if available
        if "A_sim" in data:
            self.A_sim = torch.from_numpy(data["A_sim"]).float().to(device)
            self.mu_sim = torch.from_numpy(data["mu_sim"]).float().to(device)
            self.sigma_sim = torch.from_numpy(data["sigma_sim"]).float().to(device)
            self.mask_sim = torch.from_numpy(data["mask_sim"]).bool().to(device)
            
            # Pad Sim params if needed
            current_k_sim = self.A_sim.shape[1]
            if fixed_k is not None and fixed_k > current_k_sim:
                pad_size = fixed_k - current_k_sim
                self.A_sim = torch.cat([self.A_sim, torch.zeros(len(self.A_sim), pad_size, device=device)], dim=1)
                self.mu_sim = torch.cat([self.mu_sim, torch.zeros(len(self.mu_sim), pad_size, device=device)], dim=1)
                self.sigma_sim = torch.cat([self.sigma_sim, torch.ones(len(self.sigma_sim), pad_size, device=device)], dim=1)
                self.mask_sim = torch.cat([self.mask_sim, torch.zeros(len(self.mask_sim), pad_size, dtype=torch.bool, device=device)], dim=1)
        else:
            # Fallback for old data or Stage 1 where Sim = Target
            self.A_sim = self.A
            self.mu_sim = self.mu
            self.sigma_sim = self.sigma
            self.mask_sim = self.mask
            
        if "K_sim" in data:
             self.K_sim = torch.from_numpy(data["K_sim"]).long().to(device)
        else:
             self.K_sim = self.K

        # Noise and SNR information
        self.noise = torch.from_numpy(data["noise"]).float().to(device)
        self.max_snr = torch.from_numpy(data["max_snr"]).float().to(device)
        self.min_snr = torch.from_numpy(data["min_snr"]).float().to(device)
        
        # Velocity axis (if present)
        self.v = torch.from_numpy(data["v"]).float().to(device) if "v" in data else None
        
        self.num_samples = self.spectra.shape[0]
        self.k_max = self.A.shape[1]

    def __len__(self):
        return self.num_samples
    
    def __getitem__(self, idx: int):
        """Return a dictionary with all data for one spectrum. 
           Data is ALREADY on GPU.
        """
        item = {
            "spectrum": self.spectra[idx],
            "A": self.A[idx],
            "mu": self.mu[idx],
            "sigma": self.sigma[idx],
            "mask": self.mask[idx],
            "K": self.K[idx],
            "noise": self.noise[idx],
            "max_snr": self.max_snr[idx],
            "min_snr": self.min_snr[idx],
            "A_sim": self.A_sim[idx],
            "mu_sim": self.mu_sim[idx],
            "sigma_sim": self.sigma_sim[idx],
            "mask_sim": self.mask_sim[idx],
            "K_sim": self.K_sim[idx],
        }
        
        if self.v is not None:
            item["v"] = self.v
            
        return item



default_config = {
    "sigma_min": 1.0 / 2.355,
    "sigma_max": 50.0 / 2.355,
    "A_min": 0.1,
    "A_max": 1.5,
    "mu_min": 0.05,
    "mu_max": 0.95,
    "noise_min": 0.005,
    "noise_max": 0.05,
}

# Curriculum learning
# Stage 1: Only distinguishable gaussian components

default_config_stage1 = {
    "A_min": 0.1,
    "A_max": 1.0,
    "mu_k": 1,
    "sep_k": 2,
    "edge_k": 1,
    "sigma_min": 3.0 / 2.355,
    "sigma_max": 20.0 / 2.355,
    "minsnr_min": 3.0,
    "minsnr_max": 5.0,
}


def create_stage1_dataset(data_file: str, min_snr_threshold: float = 0.0, max_snr_threshold: float = float('inf')):
    """
    Create a GaussianDataset with optional SNR filtering.
    
    Args:
        data_file: Path to the .npz data file
        min_snr_threshold: Minimum SNR threshold for filtering (default: 0.0)
        max_snr_threshold: Maximum SNR threshold for filtering (default: inf)
    
    Returns:
        GaussianDataset instance
    """
    dataset = GaussianDataset(data_file)
    
    if min_snr_threshold > 0.0 or max_snr_threshold < float('inf'):
        # Apply SNR filtering
        valid_indices = []
        for i in range(len(dataset)):
            item = dataset[i]
            max_snr = item["max_snr"].item()
            if min_snr_threshold <= max_snr <= max_snr_threshold:
                valid_indices.append(i)
        
        # Create filtered dataset
        filtered_dataset = GaussianDataset.__new__(GaussianDataset)
        filtered_dataset.spectra = dataset.spectra[valid_indices]
        filtered_dataset.A = dataset.A[valid_indices]
        filtered_dataset.mu = dataset.mu[valid_indices]
        filtered_dataset.sigma = dataset.sigma[valid_indices]
        filtered_dataset.mask = dataset.mask[valid_indices]
        filtered_dataset.K = dataset.K[valid_indices]
        
        # Sim params
        filtered_dataset.A_sim = dataset.A_sim[valid_indices]
        filtered_dataset.mu_sim = dataset.mu_sim[valid_indices]
        filtered_dataset.sigma_sim = dataset.sigma_sim[valid_indices]
        filtered_dataset.mask_sim = dataset.mask_sim[valid_indices]
        filtered_dataset.K_sim = dataset.K_sim[valid_indices]
        
        filtered_dataset.noise = dataset.noise[valid_indices]
        filtered_dataset.max_snr = dataset.max_snr[valid_indices]
        filtered_dataset.min_snr = dataset.min_snr[valid_indices]
        filtered_dataset.v = dataset.v
        filtered_dataset.num_samples = len(valid_indices)
        filtered_dataset.k_max = dataset.k_max
        filtered_dataset.n_chan = dataset.n_chan
        
        return filtered_dataset
    
    return dataset




