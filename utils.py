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

def log_uniform(
    low: float,
    high: float,
    size: int = 256,
    rng: Optional[np.random.Generator] = None,
) -> np.array:
    """
    Generate samples from a log-uniform distribution.

    Parameters
    ----------
    low : float
        Lower bound of the distribution (must be > 0).
    high : float
        Upper bound of the distribution (must be > low).
    size : int, optional
        Number of samples to generate, by default 256.
    rng : Optional[np.random.Generator], optional
        NumPy random generator instance. If None, a new default generator is used.

    Returns
    -------
    np.array
        Array of shape (size,) containing the generated samples.
    """
    if rng is None:
        rng = np.random.default_rng()
    log_low, log_high = np.log(low), np.log(high)
    u = rng.uniform(0.0, 1.0, size=size)
    return np.exp(log_low + (log_high - log_low) * u)


class GaussianMixtureSpectrumDataset(Dataset):
    def __init__(self, data_file: str):
        super().__init__()
        data = np.load(data_file)
        self.spectra = torch.from_numpy(data["spectra"]).float()
        self.A = torch.from_numpy(data["A"]).float()
        self.mu = torch.from_numpy(data["mu"]).float()
        self.sigma = torch.from_numpy(data["sigma"]).float()
        self.mask = torch.from_numpy(data["mask"]).bool()
        self.K = torch.from_numpy(data["K"]).long()
        self.noise = torch.from_numpy(data["noise"]).float()

        self.num_samples = self.spectra.shape[0]
        self.n_chan = self.spectra.shape[1]
        self.k_max = self.A.shape[1]


    def __len__(self):
        return self.num_samples
    
    def __getitem__(self, idx: int):
        return {
            "spectrum": self.spectra[idx],
            "A": self.A[idx],
            "mu": self.mu[idx],
            "sigma": self.sigma[idx],
            "mask": self.mask[idx],
            "K": self.K[idx],
            "noise": self.noise[idx],
        }


class Stage1Dataset(Dataset):
    """
    Dataset class for stage1 generated data with max_snr and min_snr fields.
    Based on generate_stage1_dataset() output structure.
    """
    def __init__(self, data_file: str):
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
        self.K = torch.from_numpy(data["K"]).long()
        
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
    Create a Stage1Dataset with optional SNR filtering.
    
    Args:
        data_file: Path to the .npz data file
        min_snr_threshold: Minimum SNR threshold for filtering (default: 0.0)
        max_snr_threshold: Maximum SNR threshold for filtering (default: inf)
    
    Returns:
        Stage1Dataset instance
    """
    dataset = Stage1Dataset(data_file)
    
    if min_snr_threshold > 0.0 or max_snr_threshold < float('inf'):
        # Apply SNR filtering
        valid_indices = []
        for i in range(len(dataset)):
            item = dataset[i]
            max_snr = item["max_snr"].item()
            if min_snr_threshold <= max_snr <= max_snr_threshold:
                valid_indices.append(i)
        
        # Create filtered dataset
        filtered_dataset = Stage1Dataset.__new__(Stage1Dataset)
        filtered_dataset.spectra = dataset.spectra[valid_indices]
        filtered_dataset.A = dataset.A[valid_indices]
        filtered_dataset.mu = dataset.mu[valid_indices]
        filtered_dataset.sigma = dataset.sigma[valid_indices]
        filtered_dataset.mask = dataset.mask[valid_indices]
        filtered_dataset.K = dataset.K[valid_indices]
        filtered_dataset.noise = dataset.noise[valid_indices]
        filtered_dataset.max_snr = dataset.max_snr[valid_indices]
        filtered_dataset.min_snr = dataset.min_snr[valid_indices]
        filtered_dataset.v = dataset.v
        filtered_dataset.num_samples = len(valid_indices)
        filtered_dataset.k_max = dataset.k_max
        filtered_dataset.n_chan = dataset.n_chan
        
        return filtered_dataset
    
    return dataset


def split_stage1_dataset(dataset: Stage1Dataset, train_ratio: float = 0.8, 
                        val_ratio: float = 0.1, random_seed: int = 42):
    """
    Split Stage1Dataset into train/validation/test sets with SNR-aware splitting.
    
    Args:
        dataset: Stage1Dataset instance
        train_ratio: Proportion for training set
        val_ratio: Proportion for validation set
        random_seed: Random seed for reproducibility
    
    Returns:
        Tuple of (train_dataset, val_dataset, test_dataset)
    """
    import torch
    from torch.utils.data import Subset
    
    torch.manual_seed(random_seed)
    
    total_size = len(dataset)
    train_size = int(total_size * train_ratio)
    val_size = int(total_size * val_ratio)
    test_size = total_size - train_size - val_size
    
    # Create random indices
    indices = torch.randperm(total_size).tolist()
    
    train_indices = indices[:train_size]
    val_indices = indices[train_size:train_size + val_size]
    test_indices = indices[train_size + val_size:]
    
    # Create subsets
    train_dataset = Subset(dataset, train_indices)
    val_dataset = Subset(dataset, val_indices)
    test_dataset = Subset(dataset, test_indices)
    
    # Print split statistics
    def get_snr_stats(indices):
        max_snrs = [dataset[i]["max_snr"].item() for i in indices]
        return {
            "count": len(indices),
            "max_snr_mean": np.mean(max_snrs),
            "max_snr_std": np.std(max_snrs),
            "max_snr_range": (np.min(max_snrs), np.max(max_snrs))
        }
    
    print(f"Dataset split statistics:")
    print(f"Train: {get_snr_stats(train_indices)}")
    print(f"Val: {get_snr_stats(val_indices)}")
    print(f"Test: {get_snr_stats(test_indices)}")
    
    return train_dataset, val_dataset, test_dataset

