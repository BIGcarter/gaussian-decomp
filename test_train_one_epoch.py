import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from train import train_one_epoch
from model import GaussianSpliter1D
import numpy as np

def test_train_one_epoch():
    # Mock data configuration
    B = 4
    n_chan = 512
    k_max = 6
    device = torch.device("cpu") # Use CPU for simple testing
    
    # Create mock data
    spectrum = torch.randn(B, 1, n_chan)
    A = torch.randn(B, k_max)
    mu = torch.randn(B, k_max)
    sigma = torch.abs(torch.randn(B, k_max))
    mask = torch.ones(B, k_max).bool()
    K = torch.tensor([k_max]*B).long()
    noise = torch.randn(B)
    
    # Create a mock dataset and dataloader
    # We need a custom dataset or just a list of dicts, 
    # but DataLoader expects a Dataset or list. 
    # Let's make a simple list of dicts to simulate the Dataset output
    
    class MockDataset(torch.utils.data.Dataset):
        def __len__(self):
            return B * 2 # 2 batches
        
        def __getitem__(self, idx):
            return {
                "spectrum": spectrum[0], # Reuse same data
                "A": A[0],
                "mu": mu[0],
                "sigma": sigma[0],
                "mask": mask[0],
                "K": K[0],
                "noise": noise[0]
            }
            
    dataset = MockDataset()
    dataloader = DataLoader(dataset, batch_size=B)
    
    # Initialize model and optimizer
    model = GaussianSpliter1D(in_chs=1, k_max=k_max).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    
    # Prepare arguments
    x_grid = torch.linspace(0.0, 1.0, n_chan).to(device)
    loss_weight = {
        "weight_chi2": 1.0,
        "weight_paramloss": 0.5,
        "weight_bce": 0.5,
        "weight_sparse_penalty": 0.5,
        "w_A": 1.0,
        "w_mu": 1.0,
        "w_sigma": 1.0,
    }
    
    print("Starting train_one_epoch test...")
    try:
        loss = train_one_epoch(
            model=model,
            dataloader=dataloader,
            optimizer=optimizer,
            device=device,
            x_grid=x_grid,
            loss_weight=loss_weight
        )
        print(f"train_one_epoch completed successfully. Loss: {loss}")
    except Exception as e:
        print(f"train_one_epoch failed with error: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    test_train_one_epoch()
