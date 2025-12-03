import os 
import torch 
from torch.utils.data import DataLoader
import torch.nn as nn 
import numpy as np
import matplotlib.pyplot as plt 
import argparse

from model import GaussianSpliter1D
from utils import GaussianMixtureSpectrumDataset, Stage1Dataset
from loss import loss_mse_hungarian_bce
from loss_tracker import LossTracker

weight_dict = {
    "weight_chi2": 1.0,
    "weight_paramloss": 0.5,
    "weight_bce": 0.5,
    "weight_sparse_penalty": 0.5,
}

hungarian_dict = {
    "w_A": 1.0,
    "w_mu": 1.0,
    "w_sigma": 1.0,
}

param_loss_dict = {
    "w_A": 1.0,
    "w_mu": 1.0,
    "w_sigma": 1.0,
}

def train_one_epoch(
    model: nn.Module,
    dataloader: DataLoader,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    x_grid: torch.Tensor,
    loss_weight: dict,
) -> float:
    model.train()
    running_loss = 0.0
    n_batchs = 0

    # Prepare weight dicts
    weight_dict = {
        "weight_chi2": loss_weight.get("weight_chi2", 1.0),
        "weight_paramloss": loss_weight.get("weight_paramloss", 0.1),
        "weight_bce": loss_weight.get("weight_bce", 0.5),
        "weight_sparse_penalty": loss_weight.get("weight_sparse_penalty", 0.1),
    }
    
    hungarian_dict = {
        "w_A": loss_weight.get("w_A", 1.0),
        "w_mu": loss_weight.get("w_mu", 1.0),
        "w_sigma": loss_weight.get("w_sigma", 1.0),
    }
    
    param_loss_dict = {
        "w_A": loss_weight.get("w_A", 1.0),
        "w_mu": loss_weight.get("w_mu", 1.0),
        "w_sigma": loss_weight.get("w_sigma", 1.0),
    }

    for batch in dataloader:
        # Move all tensors in the batch to the device
        batch = {k: v.to(device) for k, v in batch.items()}
        spectrum = batch["spectrum"]
        if spectrum.dim() == 2:
            spectrum = spectrum.unsqueeze(1)
        y_true = spectrum.squeeze(1) # (B, L)

        target = {
            "A": batch["A"],
            "mu": batch["mu"],
            "sigma": batch["sigma"],
            "p": batch["mask"].float(),
            "y": y_true,
        }

        optimizer.zero_grad()
        outputs = model(spectrum)
        p_pred, A_pred, mu_pred, sigma_pred = outputs
        preds = {
            "p": p_pred,
            "A": A_pred,
            "mu": mu_pred,
            "sigma": sigma_pred
        }

        # mse + paramloss (sorted by mu) + bce loss
        loss_dict = loss_mse_hungarian_bce(preds = preds, 
                                           target = target, 
                                           x_grid = x_grid,
                                           hungarian_dict=hungarian_dict, 
                                           weight_dict=weight_dict, 
                                           param_loss_dict=param_loss_dict)
        loss = loss_dict["loss_total"]

        loss.backward()
        optimizer.step()

        running_loss += loss.item()
        n_batchs += 1

        # print(f"mse={loss_dict['loss_mse'].item():.4f}, "
        #       f"param={loss_dict['total_loss_param'].item():.4f}, "
        #       f"p={loss_dict['total_loss_p'].item():.4f}")

    return running_loss / n_batchs

@torch.no_grad()
def evaluate(
    model: nn.Module,
    dataloader: DataLoader,
    device: torch.device,
    x_grid: torch.Tensor,
    loss_weight: dict,
) -> float:
    model.eval()
    running_loss = 0.0
    n_batchs = 0

    # Prepare weight dicts
    weight_dict = {
        "weight_chi2": loss_weight.get("weight_chi2", 1.0),
        "weight_paramloss": loss_weight.get("weight_paramloss", 0.1),
        "weight_bce": loss_weight.get("weight_bce", 0.5),
        "weight_sparse_penalty": loss_weight.get("weight_sparse_penalty", 0.1),
    }
    
    hungarian_dict = {
        "w_A": loss_weight.get("w_A", 1.0),
        "w_mu": loss_weight.get("w_mu", 1.0),
        "w_sigma": loss_weight.get("w_sigma", 1.0),
    }
    
    param_loss_dict = {
        "w_A": loss_weight.get("w_A", 1.0),
        "w_mu": loss_weight.get("w_mu", 1.0),
        "w_sigma": loss_weight.get("w_sigma", 1.0),
    }

    for batch in dataloader:
        # Move all tensors in the batch to the device
        batch = {k: v.to(device) for k, v in batch.items()}
        spectrum = batch["spectrum"]
        if spectrum.dim() == 2:
            spectrum = spectrum.unsqueeze(1)
        y_true = spectrum.squeeze(1)

        target = {
            "A": batch["A"],
            "mu": batch["mu"],
            "sigma": batch["sigma"],
            "p": batch["mask"].float(),
            "y": y_true,
        }

        outputs = model(spectrum)
        p_pred, A_pred, mu_pred, sigma_pred = outputs
        preds = {
            "p": p_pred,
            "A": A_pred,
            "mu": mu_pred,
            "sigma": sigma_pred
        }

        # mse + paramloss (sorted by mu) + bce loss
        loss_dict = loss_mse_hungarian_bce(preds = preds, 
                                           target = target, 
                                           x_grid = x_grid,
                                           hungarian_dict=hungarian_dict, 
                                           weight_dict=weight_dict, 
                                           param_loss_dict=param_loss_dict)
        loss = loss_dict["loss_total"]

        running_loss += loss.item()
        n_batchs += 1
    
    return running_loss / n_batchs


def main():
    parser = argparse.ArgumentParser(description='Train a Gaussian Fitter CNN model.')
    parser.add_argument('--overwrite', action='store_true', help='Overwrite existing training history.')
    args = parser.parse_args()

    batch_size = 64
    num_epochs = 50 # Restored to 100
    lr = 1e-3
    k_max = 6
    n_chan = 512
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # train_set_path = "./sim_data/stage1_dataset_50k.npz"
    train_set_path = "./sim_data/stage1_dataset_testing_5k.npz"
    test_set_path = "./sim_data/stage1_dataset_testing_5k.npz"
    train_set = Stage1Dataset(train_set_path)
    test_set = Stage1Dataset(test_set_path)

    assert train_set.n_chan == n_chan
    assert train_set.k_max == k_max

    train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True)
    test_loader  = DataLoader(test_set,  batch_size=batch_size, shuffle=False)

    model = GaussianSpliter1D(in_chs=1, k_max=k_max).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    
    # Generate x_grid for loss function
    # Assuming linear spacing if v is not in dataset, or use dataset's v if available
    # Here we construct a default linear grid matching n_chan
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

    best_test_loss = float("inf")
    
    loss_tracker = LossTracker(
        save_path="checkpoints/training_history_chi2_paramloss_bce.json", 
        overwrite=args.overwrite
    )
    
    os.makedirs("checkpoints", exist_ok=True)
    print("Training start...")
    for epoch in range(1, num_epochs + 1):
        train_loss = train_one_epoch(model, train_loader, optimizer, device, x_grid, loss_weight)
        test_loss  = evaluate(model, test_loader, device, x_grid, loss_weight)
        
        loss_tracker.add_epoch(epoch, train_loss, test_loss)
        
        print(f"Epoch {epoch}/{num_epochs}: train_loss={train_loss:.4f}, test_loss={test_loss:.4f}")

        if test_loss < best_test_loss:
            best_test_loss = test_loss

            ckpt_path = "checkpoints/best_chi2_paramloss_bce.pt"
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "epoch": epoch,
                    "test_loss": test_loss,
                },
                ckpt_path
            )
    
    train_losses, test_losses = loss_tracker.to_numpy_arrays()

    # Plotting the training history
    plt.figure(figsize=(10, 5))
    plt.plot(train_losses, label='Training Loss')
    plt.plot(test_losses, label='Testing Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend()
    plt.savefig('training_history_chi2_paramloss_bce.png')


if __name__ == "__main__":
    main()

