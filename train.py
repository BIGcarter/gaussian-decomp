import os
from time import time_ns 
import time
import torch 
from torch.utils.data import DataLoader
import torch.nn as nn 
import numpy as np
import matplotlib.pyplot as plt 
from typing import Dict, Optional, Tuple
import argparse

from model import GaussianDETR1D
from utils import Stage1Dataset
from loss import HungarianMatch, GaussianDecompLoss
from loss_tracker import LossTracker

def train_one_epoch(
    model: nn.Module,
    dataloader: DataLoader,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    x_grid: torch.Tensor,
    loss_weight: dict,
) -> Dict[str, float]:
    model.train()
    running_loss = {
        "total": 0.0, "loss_cls": 0.0, "loss_A": 0.0, "loss_mu": 0.0, "loss_sigma": 0.0
    }
    n_batchs = 0
    matcher = HungarianMatch()
    losser = GaussianDecompLoss(matcher)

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
            "mask_all": batch["mask"].float(),
        }

        optimizer.zero_grad()
        outputs = model(spectrum)        

        loss, loss_dict = losser(outputs, target)

        loss.backward()
        optimizer.step()

        running_loss["total"] += loss.item()
        running_loss["loss_cls"] += loss_dict["loss_cls"].item()
        running_loss["loss_A"] += loss_dict["loss_A"].item()
        running_loss["loss_mu"] += loss_dict["loss_mu"].item()
        running_loss["loss_sigma"] += loss_dict["loss_sigma"].item()
        n_batchs += 1

    return {k: v / n_batchs for k, v in running_loss.items()}

@torch.no_grad()
def evaluate(
    model: nn.Module,
    dataloader: DataLoader,
    device: torch.device,
    x_grid: torch.Tensor,
    loss_weight: dict,
) -> Dict[str, float]:
    model.eval()
    running_loss = {
        "total": 0.0, "loss_cls": 0.0, "loss_A": 0.0, "loss_mu": 0.0, "loss_sigma": 0.0
    }
    n_batchs = 0

    matcher = HungarianMatch()
    losser = GaussianDecompLoss(matcher)
    
    for batch in dataloader:
        # Move all tensors in the batch to the device
        batch = {k: v.to(device) for k, v in batch.items()}
        spectrum = batch["spectrum"]
        if spectrum.dim() == 2:
            spectrum = spectrum.unsqueeze(1)
        # y_true = spectrum.squeeze(1)

        target = {
            "A": batch["A"],
            "mu": batch["mu"],
            "sigma": batch["sigma"],
            "mask_all": batch["mask"].float(),
        }

        outputs = model(spectrum)

        loss, loss_dict = losser(outputs, target)

        running_loss["total"] += loss.item()
        running_loss["loss_cls"] += loss_dict["loss_cls"].item()
        running_loss["loss_A"] += loss_dict["loss_A"].item()
        running_loss["loss_mu"] += loss_dict["loss_mu"].item()
        running_loss["loss_sigma"] += loss_dict["loss_sigma"].item()
        n_batchs += 1
    
    return {k: v / n_batchs for k, v in running_loss.items()}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--overwrite', action='store_true', default=True, help='Overwrite existing training history (Default: True).')
    parser.add_argument('--resume', type=str, nargs='?', const='checkpoints/best_model.pth', default=False, help='Resume from checkpoint. Default: Disabled. If flag provided without path, uses checkpoints/best_model.pth')
    parser.add_argument('--add_epochs', type=int, default=0, help='Number of extra epochs to train beyond the resumed epoch. If 0, uses default total epochs.')
    args = parser.parse_args()

    if args.add_epochs > 0 and not args.resume:
        print(f"Warning: --add_epochs specified without --resume. Script terminated.")
        return 

    batch_size = 32
    num_epochs = 5000 # Restored to 100
    lr = 5e-6
    k_max = 10
    n_chan = 512
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    train_set_path = "./sim_data/stage1_dataset_1000sample_6c.npz"
    # train_set_path = "./sim_data/stage1_dataset_testing_5k.npz"
    test_set_path  = "./sim_data/stage1_dataset_1000sample_6c.npz"

    # debug_path = "./sim_data/stage1_dataset_debug.npz"
    # debugtest_path = "./sim_data/stage1_dataset_debug_test.npz"

    # debug_path     = "./sim_data/stage1_dataset_1000sample_1c.npz"
    # debugtest_path = "./sim_data/stage1_dataset_1000sample_1c.npz"

    debug_path = "./sim_data/stage1_debug_onebatch.npz"
    debugtest_path = "./sim_data/stage1_debug_onebatch.npz"

    # train_set = Stage1Dataset(debug_path)
    # test_set = Stage1Dataset(debugtest_path)

    # print(f"Train set: {debug_path}")
    # print(f"Test set: {debugtest_path}")

    train_set = Stage1Dataset(train_set_path)
    test_set = Stage1Dataset(test_set_path)

    assert train_set.n_chan == n_chan
    assert train_set.k_max <= k_max, f"Dataset k_max ({train_set.k_max}) exceeds model k_max ({k_max})"

    train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True)
    test_loader  = DataLoader(test_set,  batch_size=batch_size, shuffle=False)

    model = GaussianDETR1D(K_max=k_max, dropout=0.1).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    

    x_grid = torch.linspace(0.0, 1.0, n_chan).to(device)

    loss_weight = {
        "loss_cls": 2.0,
        "loss_A": 1.0,
        "loss_mu": 5.0,
        "loss_sigma": 1.0,
    }

    best_test_loss = float("inf")
    
    loss_tracker = LossTracker(
        save_path="checkpoints/training_history_debug.json", 
        overwrite=args.overwrite and not args.resume
    )
    
    os.makedirs("checkpoints", exist_ok=True)
    
    start_epoch = 1
    if args.resume:
        if os.path.exists(args.resume):
            print(f"Resuming from checkpoint: {args.resume}")
            checkpoint = torch.load(args.resume, map_location=device)
            model.load_state_dict(checkpoint["model_state_dict"])
            optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
            start_epoch = checkpoint["epoch"] + 1
            if "test_loss" in checkpoint and isinstance(checkpoint["test_loss"], dict):
                 best_test_loss = checkpoint["test_loss"]["total"]
            elif "best_test_loss" in checkpoint:
                 best_test_loss = checkpoint["best_test_loss"]
            
            print(f"Resumed from epoch {checkpoint['epoch']}, best test loss: {best_test_loss:.4f}")
            
            # If add_epochs is specified, update num_epochs
            if args.add_epochs > 0:
                num_epochs = start_epoch + args.add_epochs - 1
                print(f"Training extended to {num_epochs} epochs (added {args.add_epochs} epochs)")
            elif start_epoch > num_epochs:
                 print(f"Warning: Start epoch {start_epoch} is greater than default num_epochs {num_epochs}. Training might finish immediately unless --add_epochs is used.")
                 
        else:
            print(f"Checkpoint not found: {args.resume}, starting from scratch.")

    print("Training start...")
    for epoch in range(start_epoch, num_epochs + 1):
        if epoch == 1:
            time_start = time.time()

        train_loss = train_one_epoch(model, train_loader, optimizer, device, x_grid, loss_weight)
        if epoch == 1:
            time_end = time.time()
            print(f"First epoch training time: {time_end - time_start:.4f} seconds")
            print(f"Total training time would be {num_epochs * (time_end - time_start) / 60:.4f} minutes")
        
        test_loss  = evaluate(model, test_loader, device, x_grid, loss_weight)
        
        current_lr = optimizer.param_groups[0]['lr']
        loss_tracker.add_epoch(epoch, train_loss, test_loss, lr=current_lr)

        print(f"Epoch [{epoch}/{num_epochs}], \n"
              f"Train Loss: {train_loss['total']:.4f} (Cls: {train_loss['loss_cls']:.4f}, A: {train_loss['loss_A']:.4f}, mu: {train_loss['loss_mu']:.4f}, sigma: {train_loss['loss_sigma']:.4f}),\n "
              f"Test Loss: {test_loss['total']:.4f} (Cls: {test_loss['loss_cls']:.4f}, A: {test_loss['loss_A']:.4f}, mu: {test_loss['loss_mu']:.4f}, sigma: {test_loss['loss_sigma']:.4f})")
        
        # Save best model
        if test_loss["total"] < best_test_loss:
            best_test_loss = test_loss["total"]
            ckpt_path = "checkpoints/best_model.pth"
            print(f"Saving best model to {ckpt_path}...")

            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "epoch": epoch,
                    "test_loss": test_loss,
                    "best_test_loss": best_test_loss,
                },
                ckpt_path
            )
        
        # Save last model
        ckpt_path_last = "checkpoints/last_model.pth"
        torch.save(
            {
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "epoch": epoch,
                "test_loss": test_loss,
                "best_test_loss": best_test_loss,
            },
            ckpt_path_last
        )
    
    # Plotting using LossTracker's built-in plot method
    loss_tracker.plot('training_history_debug.png')
    


if __name__ == "__main__":
    main()

