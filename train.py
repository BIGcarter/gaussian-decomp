import shutil
import os
from time import time_ns 
import time
import torch 
from torch.utils.data import DataLoader, ConcatDataset, WeightedRandomSampler
import torch.nn as nn 
import numpy as np
import matplotlib.pyplot as plt 
import argparse
from typing import Dict

from model import GaussianDETR1D
from utils import GaussianDataset, GaussianDatasetGPU
# from loss import HungarianMatch, GaussianDecompLoss
from loss_optimized import HungarianMatchOptimized as HungarianMatch
from loss_optimized import GaussianDecompLossOptimized as GaussianDecompLoss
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
        "total": 0.0, "loss_cls": 0.0, "loss_A": 0.0, "loss_mu": 0.0, 
        "loss_sigma": 0.0, "loss_recons": 0.0, "loss_sparsity": 0.0, "loss_entropy": 0.0
    }
    n_batchs = 0
    matcher = HungarianMatch(cost_class=loss_weight.get("hungarian_cls", 1.0), 
                             cost_mu=loss_weight.get("hungarian_mu", 1.0),
                             cost_A=loss_weight.get("hungarian_A", 1.0),
                             cost_sigma=loss_weight.get("hungarian_sigma", 1.0))
                             
    losser = GaussianDecompLoss(matcher, 
                                no_peak_weight = 0.5,    # 1.7: I increase the weight of no peak to 0.5
                                lambda_cls=loss_weight.get("loss_cls", 1.0),
                                lambda_A=loss_weight.get("loss_A", 1.0),
                                lambda_mu=loss_weight.get("loss_mu", 3.0),
                                lambda_sigma=loss_weight.get("loss_sigma", 5.0),
                                lambda_recons=loss_weight.get("loss_recons", 5.0),
                                lambda_sparsity=loss_weight.get("loss_sparsity", 0.001),
                                lambda_entropy=loss_weight.get("loss_entropy", 0.01))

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
            "mask": batch["mask"].float(),
            "spectrum": y_true, 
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
        running_loss["loss_recons"] += loss_dict["loss_recons"].item()
        running_loss["loss_sparsity"] += loss_dict["loss_sparsity"].item()
        running_loss["loss_entropy"] += loss_dict["loss_entropy"].item()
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
        "total": 0.0, "loss_cls": 0.0, "loss_A": 0.0, "loss_mu": 0.0, "loss_sigma": 0.0, "loss_recons": 0.0
    }
    n_batchs = 0
    
    matcher = HungarianMatch(cost_class=loss_weight.get("hungarian_cls", 1.0), 
                             cost_mu=loss_weight.get("hungarian_mu", 1.0),
                             cost_A=loss_weight.get("hungarian_A", 1.0),
                             cost_sigma=loss_weight.get("hungarian_sigma", 1.0))
                             
    losser = GaussianDecompLoss(matcher, 
                                lambda_cls=loss_weight.get("loss_cls", 1.0),
                                lambda_A=loss_weight.get("loss_A", 1.0),
                                lambda_mu=loss_weight.get("loss_mu", 3.0),
                                lambda_sigma=loss_weight.get("loss_sigma", 5.0),
                                lambda_recons=loss_weight.get("loss_recons", 5.0),
                                lambda_sparsity=loss_weight.get("loss_sparsity", 0.001),
                                lambda_entropy=loss_weight.get("loss_entropy", 0.01))
    
    for batch in dataloader:
        batch = {k: v.to(device) for k, v in batch.items()}
        spectrum = batch["spectrum"]
        if spectrum.dim() == 2:
            spectrum = spectrum.unsqueeze(1)
        # y_true = spectrum.squeeze(1)

        target = {
            "A": batch["A"],
            "mu": batch["mu"],
            "sigma": batch["sigma"],
            "mask": batch["mask"].float(),
            "spectrum": spectrum.squeeze(1),
        }

        outputs = model(spectrum)

        loss, loss_dict = losser(outputs, target)

        running_loss["total"] += loss.item()
        running_loss["loss_cls"] += loss_dict["loss_cls"].item()
        running_loss["loss_A"] += loss_dict["loss_A"].item()
        running_loss["loss_mu"] += loss_dict["loss_mu"].item()
        running_loss["loss_sigma"] += loss_dict["loss_sigma"].item()
        running_loss["loss_recons"] += loss_dict["loss_recons"].item()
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

    batch_size = 64
    num_epochs = 850
    lr = 5e-6
    warmup_epochs = 40
    k_max = 12
    n_chan = 512
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")



    # train_set_stage1_path = "./sim_data/stage1_50k_noblending.npz"
    # test_set_stage1_path = "./sim_data/stage1_test_5k_noblending.npz"
    train_set_stage1_path = "./sim_data/stage1_train_k9.npz"
    test_set_stage1_path = "./sim_data/stage1_test_k9.npz"
    train_set_stage2_path = "./sim_data/stage2_20k_blending.npz"
    test_set_stage2_path = "./sim_data/stage2_test_5k_blending.npz"

    train_set_stage1 = GaussianDataset(train_set_stage1_path, fixed_k=k_max)
    train_set_stage2 = GaussianDataset(train_set_stage2_path, fixed_k=k_max)
    test_set_stage1 = GaussianDataset(test_set_stage1_path, fixed_k=k_max)
    test_set_stage2 = GaussianDataset(test_set_stage2_path, fixed_k=k_max)
    train_set_concat = ConcatDataset([train_set_stage1, train_set_stage2])
    
    # Use GPU Dataset for faster training (no good)
    # train_set_stage1 = GaussianDatasetGPU(train_set_stage1_path, device)
    # train_set_stage2 = GaussianDatasetGPU(train_set_stage2_path, device)
    # test_set_stage1 = GaussianDatasetGPU(test_set_stage1_path, device)
    # test_set_stage2 = GaussianDatasetGPU(test_set_stage2_path, device)
    # train_set_concat = ConcatDataset([train_set_stage1, train_set_stage2])


    n_stage1, n_stage2 = len(train_set_stage1), len(train_set_stage2)
    print(f"Number of samples in stage 1: {n_stage1}")
    print(f"Number of samples in stage 2: {n_stage2}")

    def get_weighted_dataloader(stage2_ratio, batch_size):
        # modify dataloader and sampler during training
        if stage2_ratio <= 0.0:
            weight_stage1 = 1.0 / n_stage1
            weight_stage2 = 0.0
        else:
            weight_stage1 = (1 - stage2_ratio) / n_stage1
            weight_stage2 = stage2_ratio / n_stage2
            
        weights = [weight_stage1] * n_stage1 + [weight_stage2] * n_stage2
        weights = torch.DoubleTensor(weights)
                
        sampler = WeightedRandomSampler(
            weights=weights, 
            num_samples=50000,   # Fixed samples per epoch to 50k
            replacement=True
        )
        
        loader = DataLoader(
            train_set_concat, 
            batch_size=batch_size, 
            sampler=sampler,
            num_workers=8,
            pin_memory=True,
            persistent_workers=True,
            drop_last=True,
        )
        return loader

    assert train_set_stage1.n_chan == n_chan

    test_loader_stage1 = DataLoader(test_set_stage1, batch_size=64, shuffle=False)
    test_loader_stage2 = DataLoader(test_set_stage2, batch_size=64, shuffle=False)
    
    n_test_stage1 = len(test_set_stage1)
    n_test_stage2 = len(test_set_stage2)

    # model = GaussianDETR1D(K_max=k_max, dropout=0.1, num_encoder_layers=4, num_decoder_layers=6).to(device)  # default 
    model = GaussianDETR1D(K_max=k_max, dropout=0.1, num_encoder_layers=6, num_decoder_layers=6).to(device)  # default is 4, 6
    # model = torch.compile(model)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    
    # Learning Rate decreases when validation loss plateaus
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, 
        mode='min', 
        factor=0.5, 
        patience=20, 
        min_lr=1e-8,
        cooldown=10,
    )

    x_grid = torch.linspace(0.0, 1.0, n_chan).to(device)

    loss_weight = {
        "loss_cls": 10.0,
        "loss_A": 1.0,
        "loss_mu": 5.0,
        "loss_sigma": 5.0,
        "loss_reg": 1.0,
        "loss_recons": 5.0,
        "hungarian_cls": 1.0,
        "hungarian_A": 1.0,
        "hungarian_mu": 5.0,
        "hungarian_sigma": 1.0,
        "loss_sparsity": 0.0,
        "loss_entropy": 0.0,
    }
    print(f"Loss weights: {loss_weight}")

    best_test_loss = float("inf")
    
    loss_tracker = LossTracker(
        save_path="checkpoints/training_history_debug.json", 
        overwrite=args.overwrite and not args.resume
    )
    
    os.makedirs("checkpoints", exist_ok=True)
    shutil.copy("model.py", os.path.join("checkpoints", "model_arch.py"))
    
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
            
            # Load scheduler state if available
            if "scheduler_state_dict" in checkpoint:
                scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
                print("Scheduler state loaded.")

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

    weight_stage2_total = np.array([0.0, 0.2, 0.5, 0.8])
    
    # Initialize loader with initial state
    current_stage2_ratio = weight_stage2_total[0]
    if start_epoch > 150: current_stage2_ratio = weight_stage2_total[1]
    if start_epoch > 300: current_stage2_ratio = weight_stage2_total[2]
    if start_epoch > 450: 
        steps = (start_epoch - 451) // 10 + 1
        current_stage2_ratio = min(0.5 + 0.05 * steps, 0.8)
    
    train_loader = get_weighted_dataloader(current_stage2_ratio, batch_size)
    print(f"Initialized DataLoader with Stage 2 ratio: {current_stage2_ratio}")

    for epoch in range(start_epoch, num_epochs + 1):
        if epoch == 1:
            time_start = time.time()
        
        # Warmup
        if epoch <= warmup_epochs:
            warmup_lr = lr * (epoch / warmup_epochs)
            for param_group in optimizer.param_groups:
                param_group['lr'] = warmup_lr

        # Update DataLoader at specific epochs
        ratio = None
        reset_training = False

        if epoch == 151:
            ratio = weight_stage2_total[1]
            reset_training = True
        elif epoch == 301:
            ratio = weight_stage2_total[2]
            reset_training = True
        elif epoch >= 451 and (epoch - 451) % 10 == 0:
            steps = (epoch - 451) // 10 + 1
            ratio = 0.5 + 0.05 * steps
            if ratio > 0.9: ratio = 0.9
            
            if epoch == 451:
                reset_training = True

        if ratio is not None and abs(ratio - current_stage2_ratio) > 1e-6:
            print(f"Epoch {epoch}: Updating DataLoader with Stage 2 ratio {ratio}...")
            current_stage2_ratio = ratio
            
            # Save checkpoint before transition
            if reset_training:
                ckpt_path_transition = f"checkpoints/model_epoch_{epoch-1}.pth"
                print(f"Saving transition model to {ckpt_path_transition}...")
                torch.save(
                    {
                        "model_state_dict": model.state_dict(),
                        "optimizer_state_dict": optimizer.state_dict(),
                        "scheduler_state_dict": scheduler.state_dict(),
                        "epoch": epoch-1,
                    },
                    ckpt_path_transition
                )

            train_loader = get_weighted_dataloader(ratio, batch_size)
            
            if reset_training:
                # Reset best_test_loss at every curriculum transition
                print(f"New curriculum phase (Stage 2 ratio: {ratio}). Resetting best_test_loss...")
                best_test_loss = float("inf")
                
                # Reset Learning Rate and Scheduler
                print(f"Resetting learning rate to {lr} and clearing scheduler state...")
                for param_group in optimizer.param_groups:
                    param_group['lr'] = lr
                
                # Re-initialize scheduler to reset its internal state (cooldown, best, etc.)
                scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
                    optimizer, 
                    mode='min', 
                    factor=0.7, 
                    patience=20, 
                    min_lr=1e-8,
                    cooldown=10,
                )

        train_loss = train_one_epoch(model, train_loader, optimizer, device, x_grid, loss_weight)
        
        # Measure epoch time
        if epoch == 1:
            time_end = time.time() # Already captured in epoch_end_time
            epoch_duration = time_end - time_start
            print(f"First epoch training time: {time_end - time_start:.4f} seconds") # Already printed above
            print(f"Total training time estimated: {num_epochs * epoch_duration / 60:.4f} minutes")
        
        # always monitor stage1 performance
        test_loss_s1 = evaluate(model, test_loader_stage1, device, x_grid, loss_weight)
        
        test_loss = {k: v for k, v in test_loss_s1.items()} # Start with S1 values (if S2 is 0 ratio)
        
        # record stage1 losses
        for k, v in test_loss_s1.items():
            test_loss[f"s1_{k}"] = v
        
        # record stage2 losses
        s2_keys = ["total", "loss_cls", "loss_A", "loss_mu", "loss_sigma", "loss_recons"]
        for k in s2_keys:
            test_loss[f"s2_{k}"] = 0.0

        test_str = f"Test Loss (S1): {test_loss_s1['total']:.4f} (Cls: {test_loss_s1['loss_cls']:.4f}, A: {test_loss_s1['loss_A']:.4f}, mu: {test_loss_s1['loss_mu']:.4f}, sigma: {test_loss_s1['loss_sigma']:.4f}, Recon: {test_loss_s1['loss_recons']:.4f})"

        # monitor stage2 when stage2 is included
        if current_stage2_ratio > 0.0: 
            test_loss_s2 = evaluate(model, test_loader_stage2, device, x_grid, loss_weight)
            
            for k, v in test_loss_s2.items():
                test_loss[f"s2_{k}"] = v
            
            total_n = n_test_stage1 + n_test_stage2
            for k in s2_keys:
                test_loss[k] = (test_loss_s1[k] * n_test_stage1 + test_loss_s2[k] * n_test_stage2) / total_n
                
            test_str = (f"Test Loss (Combined): {test_loss['total']:.4f}\n"
                        f"  - S1: {test_loss_s1['total']:.4f} (Cls: {test_loss_s1['loss_cls']:.4f}, A: {test_loss_s1['loss_A']:.4f}, mu: {test_loss_s1['loss_mu']:.4f}, sigma: {test_loss_s1['loss_sigma']:.4f}, Recon: {test_loss_s1['loss_recons']:.4f})\n"
                        f"  - S2: {test_loss_s2['total']:.4f} (Cls: {test_loss_s2['loss_cls']:.4f}, A: {test_loss_s2['loss_A']:.4f}, mu: {test_loss_s2['loss_mu']:.4f}, sigma: {test_loss_s2['loss_sigma']:.4f}, Recon: {test_loss_s2['loss_recons']:.4f})")
        
        # Scheduler Step
        if epoch > warmup_epochs:
            scheduler.step(test_loss['total'])


        current_lr = optimizer.param_groups[0]['lr']
        loss_tracker.add_epoch(epoch, train_loss, test_loss, lr=current_lr, best_test_loss=best_test_loss)
        print(f"Epoch {epoch}: Current learning rate is {current_lr}")

        print(f"Epoch [{epoch}/{num_epochs}], \n"
              f"Train Loss: {train_loss['total']:.4f} (Cls: {train_loss['loss_cls']:.4f}, A: {train_loss['loss_A']:.4f}, mu: {train_loss['loss_mu']:.4f}, sigma: {train_loss['loss_sigma']:.4f}, Recon: {train_loss['loss_recons']:.4f})\n "
              f"Reg Loss: Entropy: {train_loss['loss_entropy']:.4f}, Sparsity: {train_loss['loss_sparsity']:.4f}\n"
              f"{test_str}")
        
        # Save best model
        if test_loss["total"] < best_test_loss:
            best_test_loss = test_loss["total"]
            ckpt_path = "checkpoints/best_model.pth"
            print(f"Saving best model to {ckpt_path}...")

            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "scheduler_state_dict": scheduler.state_dict(),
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
                "scheduler_state_dict": scheduler.state_dict(),
                "epoch": epoch,
                "test_loss": test_loss,
                "best_test_loss": best_test_loss,
            },
            ckpt_path_last
        )
    
    loss_tracker.plot('training_history_curriculum.png')
    


if __name__ == "__main__":
    main()

