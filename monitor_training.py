
import json
import time
import os
import argparse
from datetime import datetime
import matplotlib.pyplot as plt
import numpy as np

def plot_history(data, save_path):
    """Generate and save training history plot."""
    epochs = data.get("epochs", [])
    if not epochs:
        return
        
    train_losses = data.get("train_losses", {})
    test_losses = data.get("test_losses", {})
    learning_rates = data.get("learning_rates", [])
    
    # Fill missing LRs if necessary
    if len(learning_rates) < len(epochs):
        learning_rates.extend([0.0] * (len(epochs) - len(learning_rates)))
    
    plt.figure(figsize=(24, 24))
    
    # Define plot configuration
    metric_names = [
        ("Total Loss", "total"),
        ("Classification Loss", "loss_cls"),
        ("Reconstruction Loss", "loss_recons"),
        ("Amplitude Loss", "loss_A"),
        ("Position (mu) Loss", "loss_mu"),
        ("Width (sigma) Loss", "loss_sigma"),
        ("Entropy Loss", "loss_entropy"),
        ("Sparsity (L1) Loss", "loss_sparsity"),
    ]
    
    for i, (title, key) in enumerate(metric_names):
        plt.subplot(3, 3, i + 1)
        
        # Train
        if key in train_losses and train_losses[key]:
            plt.plot(epochs, train_losses[key], label='Train', linewidth=1.5)
        
        # Test Combined
        if key in test_losses and test_losses[key]:
            plt.plot(epochs, test_losses[key], label='Test (Combined)', linewidth=1.5)
            
        # Test S1 (dashed)
        s1_key = f"s1_{key}"
        if s1_key in test_losses and test_losses[s1_key]:
            s1_data = np.array(test_losses[s1_key])
            mask_s1 = s1_data > 1e-9
            if np.any(mask_s1):
                # We need corresponding epochs
                valid_epochs = np.array(epochs)[mask_s1]
                valid_data = s1_data[mask_s1]
                plt.plot(valid_epochs, valid_data, label='Test S1', linestyle='--', alpha=0.7)
            
        # Test S2 (dotted)
        s2_key = f"s2_{key}"
        if s2_key in test_losses and test_losses[s2_key]:
            s2_data = np.array(test_losses[s2_key])
            mask_s2 = s2_data > 1e-9
            if np.any(mask_s2):
                valid_epochs = np.array(epochs)[mask_s2]
                valid_data = s2_data[mask_s2]
                plt.plot(valid_epochs, valid_data, label='Test S2', linestyle=':', alpha=0.7)

        # Add Entropy and L1 Regularization to "Total Loss" plot
        # if key == "total":
        #     if "loss_entropy" in train_losses and train_losses["loss_entropy"]:
        #         plt.plot(epochs, train_losses["loss_entropy"], label='Entropy Reg', linestyle='--', color='green', alpha=0.6)
        #     if "loss_sparsity" in train_losses and train_losses["loss_sparsity"]:
        #         plt.plot(epochs, train_losses["loss_sparsity"], label='L1 Reg', linestyle='--', color='red', alpha=0.6)

        plt.title(title)
        plt.xlabel('Epoch')
        plt.ylabel('Loss (Log Scale)')
        plt.yscale('log')
        plt.legend()
        plt.grid(True, alpha=0.3, which="both", ls="-")
        
    # Plot learning rate
    plt.subplot(3, 3, 9)
    if learning_rates:
        plt.plot(epochs, learning_rates, label='Learning Rate', color='purple', linewidth=2)
    plt.title("Learning Rate")
    plt.xlabel('Epoch')
    plt.ylabel('LR (Log Scale)')
    plt.yscale('log')
    plt.legend()
    plt.grid(True, alpha=0.3, which="both", ls="-")

    plt.tight_layout()
    plt.savefig(save_path, dpi=100)
    plt.close()

def monitor_training(json_path: str, interval: int = 5, plot_path: str = "monitor_plot.png"):
    """
    Monitor training progress by reading the JSON log file.
    
    Args:
        json_path: Path to the training history JSON file.
        interval: Refresh interval in seconds.
        plot_path: Path to save the plot image.
    """
    print(f"Monitoring {json_path}...")
    print(f"Refresh interval: {interval} seconds")
    print(f"Plot will be saved to: {plot_path}")
    print("-" * 80)
    
    last_epoch = -1
    
    try:
        while True:
            if not os.path.exists(json_path):
                print(f"Waiting for {json_path} to be created...", end='\r')
                time.sleep(interval)
                continue
                
            try:
                with open(json_path, 'r') as f:
                    data = json.load(f)
            except json.JSONDecodeError:
                # File might be being written to
                time.sleep(0.5)
                continue
                
            epochs = data.get("epochs", [])
            if not epochs:
                time.sleep(interval)
                continue
                
            current_epoch = epochs[-1]
            
            if current_epoch > last_epoch:
                # New data available
                train_losses = data.get("train_losses", {})
                test_losses = data.get("test_losses", {})
                learning_rates = data.get("learning_rates", [])
                
                # Extract latest values
                t_total = train_losses.get("total", [])[-1]
                t_cls = train_losses.get("loss_cls", [])[-1]
                t_A = train_losses.get("loss_A", [])[-1]
                t_mu = train_losses.get("loss_mu", [])[-1]
                t_sigma = train_losses.get("loss_sigma", [])[-1]
                t_recon = train_losses.get("loss_recons", [])[-1]
                t_entropy = train_losses.get("loss_entropy", [])[-1] if "loss_entropy" in train_losses else 0.0
                t_sparsity = train_losses.get("loss_sparsity", [])[-1] if "loss_sparsity" in train_losses else 0.0
                
                v_total = test_losses.get("total", [])[-1]
                v_cls = test_losses.get("loss_cls", [])[-1]
                
                lr = learning_rates[-1] if learning_rates else 0.0
                
                # Metadata
                metadata = data.get("metadata", {})
                best_loss = metadata.get("best_test_loss", float('inf'))
                best_epoch = metadata.get("best_epoch", -1)
                
                now = datetime.now().strftime("%H:%M:%S")
                
                print(f"[{now}] Epoch {current_epoch}:")
                print(f"  Train Loss: {t_total:.4f} (Cls: {t_cls:.4f}, Recon: {t_recon:.4f} [A: {t_A:.4f}, mu: {t_mu:.4f}, sigma: {t_sigma:.4f}])")
                print(f"  Reg Losses: Entropy: {t_entropy:.4f}, Sparsity: {t_sparsity:.4f}")
                print(f"  Test Loss : {v_total:.4f} (Cls: {v_cls:.4f})")
                print(f"  LR: {lr:.2e} | Best Test Loss: {best_loss:.4f} (Epoch {best_epoch})")
                
                # Update plot
                try:
                    plot_history(data, plot_path)
                    print(f"  Plot updated: {plot_path}")
                except Exception as e:
                    print(f"  Failed to update plot: {e}")
                    
                print("-" * 80)
                
                last_epoch = current_epoch
            
            time.sleep(interval)
            
    except KeyboardInterrupt:
        print("\nMonitoring stopped.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Monitor training history from JSON log.")
    parser.add_argument("--path", type=str, default="checkpoints/training_history_debug.json", 
                        help="Path to the training history JSON file.")
    parser.add_argument("--interval", type=int, default=5, help="Refresh interval in seconds.")
    parser.add_argument("--plot_path", type=str, default="monitor_plot.png", help="Path to save the plot.")
    
    args = parser.parse_args()
    monitor_training(args.path, args.interval, args.plot_path)
