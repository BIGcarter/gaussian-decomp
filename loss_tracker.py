import json
import os
from typing import Dict, List
import numpy as np 

class LossTracker:    
    def __init__(self, save_path: str = "checkpoints/training_history.json", overwrite: bool = False):
        self.save_path = save_path
        self.train_losses: Dict[str, List[float]] = {
            "total": [], "loss_cls": [], "loss_A": [], "loss_mu": [], "loss_sigma": [], "loss_recons": [],
            "loss_sparsity": [], "loss_entropy": []
        }
        self.test_losses: Dict[str, List[float]] = {
            "total": [], "loss_cls": [], "loss_A": [], "loss_mu": [], "loss_sigma": [], "loss_recons": [],
            # Stage 1 specific
            "s1_total": [], "s1_loss_cls": [], "s1_loss_A": [], "s1_loss_mu": [], "s1_loss_sigma": [], "s1_loss_recons": [],
            # Stage 2 specific
            "s2_total": [], "s2_loss_cls": [], "s2_loss_A": [], "s2_loss_mu": [], "s2_loss_sigma": [], "s2_loss_recons": []
        }
        self.learning_rates: List[float] = []
        self.epochs: List[int] = []
        
        if overwrite and os.path.exists(save_path):
            os.remove(save_path)
            print(f"Removed existing log file: {save_path}")

        if os.path.exists(save_path):
            self.load()
    
    def add_epoch(self, epoch: int, train_loss: Dict[str, float], test_loss: Dict[str, float], lr: float = 0.0, best_test_loss: float = None):
        """
        epoch: epoch number
        train_loss: dict with keys 'total', 'loss_cls', 'loss_A', 'loss_mu', 'loss_sigma'
        test_loss: dict with keys 'total', 'loss_cls', 'loss_A', 'loss_mu', 'loss_sigma',
                   and optional s1_*, s2_* keys
        lr: current learning rate
        """
        self.epochs.append(epoch)
        self.learning_rates.append(lr)
        
        for key in self.train_losses:
            self.train_losses[key].append(train_loss.get(key, 0.0))
            
        for key in self.test_losses:
            self.test_losses[key].append(test_loss.get(key, 0.0))
            
        self.save(best_test_loss)  # 实时保存
    
    def save(self, current_best_loss=None):
        best_loss = current_best_loss
        if best_loss is None:
             best_loss = min(self.test_losses["total"]) if self.test_losses["total"] else None

        data = {
            "epochs": self.epochs,
            "train_losses": self.train_losses,
            "test_losses": self.test_losses,
            "learning_rates": self.learning_rates,
            "metadata": {
                "total_epochs": len(self.epochs),
                "best_test_loss": best_loss,
                "best_epoch": self.epochs[self.test_losses["total"].index(min(self.test_losses["total"]))] if self.test_losses["total"] else None
            }
        }
        
        with open(self.save_path, 'w') as f:
            json.dump(data, f, indent=2)
    
    def load(self):
        try:
            with open(self.save_path, 'r') as f:
                data = json.load(f)
                self.epochs = data.get("epochs", [])
                
                # Handle backward compatibility or load new format
                train_losses = data.get("train_losses", {})
                # Reset if old format keys are found
                if "mse" in train_losses:
                     self.train_losses = {
                        "total": [], "loss_cls": [], "loss_A": [], "loss_mu": [], "loss_sigma": [],
                        "loss_sparsity": [], "loss_entropy": []
                    }
                     self.test_losses = {
                        "total": [], "loss_cls": [], "loss_A": [], "loss_mu": [], "loss_sigma": [],
                        "s1_total": [], "s1_loss_cls": [], "s1_loss_A": [], "s1_loss_mu": [], "s1_loss_sigma": [],
                        "s2_total": [], "s2_loss_cls": [], "s2_loss_A": [], "s2_loss_mu": [], "s2_loss_sigma": []
                    }
                     self.epochs = []
                     print("Detected old log format. Starting fresh.")
                else:
                    self.train_losses = train_losses
                
                # Check if loaded test_losses has new keys, if not, fill them
                loaded_test_losses = data.get("test_losses", {})
                expected_keys = [
                    "total", "loss_cls", "loss_A", "loss_mu", "loss_sigma", "loss_recons",
                    "s1_total", "s1_loss_cls", "s1_loss_A", "s1_loss_mu", "s1_loss_sigma", "s1_loss_recons",
                    "s2_total", "s2_loss_cls", "s2_loss_A", "s2_loss_mu", "s2_loss_sigma", "s2_loss_recons"
                ]
                
                self.test_losses = {}
                n_epochs = len(self.epochs)
                for k in expected_keys:
                    if k in loaded_test_losses:
                        self.test_losses[k] = loaded_test_losses[k]
                    else:
                        self.test_losses[k] = [0.0] * n_epochs
                
                self.learning_rates = data.get("learning_rates", [])
                if len(self.learning_rates) < len(self.epochs):
                    self.learning_rates.extend([0.0] * (len(self.epochs) - len(self.learning_rates)))
                    
        except (json.JSONDecodeError, FileNotFoundError):
            print(f"Warning: Could not load {self.save_path}, starting fresh")
    
    def to_numpy_arrays(self):
        return {k: np.array(v) for k, v in self.train_losses.items()}, \
               {k: np.array(v) for k, v in self.test_losses.items()}

    def plot(self, save_plot_path: str = "loss_plot.png"):
        import matplotlib.pyplot as plt
        train_losses, test_losses = self.to_numpy_arrays()
        if len(self.epochs) == 0:
            print("No data to plot.")
            return

        plt.figure(figsize=(24, 24))
        
        # Define plot configuration
        # Row 1: Combined Metrics
        # Row 2: Stage 1 Metrics
        # Row 3: Stage 2 Metrics
        
        # We will create a 3x6 grid (last col for LR)
        # But to keep it simple, let's do 3 rows of 5 cols + LR separately?
        # Or just stick to current layout but add lines.
        
        # Better: 5 subplots (Total, Cls, A, Mu, Sigma), each showing Train, Test Combined, Test S1, Test S2
        
        metric_names = [
            ("Total Loss", "total"),
            ("Classification Loss", "loss_cls"),
            ("Reconstruction Loss", "loss_recons"),
            ("Amplitude Loss", "loss_A"),
            ("Position (mu) Loss", "loss_mu"),
            ("Width (sigma) Loss", "loss_sigma"),
        ]
        
        for i, (title, key) in enumerate(metric_names):
            plt.subplot(3, 3, i + 1)
            
            # Train
            if key in train_losses:
                plt.plot(self.epochs, train_losses[key], label='Train', linewidth=1.5)
            
            # Test Combined
            if key in test_losses:
                plt.plot(self.epochs, test_losses[key], label='Test (Combined)', linewidth=1.5)
            
            # Test S1 (dashed)
            s1_key = f"s1_{key}"
            if s1_key in test_losses:
                s1_data = test_losses[s1_key]
                # Filter out 0 values (or very close to 0)
                mask_s1 = s1_data > 1e-9
                if np.any(mask_s1):
                    plt.plot(np.array(self.epochs)[mask_s1], s1_data[mask_s1], label='Test S1', linestyle='--', alpha=0.7)
                
            # Test S2 (dotted)
            s2_key = f"s2_{key}"
            if s2_key in test_losses:
                 s2_data = test_losses[s2_key]
                 # Filter out 0 values
                 mask_s2 = s2_data > 1e-9
                 if np.any(mask_s2):
                      plt.plot(np.array(self.epochs)[mask_s2], s2_data[mask_s2], label='Test S2', linestyle=':', alpha=0.7)

            # Add Entropy and L1 Regularization to "Total Loss" plot
            if key == "total":
                if "loss_entropy" in train_losses:
                    plt.plot(self.epochs, train_losses["loss_entropy"], label='Entropy Reg', linestyle='--', color='green', alpha=0.6)
                if "loss_sparsity" in train_losses:
                    plt.plot(self.epochs, train_losses["loss_sparsity"], label='L1 Reg', linestyle='--', color='red', alpha=0.6)

            plt.title(title)
            plt.xlabel('Epoch')
            plt.ylabel('Loss')
            plt.legend()
            plt.grid(True, alpha=0.3)
            plt.yscale('log')
            
        # Learning Rate
        plt.subplot(3, 3, 7)
        plt.plot(self.epochs, self.learning_rates, label='Learning Rate', color='purple')
        plt.title('Learning Rate')
        plt.xlabel('Epoch')
        plt.ylabel('LR')
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.yscale('log')
        
        plt.tight_layout()
        plt.savefig(save_plot_path)
        plt.close()