import json
import os
from typing import Dict, List
import numpy as np 

class LossTracker:
    """高效的loss跟踪器，支持实时保存和增量更新"""
    
    def __init__(self, save_path: str = "checkpoints/training_history.json", overwrite: bool = False):
        self.save_path = save_path
        self.train_losses: Dict[str, List[float]] = {
            "total": [], "loss_cls": [], "loss_A": [], "loss_mu": [], "loss_sigma": []
        }
        self.test_losses: Dict[str, List[float]] = {
            "total": [], "loss_cls": [], "loss_A": [], "loss_mu": [], "loss_sigma": []
        }
        self.learning_rates: List[float] = []
        self.epochs: List[int] = []
        
        # 如果overwrite为True，则删除旧文件
        if overwrite and os.path.exists(save_path):
            os.remove(save_path)
            print(f"Removed existing log file: {save_path}")

        # 如果存在历史文件，加载它
        if os.path.exists(save_path):
            self.load()
    
    def add_epoch(self, epoch: int, train_loss: Dict[str, float], test_loss: Dict[str, float], lr: float = 0.0):
        """添加一个epoch的loss数据
        Args:
            epoch: epoch number
            train_loss: dict with keys 'total', 'loss_cls', 'loss_A', 'loss_mu', 'loss_sigma'
            test_loss: dict with keys 'total', 'loss_cls', 'loss_A', 'loss_mu', 'loss_sigma'
            lr: current learning rate
        """
        self.epochs.append(epoch)
        self.learning_rates.append(lr)
        
        for key in self.train_losses:
            self.train_losses[key].append(train_loss.get(key, 0.0))
            self.test_losses[key].append(test_loss.get(key, 0.0))
            
        self.save()  # 实时保存
    
    def save(self):
        """保存到JSON文件（增量更新）"""
        data = {
            "epochs": self.epochs,
            "train_losses": self.train_losses,
            "test_losses": self.test_losses,
            "learning_rates": self.learning_rates,
            "metadata": {
                "total_epochs": len(self.epochs),
                "best_test_loss": min(self.test_losses["total"]) if self.test_losses["total"] else None,
                "best_epoch": self.epochs[self.test_losses["total"].index(min(self.test_losses["total"]))] if self.test_losses["total"] else None
            }
        }
        
        with open(self.save_path, 'w') as f:
            json.dump(data, f, indent=2)
    
    def load(self):
        """从JSON文件加载历史数据"""
        try:
            with open(self.save_path, 'r') as f:
                data = json.load(f)
                self.epochs = data.get("epochs", [])
                
                # Handle backward compatibility or load new format
                train_losses = data.get("train_losses", {})
                # Reset if old format keys are found
                if "mse" in train_losses:
                     self.train_losses = {
                        "total": [], "loss_cls": [], "loss_A": [], "loss_mu": [], "loss_sigma": []
                    }
                     self.test_losses = {
                        "total": [], "loss_cls": [], "loss_A": [], "loss_mu": [], "loss_sigma": []
                    }
                     self.epochs = []
                     print("Detected old log format. Starting fresh.")
                else:
                    self.train_losses = train_losses
                self.test_losses = data.get("test_losses", {})
                self.learning_rates = data.get("learning_rates", [])
                if len(self.learning_rates) < len(self.epochs):
                    self.learning_rates.extend([0.0] * (len(self.epochs) - len(self.learning_rates)))
                    
        except (json.JSONDecodeError, FileNotFoundError):
            print(f"Warning: Could not load {self.save_path}, starting fresh")
    
    def to_numpy_arrays(self):
        """转换为numpy数组，用于绘图"""
        return {k: np.array(v) for k, v in self.train_losses.items()}, \
               {k: np.array(v) for k, v in self.test_losses.items()}

    def plot(self, save_plot_path: str = "loss_plot.png"):
        """绘制Loss曲线（Total + 4 components）"""
        import matplotlib.pyplot as plt
        train_losses, test_losses = self.to_numpy_arrays()
        if len(self.epochs) == 0:
            print("No data to plot.")
            return

        plt.figure(figsize=(18, 12))
        
        # Define plot configuration
        plots = [
            ("Total Loss", "total", 1),
            ("Classification Loss", "loss_cls", 2),
            ("Amplitude Loss", "loss_A", 3),
            ("Position (mu) Loss", "loss_mu", 4),
            ("Width (sigma) Loss", "loss_sigma", 5),
        ]
        
        for title, key, idx in plots:
            plt.subplot(2, 3, idx)
            plt.plot(self.epochs, train_losses[key], label='Train', linewidth=2)
            plt.plot(self.epochs, test_losses[key], label='Test', linewidth=2)
            plt.title(title)
            plt.xlabel('Epoch')
            plt.ylabel('Loss')
            plt.legend()
            plt.grid(True, alpha=0.3)
            
        # Plot learning rate
        plt.subplot(2, 3, 6)
        plt.plot(self.epochs, self.learning_rates, label='Learning Rate', color='purple', linewidth=2)
        plt.title("Learning Rate")
        plt.xlabel('Epoch')
        plt.ylabel('LR')
        plt.legend()
        plt.grid(True, alpha=0.3)
        # plt.yscale('log')

        plt.tight_layout()
        plt.savefig(save_plot_path, dpi=150)
        print(f"Loss plot saved to {save_plot_path}")
        plt.close()