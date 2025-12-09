import json
import os
from typing import Dict, List
import numpy as np 

class LossTracker:
    """高效的loss跟踪器，支持实时保存和增量更新"""
    
    def __init__(self, save_path: str = "checkpoints/training_history.json", overwrite: bool = False):
        self.save_path = save_path
        self.train_losses: Dict[str, List[float]] = {
            "total": [], "mse": [], "param": [], "bce": []
        }
        self.test_losses: Dict[str, List[float]] = {
            "total": [], "mse": [], "param": [], "bce": []
        }
        self.epochs: List[int] = []
        
        # 如果overwrite为True，则删除旧文件
        if overwrite and os.path.exists(save_path):
            os.remove(save_path)
            print(f"Removed existing log file: {save_path}")

        # 如果存在历史文件，加载它
        if os.path.exists(save_path):
            self.load()
    
    def add_epoch(self, epoch: int, train_loss: Dict[str, float], test_loss: Dict[str, float]):
        """添加一个epoch的loss数据
        Args:
            epoch: epoch number
            train_loss: dict with keys 'total', 'mse', 'param', 'bce'
            test_loss: dict with keys 'total', 'mse', 'param', 'bce'
        """
        self.epochs.append(epoch)
        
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
                if isinstance(train_losses, list): # Old format
                    self.train_losses = {"total": train_losses, "mse": [], "param": [], "bce": []}
                else:
                    self.train_losses = train_losses
                    
                test_losses = data.get("test_losses", {})
                if isinstance(test_losses, list): # Old format
                    self.test_losses = {"total": test_losses, "mse": [], "param": [], "bce": []}
                else:
                    self.test_losses = test_losses
                    
        except (json.JSONDecodeError, FileNotFoundError):
            print(f"Warning: Could not load {self.save_path}, starting fresh")
    
    def to_numpy_arrays(self):
        """转换为numpy数组，用于绘图"""
        return {k: np.array(v) for k, v in self.train_losses.items()}, \
               {k: np.array(v) for k, v in self.test_losses.items()}

    def plot(self, save_plot_path: str = "loss_plot.png"):
        """绘制Loss曲线（四宫格：Total, MSE, Param, BCE）"""
        import matplotlib.pyplot as plt
        train_losses, test_losses = self.to_numpy_arrays()
        if len(self.epochs) == 0:
            print("No data to plot.")
            return

        plt.figure(figsize=(15, 10))
        
        # Define plot configuration
        plots = [
            ("Total Loss", "total", 1),
            ("MSE Loss", "mse", 2),
            ("Parameter Loss", "param", 3),
            ("BCE Loss", "bce", 4)
        ]
        
        for title, key, idx in plots:
            plt.subplot(2, 2, idx)
            plt.plot(self.epochs, train_losses[key], label='Train', linewidth=2)
            plt.plot(self.epochs, test_losses[key], label='Test', linewidth=2)
            plt.title(title)
            plt.xlabel('Epoch')
            plt.ylabel('Loss')
            plt.legend()
            plt.grid(True, alpha=0.3)
            # if len(self.epochs) > 10:  # Apply log scale if many epochs/large range often helpful
            #     plt.yscale('log')

        plt.tight_layout()
        plt.savefig(save_plot_path, dpi=150)
        print(f"Loss plot saved to {save_plot_path}")
        plt.close()