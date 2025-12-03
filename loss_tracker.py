import json
import os
from typing import Dict, List
import numpy as np 

class LossTracker:
    """高效的loss跟踪器，支持实时保存和增量更新"""
    
    def __init__(self, save_path: str = "checkpoints/training_history.json", overwrite: bool = False):
        self.save_path = save_path
        self.train_losses: List[float] = []
        self.test_losses: List[float] = []
        self.epochs: List[int] = []
        
        # 如果overwrite为True，则删除旧文件
        if overwrite and os.path.exists(save_path):
            os.remove(save_path)
            print(f"Removed existing log file: {save_path}")

        # 如果存在历史文件，加载它
        if os.path.exists(save_path):
            self.load()
    
    def add_epoch(self, epoch: int, train_loss: float, test_loss: float):
        """添加一个epoch的loss数据"""
        self.epochs.append(epoch)
        self.train_losses.append(train_loss)
        self.test_losses.append(test_loss)
        self.save()  # 实时保存
    
    def save(self):
        """保存到JSON文件（增量更新）"""
        data = {
            "epochs": self.epochs,
            "train_losses": self.train_losses,
            "test_losses": self.test_losses,
            "metadata": {
                "total_epochs": len(self.epochs),
                "best_test_loss": min(self.test_losses) if self.test_losses else None,
                "best_epoch": self.epochs[self.test_losses.index(min(self.test_losses))] if self.test_losses else None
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
                self.train_losses = data.get("train_losses", [])
                self.test_losses = data.get("test_losses", [])
        except (json.JSONDecodeError, FileNotFoundError):
            print(f"Warning: Could not load {self.save_path}, starting fresh")
    
    def to_numpy_arrays(self):
        """转换为numpy数组，用于绘图"""
        return np.array(self.train_losses), np.array(self.test_losses)