import torch 
import torch.nn as nn
import torch.nn.functional as F

class ChannelAttention(nn.Module):
    def __init__(self, channels: int, reductionL: int = 16) -> None:
        super().__init__()
        hidden = max(channels // reductionL, 4)
        self.avg_pool = nn.AdaptiveAvgPool1d(1)
        self.mlp = nn.Sequential(
            nn.Linear(channels, hidden, bias = False),  
            nn.ReLU(inplace=True),
            nn.Linear(hidden, channels, bias=False),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, l = x.shape
        z = self.avg_pool(x).squeeze(-1)      # (B,C,L) -> (B,C,1) -> (B,C)
        attn_weight = torch.sigmoid(self.mlp(z))
        attn_weight = attn_weight.unsqueeze(-1) # (B,C) -> (B,C,1)
        return x * attn_weight

class SpectralAttention(nn.Module):
    def __init__(self, channels: int, kernel_size: int = 7):
        super().__init__()
        padding = kernel_size // 2
        self.conv = nn.Conv1d(channels, 1, kernel_size=kernel_size, padding=padding, bias=True)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        attn_weight = torch.sigmoid(self.conv(x))
        return x * attn_weight

class ChannelSpectralAttentionBlock(nn.Module):
    def __init__(self, channels: int, reductionL: int = 16, spectral_kernel_size: int = 7, mode: str = "both"):
        super().__init__()
        self.mode = mode
        assert self.mode in ["channel", "spectral", "both"], f"Unknown mode: {mode}"
        self.channel_attn = ChannelAttention(channels, reductionL=reductionL)
        self.spectral_attn = SpectralAttention(channels, kernel_size=spectral_kernel_size)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.mode == "channel":
            x = x + self.channel_attn(x)
        elif self.mode == "spectral":
            x = x + self.spectral_attn(x)
        elif self.mode == "both":
            x = x + self.spectral_attn(self.channel_attn(x))

        return x
    