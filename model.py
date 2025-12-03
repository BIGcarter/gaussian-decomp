from sqlite3 import paramstyle
import torch 
import torch.nn as nn 
import torch.nn.functional as F
from attn import ChannelSpectralAttentionBlock

class ConvBlock1D(nn.Module):
    def __init__(self, in_chs: int, out_chs: int, kernel_size: int = 3, 
                 reduction: int = 16, spectral_kernel_size: int = 7,
                 use_attn: bool | str = False):
        super().__init__()
        padding = kernel_size // 2
        self.conv = nn.Conv1d(in_chs, out_chs, kernel_size, padding = padding, bias=False)
        self.norm = nn.BatchNorm1d(out_chs)
        self.act = nn.ReLU(inplace=True)
        self.attn = None
        if use_attn:
            assert use_attn in ['both', 'channel', 'spectral'], "use_attn must be 'both', 'channel' or 'spectral'"
            self.attn = ChannelSpectralAttentionBlock(out_chs, reductionL=reduction, spectral_kernel_size=spectral_kernel_size, mode = use_attn)

        # Projection Residual 
        if in_chs != out_chs:
            self.shortcut = nn.Conv1d(in_chs, out_chs, kernel_size=1, bias=False)
        else:
            self.shortcut = nn.Identity()
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = self.shortcut(x)
        x = self.conv(x)
        x = self.norm(x)
        x = self.act(x)
        if self.attn is not None:
            x = self.attn(x)
        return self.act(x + identity)
 

class GaussianHead(nn.Module):
    def __init__(self, in_chs: int, k_max: int, hidden_mul: int = 2, dropout: float = 0.0):
        super().__init__()
        self.k_max = k_max
        self.hidden = in_chs * hidden_mul
        self.avg_pool = nn.AdaptiveAvgPool1d(1)
        self.mlp = nn.Sequential(
            nn.Linear(in_chs, self.hidden, bias = False),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout) if dropout > 0.0 else nn.Identity(),
            nn.Linear(self.hidden, k_max * 4)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, l = x.shape
        feat = self.avg_pool(x).squeeze(-1) # (B, C)
        raw = self.mlp(feat) # (B, K*4)
        raw = raw.view(b, self.k_max, 4) # (B, K, 4)
        p_raw, A_raw, mu_raw, sigma_raw = raw.unbind(dim = -1) # (B, K)
        p = F.sigmoid(p_raw)
        A = F.softplus(A_raw)
        mu = F.sigmoid(mu_raw)
        sigma = F.softplus(sigma_raw) + 1e-4

        return p, A, mu, sigma


class GaussianSpliter1D(nn.Module):
    def __init__(self, in_chs: int = 1, k_max: int = 6):
        super().__init__()
        self.k_max = k_max
        # stem 1 -> 32
        self.stem = nn.Sequential(
            nn.Conv1d(in_chs, 16, kernel_size=1, bias=False),
            nn.BatchNorm1d(16),
            nn.ReLU(inplace=True),
            nn.Conv1d(16, 32, kernel_size=1, bias=False),
            nn.BatchNorm1d(32),
            nn.ReLU(inplace=True),
        )

        # Blocks
        self.block1 = ConvBlock1D(32, 64, kernel_size=3, use_attn=False)
        self.block2 = ConvBlock1D(64, 64, kernel_size=3, use_attn=False)
        self.block3 = ConvBlock1D(64, 128, kernel_size=3, use_attn='both')
        self.block4 = ConvBlock1D(128, 128, kernel_size=3, use_attn=False)
        self.block5 = ConvBlock1D(128, 128, kernel_size=3, use_attn='both', reduction=16, spectral_kernel_size=7)
        self.head = GaussianHead(128, k_max=k_max)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        x = self.block1(x)
        x = self.block2(x)
        x = self.block3(x)
        x = self.block4(x)
        x = self.block5(x)
        params = self.head(x)
        return params


if __name__ == '__main__':
    b, l, k_max = 1, 512, 6
    model = GaussianSpliter1D(in_chs=1, k_max=k_max)
    x = torch.randn(b, 1, l)
    params = model(x)
    p, A, mu, sigma = params
    print(p.shape, A.shape, mu.shape, sigma.shape)

