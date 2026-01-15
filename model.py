import torch 
import math
import torch.nn as nn 
import torch.nn.functional as F
from typing import Optional, List
from attn import ChannelSpectralAttentionBlock
import copy
import argparse

class ResidualBlock1D(nn.Module):
    ## residual block : conv - bn - act - conv - bn - (attn) - shortcut - act
    def __init__(
        self, 
        in_channels: int,
        out_channels: int,
        stride: int = 1,
        dilation: int = 1,
        use_bn: bool = True,
        use_attn: str = None,
        reduction: int = 16,
        spectral_kernel_size: int = 7,
    ):

        super().__init__()
        
        self.expansion = 1
        # bias = not use_bn  
        bias = True
        # I use Groupnorm here, no need for disable bias

        padding = dilation

        if stride > 1 and dilation > 1:
            raise ValueError("stride>1 and dilation>1 should not be used together.")

        self.conv1 = nn.Conv1d(
            in_channels,
            out_channels,
            kernel_size=3,
            padding=padding,
            stride=stride,
            bias=bias,
            dilation=dilation,
        )
        self.bn1 = nn.GroupNorm(min(32, out_channels), out_channels) if use_bn else nn.Identity()
        self.act1 = nn.ReLU(inplace=True)

        self.conv2 = nn.Conv1d(
            out_channels,
            out_channels * self.expansion,
            kernel_size=3,
            padding=padding,
            stride=1,
            bias=bias,
            dilation=dilation,
        )
        out_c2 = out_channels * self.expansion
        self.bn2 = nn.GroupNorm(min(32, out_c2), out_c2) if use_bn else nn.Identity()
        self.act2 = nn.ReLU(inplace=True)

        self.attn = None
        if use_attn:
            if use_attn == 'channel':
                self.attn = ChannelAttention(out_channels * self.expansion, reduction=reduction)
            elif use_attn == 'spectral':
                self.attn = SpectralAttention(out_channels * self.expansion, kernel_size=spectral_kernel_size)
            elif use_attn == 'both':
                self.attn = ChannelSpectralAttentionBlock(out_channels * self.expansion, reduction=reduction, spectral_kernel_size=spectral_kernel_size)
            else:
                raise ValueError(f"Unknown attention type: {use_attn}")

        if stride != 1 or in_channels != out_channels * self.expansion:
            out_c_sc = out_channels * self.expansion
            self.shortcut = nn.Sequential(
                nn.Conv1d(
                    in_channels,
                    out_c_sc,
                    kernel_size=1,
                    stride=stride,
                    bias=bias,
                ),
                nn.GroupNorm(min(32, out_c_sc), out_c_sc) if use_bn else nn.Identity(),
            )
        else:
            self.shortcut = nn.Identity()
        
    def forward(self, x):
        identity = x
        out = self.conv1(x)
        out = self.bn1(out)
        out = self.act1(out)

        out = self.conv2(out)
        out = self.bn2(out)
        
        if self.attn:
            out = self.attn(out)
        
        identity = self.shortcut(identity)
        out = out + identity

        out = self.act2(out)
        return out 


class PositionEmbedding1D(nn.Module):
    def __init__(self, d_model:int = 128, temperature = 10000):
        super().__init__()
        self.d_model = d_model
        self.temperature = temperature
    
    def forward(self, B: int, L: int, device = None):
        positions = torch.arange(0, L, dtype=torch.float32, device=device).unsqueeze(1) # L, 1
        dim_term = torch.arange(0, self.d_model, 2, dtype=torch.float32, device=device) # 2i
        dim_term = self.temperature ** (dim_term / self.d_model) # 10000^(2i/d) 
        angles = positions / dim_term # L, d_model

        pe = torch.zeros((L, self.d_model), device=device) # L, d_model
        pe[:, 0::2] = angles.sin()
        pe[:, 1::2] = angles.cos()
        pe = pe.unsqueeze(1).repeat(1, B, 1)  # L, B, d_model
        return pe.permute(1, 2, 0) # B, C, L




class MLP(nn.Module):
    def __init__(self, D, output_dim=1, d_ratio=4):
        super().__init__()
        d = D // d_ratio
        self.ln = nn.LayerNorm(D)
        self.down = nn.Linear(D, d)
        self.up   = nn.Linear(d, D)
        self.out  = nn.Linear(D, output_dim)

    def forward(self, x):
        h = self.ln(x)  # pre-norm
        z = F.gelu(self.down(h))
        h = h + self.up(z)     # residual bottleneck
        logit = self.out(h)
        return logit



class TransformerEncoderLayer(nn.Module):
    def __init__(self, d_model, nhead, dim_feedforward, dropout = 0.1, activation = 'relu', normalize_before = False):
        super().__init__()
        self.self_attn = nn.MultiheadAttention(d_model, nhead, dropout=dropout)
        # feedforward
        self.linear1 = nn.Linear(d_model, dim_feedforward)
        self.dropout = nn.Dropout(dropout)
        self.linear2 = nn.Linear(dim_feedforward, d_model)

        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)

        self.activation = _get_activation_fn(activation)
        self.normalize_before = normalize_before

    def with_pos_embed(self, x, pos):
        return x if pos is None else x + pos
    
    def forward_pre(
        self, 
        src, 
        src_mask: Optional[torch.Tensor] = None, 
        src_key_padding_mask: Optional[torch.Tensor] = None,
         pos: Optional[torch.Tensor] = None,
    ):
        src2 = self.norm1(src)
        q = k = self.with_pos_embed(src2, pos)
        src2 = self.self_attn(q, k, value = src2, attn_mask = src_mask, key_padding_mask = src_key_padding_mask, average_attn_weights=False)[0]
        src = src + self.dropout1(src2)

        src2 = self.norm2(src)
        src2 = self.linear2(self.dropout(self.activation(self.linear1(src2))))
        src = src + self.dropout2(src2)
        return src
    
    def forward_post(
        self,
        src,
        src_mask: Optional[torch.Tensor] = None, 
        src_key_padding_mask: Optional[torch.Tensor] = None,
        pos: Optional[torch.Tensor] = None,
    ):
        q = k = self.with_pos_embed(src, pos)
        src2 = self.self_attn(q, k, value = src, attn_mask = src_mask, key_padding_mask = src_key_padding_mask)[0]
        src = src + self.dropout1(src2)
        src = self.norm1(src)

        src2 = self.linear2(self.dropout(self.activation(self.linear1(src))))
        src = src + self.dropout2(src2)
        src = self.norm2(src)
        return src

    def forward(self, src, src_mask, src_key_padding_mask, pos):
        if self.normalize_before:
            return self.forward_pre(src, src_mask, src_key_padding_mask, pos)
        else:
            return self.forward_post(src, src_mask, src_key_padding_mask, pos)

class TransformerDecoderLayer(nn.Module):
    def __init__(self, d_model, nhead, dim_feedforward, dropout = 0.1, activation = "relu", normalize_before = False):
        super().__init__()
        self.self_attn = nn.MultiheadAttention(d_model, nhead, dropout=dropout)
        self.multihead_attn = nn.MultiheadAttention(d_model, nhead, dropout=dropout)

        self.linear1 = nn.Linear(d_model, dim_feedforward)
        self.dropout = nn.Dropout(dropout)
        self.linear2 = nn.Linear(dim_feedforward, d_model)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.norm3 = nn.LayerNorm(d_model)
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)
        self.dropout3 = nn.Dropout(dropout)

        self.activation = _get_activation_fn(activation)
        self.normalize_before = normalize_before

    def with_pos_embed(self, x, pos: Optional[torch.Tensor]):
        return x if pos is None else x + pos

    def forward_pre(
        self, tgt, memory,
        tgt_mask: Optional[torch.Tensor] = None, memory_mask: Optional[torch.Tensor] = None,
        tgt_key_padding_mask: Optional[torch.Tensor] = None, memory_key_padding_mask: Optional[torch.Tensor] = None,
        pos: Optional[torch.Tensor] = None, query_pos: Optional[torch.Tensor] = None,
    ):
        tgt2 = self.norm1(tgt)
        q = k = self.with_pos_embed(tgt2, query_pos)
        tgt2 = self.self_attn(q, k, value = tgt2, attn_mask = tgt_mask, key_padding_mask = tgt_key_padding_mask)[0]
        tgt = tgt + self.dropout1(tgt2)

        tgt2 = self.norm2(tgt)
        tgt2 = self.multihead_attn(
            query = self.with_pos_embed(tgt2, query_pos),
            key = self.with_pos_embed(memory, pos),
            value = memory,
            attn_mask = memory_mask,
            key_padding_mask = memory_key_padding_mask)[0]
        tgt = tgt + self.dropout2(tgt2)

        tgt2 = self.norm3(tgt)
        tgt2 = self.linear2(self.dropout(self.activation(self.linear1(tgt2))))
        tgt = tgt + self.dropout3(tgt2)

        return tgt

    def forward_post(
        self, tgt, memory,
        tgt_mask: Optional[torch.Tensor] = None, memory_mask: Optional[torch.Tensor] = None,
        tgt_key_padding_mask: Optional[torch.Tensor] = None, memory_key_padding_mask: Optional[torch.Tensor] = None,
        pos: Optional[torch.Tensor] = None, query_pos: Optional[torch.Tensor] = None,
    ):
        q = k = self.with_pos_embed(tgt, query_pos)
        tgt2 = self.self_attn(q, k, value = tgt, attn_mask = tgt_mask, key_padding_mask = tgt_key_padding_mask)[0]
        tgt = tgt + self.dropout1(tgt2)
        tgt = self.norm1(tgt)

        tgt2 = self.multihead_attn(
            query = self.with_pos_embed(tgt, query_pos),
            key = self.with_pos_embed(memory, pos),
            value = memory,
            attn_mask = memory_mask,
            key_padding_mask = memory_key_padding_mask)[0]
        tgt = tgt + self.dropout2(tgt2)
        tgt = self.norm2(tgt)

        tgt2 = self.linear2(self.dropout(self.activation(self.linear1(tgt))))
        tgt = tgt + self.dropout3(tgt2)
        tgt = self.norm3(tgt)

        return tgt

    def forward(self, tgt, memory,
                tgt_mask: Optional[torch.Tensor] = None, memory_mask: Optional[torch.Tensor] = None,
                tgt_key_padding_mask: Optional[torch.Tensor] = None, memory_key_padding_mask: Optional[torch.Tensor] = None,
                pos: Optional[torch.Tensor] = None, query_pos: Optional[torch.Tensor] = None,
    ):
        if self.normalize_before:
            return self.forward_pre(tgt, memory, 
                                    tgt_mask, memory_mask, 
                                    tgt_key_padding_mask, memory_key_padding_mask, 
                                    pos, query_pos)
        else:
            return self.forward_post(tgt, memory, 
                                     tgt_mask, memory_mask, 
                                     tgt_key_padding_mask, memory_key_padding_mask, 
                                     pos, query_pos)

def _get_clone(module, N):
    return nn.ModuleList([copy.deepcopy(module) for i in range(N)])

class TransformerEncoder(nn.Module):
    def __init__(self, encoder_layer, num_layers, norm = None):
        super().__init__()
        self.layers = _get_clone(encoder_layer, num_layers)
        self.num_layers = num_layers
        self.norm = norm
    
    def forward(self, 
                src, src_mask: Optional[torch.Tensor] = None,
                src_key_padding_mask: Optional[torch.Tensor] = None,
                pos: Optional[torch.Tensor] = None):
        output = src
        for layer in self.layers:
            output = layer(output, src_mask, src_key_padding_mask, pos)
        if self.norm is not None:
            output = self.norm(output)

        return output

class TransformerDecoder(nn.Module):
    def __init__(self, decoder_layer, num_layers, norm = None, return_intermediate = False):
        super().__init__()
        self.layers = _get_clone(decoder_layer, num_layers)
        self.num_layers = num_layers
        self.norm = norm
        self.return_intermediate = return_intermediate

    def forward(self, tgt, memory, 
                tgt_mask: Optional[torch.Tensor] = None, memory_mask: Optional[torch.Tensor] = None,
                tgt_key_padding_mask: Optional[torch.Tensor] = None, memory_key_padding_mask: Optional[torch.Tensor] = None,
                pos: Optional[torch.Tensor] = None, query_pos: Optional[torch.Tensor] = None,):
        output = tgt
        intermediate = []
        for layer in self.layers:
            output = layer(output, memory, 
                           tgt_mask, memory_mask, 
                           tgt_key_padding_mask, memory_key_padding_mask, 
                           pos, query_pos)
            if self.return_intermediate:
                intermediate.append(self.norm(output))

        if self.norm is not None:
            output = self.norm(output)
            if self.return_intermediate:
                intermediate.pop()
                intermediate.append(output)
        if self.return_intermediate:
            return torch.stack(intermediate) 

        return output.unsqueeze(0)

class DETRTransformer(nn.Module):
    def __init__(
        self,
        d_model: int = 128,
        nhead: int = 4,
        num_encoder_layers: int = 4, 
        num_decoder_layers: int = 4,
        dim_feedforward: int = 256,
        dropout: float = 0.1,
        activation: str = "relu",
        normalize_before: bool = True,
        return_intermediate_dec: bool = False,
    ):
        super().__init__()

        encoder_layer = TransformerEncoderLayer(d_model, nhead, dim_feedforward, dropout, activation, normalize_before)
        encoder_norm = nn.LayerNorm(d_model) if normalize_before else None
        self.encoder = TransformerEncoder(encoder_layer, num_encoder_layers, encoder_norm)

        decoder_layer = TransformerDecoderLayer(d_model, nhead, dim_feedforward, dropout, activation, normalize_before)
        decoder_norm = nn.LayerNorm(d_model) 
        self.decoder = TransformerDecoder(decoder_layer, num_decoder_layers, decoder_norm, return_intermediate_dec)

        self._reset_parameters()

        self.d_model = d_model
        self.nhead = nhead
    
    def _reset_parameters(self):
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)
    
    def forward(self, src, mask, query_embed, pos_embed):
        B, C, L = src.shape
        src = src.permute(2, 0, 1)  # L, B, C
        pos_embed = pos_embed.permute(2, 0, 1)  # L, B, C
        query_embed = query_embed.unsqueeze(1).repeat(1, B, 1) # K_max, B, d_model
        
        tgt = torch.zeros_like(query_embed)
        memory = self.encoder(src, pos=pos_embed)
        hs = self.decoder(tgt, memory, memory_key_padding_mask=mask, pos=pos_embed, query_pos=query_embed)  # L, B, C
        return hs.transpose(1, 2), memory.permute(1, 2, 0)  # B, C, L



def _get_activation_fn(activation):
    if activation == "relu":
        return F.relu
    elif activation == "gelu":
        return F.gelu
    raise RuntimeError("activation should be relu/gelu, not {}".format(activation))



def build_transformer(args):
    return DETRTransformer(
        d_model = args.d_model,
        nhead = args.nhead,
        num_encoder_layers = args.num_encoder_layers,
        num_decoder_layers = args.num_decoder_layers,
        dim_feedforward = args.dim_feedforward,
        dropout = args.dropout,
        normalize_before = args.normalize_before,
        return_intermediate_dec = args.return_intermediate_dec,
    )


class GaussianDETR1D(nn.Module):
    def __init__(
        self,
        d_model: int = 128,
        nhead: int = 4,
        num_encoder_layers: int = 4,
        num_decoder_layers: int = 6,
        dim_feedforward: int = 256,
        dropout: float = 0.1,
        K_max: int = 10,
        max_len: int = 1024,
    ):
        super().__init__()
        self.K_max = K_max
        self.d_model = d_model


        # stem  
        # channel number: original 1 , add CoordConv 2, add CoordConv+SigmaConv 3
        self.stem = nn.Sequential(      
            nn.Conv1d(1, 32, kernel_size = 7, stride = 1, padding = 3, bias = False),  # 2xL -> 32xL (1 spectral + 1 coord)
            nn.GroupNorm(8, 32),
            nn.ReLU(inplace=True),
        )

        # stage 1: no downsampling, 32xL -> 64xL
        self.stage1 = nn.Sequential(
            ResidualBlock1D(32, 64, stride = 1, use_bn = True, use_attn=None),
            ResidualBlock1D(64, 64, stride = 1, use_bn = True, use_attn=None),
            ResidualBlock1D(64, 64, stride = 1, use_bn = True, use_attn=None),
        )

        # downsampling1: 64xL -> 128xL/2
        
        self.down1 = nn.Sequential(
            nn.Conv1d(64, 128, kernel_size = 3, stride = 2, padding = 1, bias = False),
            nn.GroupNorm(32, 128),
            nn.ReLU(inplace=True),
        )

        ## exp: no downsampling, set strude =`1, but dilation = 2`
        # self.down1 = nn.Sequential(
        #     nn.Conv1d(64, 128, kernel_size = 3, stride = 1, dilation = 2, padding = 1, bias = True),
        #     nn.GroupNorm(32, 128),
        #     nn.ReLU(inplace=True),
        # )

        # stage 2: no downsampling, 128xL/2 -> 128xL/2
        self.stage2 = nn.Sequential(
            ResidualBlock1D(128, 128, stride = 1, use_bn = True, use_attn=None),
            ResidualBlock1D(128, 128, stride = 1, use_bn = True, use_attn=None),
            ResidualBlock1D(128, 128, stride = 1, use_bn = True, use_attn=None),
        )

        # downsampling2: 128*L/2 -> 128*L/4
        self.down2 = nn.Sequential(
            nn.Conv1d(128, 128, kernel_size = 3, stride = 2, padding = 1, bias = False),
            nn.GroupNorm(32, 128),
            nn.ReLU(inplace=True),
        )

        ## exp: no downsampling, set strude =`1, but dilation = 4
        # self.down2 = nn.Sequential(
        #     nn.Conv1d(128, 128, kernel_size = 3, stride = 1, dilation = 4, padding = 1, bias = True),
        #     nn.GroupNorm(32, 128),
        #     nn.ReLU(inplace=True),
        # )


        # stage 3: no downsampling, 128*L/4 -> 128*L/4
        self.stage3 = nn.Sequential(
            ResidualBlock1D(128, 128, stride = 1, use_bn = True, use_attn=None),
            ResidualBlock1D(128, 128, stride = 1, use_bn = True, use_attn=None),
            ResidualBlock1D(128, 128, stride = 1, use_bn = True, use_attn=None),
        )

        # positional embedding
        self.pos_embed = PositionEmbedding1D(d_model)
        
        # transformer  
        args = argparse.Namespace(
            d_model = d_model,
            nhead = nhead,
            num_encoder_layers = num_encoder_layers,
            num_decoder_layers = num_decoder_layers,
            dim_feedforward = dim_feedforward,
            dropout = dropout,
            normalize_before = True,
            return_intermediate_dec = False,
        )
        self.transformer = build_transformer(args)

        self.query_embed = nn.Embedding(K_max, d_model) # learnable query

        # heads
        self.class_head = MLP(d_model, output_dim=1, d_ratio=4)  # (L, B, D) -> (L, B, 1) , peak prob (sigmoid)
        self.param_head = MLP(d_model, output_dim=3, d_ratio=2)  # (L, B, D) -> (L, B, 3) , (A, mu, sigma)
        
        self._init_heads()

    def _init_heads(self):
        prior_prob = 0.01
        bias_value = -math.log((1 - prior_prob) / prior_prob)
        
        nn.init.constant_(self.class_head.out.bias, bias_value)
        nn.init.constant_(self.param_head.out.bias, 0.0)
        
        bias_A = math.log(math.exp(0.1) - 1)
        bias_mu = 0.0
        bias_sigma = math.log(math.exp(0.01) - 1)
        
        self.param_head.out.bias.data = torch.tensor([bias_A, bias_mu, bias_sigma])

    def backbone(self, x):
        x = self.stem(x)    # 1xL -> 32xL
        x = self.stage1(x)  # 32xL -> 64xL
        x = self.down1(x)   # 64xL -> 128xL/2
        x = self.stage2(x)  # 128xL/2 -> 128xL/2
        x = self.down2(x)   # 128xL/2 -> 128xL/4
        x = self.stage3(x)  # 128xL/4 -> 128xL/4
        return x
    
    def forward(self, x):
        B, C, L = x.shape
        ###==========================================================
        ### Organizing Input features 
        ###==========================================================
        # add CoordConv and SigmaConv feature channels

        # 1. baseline
        # do nothing

        grid = torch.linspace(0, 1, L, device=x.device, dtype=x.dtype)
        grid = grid.view(1, 1, L).expand(B, 1, L)
        sigma_grid = grid**2
        
        # 2. CoordConv
        # x = torch.cat([x, grid], dim=1)

        # 3. CoordConv + sigmaconv
        # x = torch.cat([x, grid, sigma_grid], dim=1)

        ###==========================================================

        # self.backbone = torch.compile(self.backbone)
        feat = self.backbone(x)
        B, C_enc, L_enc = feat.shape

        # for future improvement: add mask for padding
        mask = None

        pos_embed = self.pos_embed(B, L_enc, device=feat.device) 
        query_embed = self.query_embed.weight

        hs, memory = self.transformer(feat, mask, query_embed, pos_embed)
        hs = hs[0]

        # heads 
        logits = self.class_head(hs) # B x K_max x 2
        raw_params = self.param_head(hs) # B x K_max x 3

        a_raw, mu_raw, sigma_raw = raw_params.unbind(dim = -1)
        A = F.softplus(a_raw)
        mu = F.sigmoid(mu_raw)
        sigma = F.softplus(sigma_raw) + 1e-4
        
        pred_params = torch.stack([A, mu, sigma], dim=-1)

        return {
            "pred_logits": logits,
            "pred_params": pred_params,
        }


if __name__ == '__main__':
    b, l, k_max = 1, 512, 6
    model = GaussianDETR1D(K_max=k_max, max_len=l)
    x = torch.randn(b, 1, l)
    out = model(x)
    print("Logits shape:", out["pred_logits"].shape)
    print("Params shape:", out["pred_params"].shape)
    print("Params shape (A, mu, sigma):", out["pred_params"][:, :, 0].shape, out["pred_params"][:, :, 1].shape, out["pred_params"][:, :, 2].shape)

