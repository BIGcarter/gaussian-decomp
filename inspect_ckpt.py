import torch
import sys

try:
    path = "/home/maixf/code/astro_dl/gaussian_decomp/checkpoints/best_model.pth"
    ckpt = torch.load(path, map_location='cpu')
    sd = ckpt['model_state_dict'] if 'model_state_dict' in ckpt else ckpt
    
    # Check layers
    encoder_layers = [k for k in sd.keys() if "transformer.encoder.layers" in k]
    max_layer = -1
    for k in encoder_layers:
        parts = k.split('.')
        # transformer.encoder.layers.N...
        # parts: ['transformer', 'encoder', 'layers', 'N', ...]
        if len(parts) > 3 and parts[3].isdigit():
            idx = int(parts[3])
            if idx > max_layer: max_layer = idx
            
    print(f"Max encoder layer index: {max_layer}")
    print(f"Num encoder layers: {max_layer + 1}")

except Exception as e:
    print(f"Error: {e}")
