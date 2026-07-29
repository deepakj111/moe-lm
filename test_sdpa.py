import torch
import torch.nn.functional as F

device = 'cuda'
q = torch.randn(1, 1, 1, 64, device=device, dtype=torch.bfloat16)
k = torch.randn(1, 1, 10, 64, device=device, dtype=torch.float32)
v = torch.randn(1, 1, 10, 64, device=device, dtype=torch.float32)

try:
    with torch.autocast(device_type=device, dtype=torch.bfloat16):
        out = F.scaled_dot_product_attention(q, k, v)
    print("Success")
except Exception as e:
    print("Failed:", repr(e))

