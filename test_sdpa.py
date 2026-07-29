import pytest
import torch
import torch.nn.functional as F


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
def test_sdpa():
    device = "cuda"
    q = torch.randn(1, 1, 1, 64, device=device, dtype=torch.bfloat16)
    k = torch.randn(1, 1, 10, 64, device=device, dtype=torch.float32)
    v = torch.randn(1, 1, 10, 64, device=device, dtype=torch.float32)

    with torch.autocast(device_type=device, dtype=torch.bfloat16):
        out = F.scaled_dot_product_attention(q, k, v)
    assert out is not None
