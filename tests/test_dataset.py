import numpy as np
import torch

from moe_lm.dataset import MemmapTokenDataset


def test_memmap_token_dataset(tmp_path):
    dummy_file = tmp_path / "dummy.bin"
    np.arange(100, dtype=np.uint32).tofile(dummy_file)

    block_size = 8
    dataset = MemmapTokenDataset(str(dummy_file), block_size=block_size)

    assert len(dataset) == 100 - block_size

    x, y = dataset[0]
    assert x.shape == (block_size,)
    assert y.shape == (block_size,)
    assert torch.equal(x, torch.arange(8))
    assert torch.equal(y, torch.arange(1, 9))
