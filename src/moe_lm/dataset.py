"""Memory-mapped dataset for autoregressive token sequence sampling."""

from typing import Any

import numpy as np
import torch
from torch.utils.data import Dataset


class MemmapTokenDataset(Dataset[tuple[torch.Tensor, torch.Tensor]]):
    """Serves contiguous (input, target) token windows from a flat binary file."""

    def __init__(self, file_path: str, block_size: int, dtype: Any = np.uint32):
        self.data = np.memmap(file_path, dtype=dtype, mode="r")
        self.block_size = block_size
        if len(self.data) <= self.block_size:
            raise ValueError(
                f"Dataset length ({len(self.data)}) must exceed block_size ({self.block_size})."
            )

    def __len__(self) -> int:
        # Leave 1 extra token for the shifted next-token target.
        return len(self.data) - self.block_size

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        chunk = self.data[idx : idx + self.block_size + 1]
        # Embedding lookup requires int64 indices.
        chunk_tensor = torch.from_numpy(chunk.astype(np.int64))
        return chunk_tensor[:-1], chunk_tensor[1:]
