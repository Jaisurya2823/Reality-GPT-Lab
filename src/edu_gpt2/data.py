"""Dataset helpers for causal next-token prediction."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor
from torch.utils.data import Dataset


class NextTokenDataset(Dataset[tuple[Tensor, Tensor]]):
    """Return fixed-length input windows and their one-token-shifted targets."""

    def __init__(self, token_ids: list[int] | Tensor, block_size: int) -> None:
        if block_size <= 0:
            raise ValueError("block_size must be positive")
        tensor = torch.as_tensor(token_ids, dtype=torch.long)
        if tensor.ndim != 1:
            raise ValueError("token_ids must be one-dimensional")
        if tensor.numel() <= block_size:
            raise ValueError("Need more tokens than block_size to form a training example")
        self.token_ids = tensor
        self.block_size = block_size

    def __len__(self) -> int:
        return self.token_ids.numel() - self.block_size

    def __getitem__(self, index: int) -> tuple[Tensor, Tensor]:
        x = self.token_ids[index : index + self.block_size]
        y = self.token_ids[index + 1 : index + self.block_size + 1]
        return x, y


@dataclass(frozen=True)
class TokenSplit:
    train: list[int]
    validation: list[int]


def split_token_ids(token_ids: list[int], validation_fraction: float = 0.1) -> TokenSplit:
    if not 0.0 < validation_fraction < 1.0:
        raise ValueError("validation_fraction must be between 0 and 1")
    if len(token_ids) < 3:
        raise ValueError("Need at least three token IDs to split")
    split_at = max(1, min(len(token_ids) - 1, int(len(token_ids) * (1.0 - validation_fraction))))
    return TokenSplit(train=token_ids[:split_at], validation=token_ids[split_at:])
