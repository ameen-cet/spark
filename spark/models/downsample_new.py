"""Downsampling of encoder frames before the projector."""

from typing import Optional

import torch
import torch.nn as nn


class Downsampler(nn.Module):

    def __init__(self, downsample_factor: int = 4):
        super().__init__()
        self.downsample_factor = downsample_factor

    def forward(self, x: torch.Tensor, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        k = self.downsample_factor
        batch_size, seq_len, dim = x.shape
        trunc_len = (seq_len // k) * k

        if trunc_len == 0:
            return x.new_zeros((batch_size, 0, dim * k))

        x = x[:, :trunc_len, :].reshape(batch_size, trunc_len // k, k * dim)
        return x


class AudioDownSampler(nn.Module):

    def __init__(self, downsample_factor: int = 4):
        super().__init__()
        self.downsample_factor = downsample_factor

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        k = self.downsample_factor
        batch_size, seq_len = x.shape
        trunc_len = (seq_len // k) * k

        if trunc_len == 0:
            return x.new_zeros((batch_size, 0), dtype=torch.int64)

        x = x[:, :trunc_len].float().reshape(batch_size, trunc_len // k, k)
        return (x.sum(dim=2) > 0).to(torch.int64)
