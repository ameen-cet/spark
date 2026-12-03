from typing import Optional

import torch
import torch.nn as nn


class Downsampler(nn.Module):
    """Frame-CONCATENATION downsampler (speech_only variant).

    train_pipeline's Downsampler average-pools k adjacent encoder frames into
    one vector -- fine for coarse tasks (emotion, MCQ), but it destroys the
    fine temporal detail verbatim ASR needs: at k=8 each output token blends
    ~160ms (~2 phonemes) into a single mean. This variant instead CONCATENATES
    the k frames along the feature dim (SLAM-ASR-style), which reduces the
    token rate identically while preserving all information; the projector
    then learns the compression.

    Consequence for configuration: output feature dim = d_in * k, so the
    projector input must match. With HuBERT d=768 and k=4:
        --downsample_factor 4  --d_in 3072
    gives 50Hz/4 = 12.5 tokens/sec (vs 6.25 at the old k=8), i.e. 200 audio
    tokens for a 16s clip.

    Interface-compatible with the train_pipeline version (same class name,
    same forward(x, mask=...) signature), so tinyalm_new.py needs no changes.
    The mask argument is accepted for compatibility; windows containing padded
    frames keep those frames' (near-zero) values in the concatenation, and
    window validity is handled by AudioDownSampler exactly as before.
    """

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
    """Downsamples a frame-level validity mask by downsample_factor.

    Identical to the train_pipeline version: a downsampled bin is valid if ANY
    of the underlying frames were valid.
    """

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
