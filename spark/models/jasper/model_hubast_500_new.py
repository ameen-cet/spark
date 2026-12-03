import copy
from typing import List, Optional, Tuple
import random
import torch
import torch.nn as nn
import torch.nn.functional as F
from .utils import *
# from utils import *


class Hubert(nn.Module):
    def __init__(self, num_label_embeddings: int = 500, mask: bool = True):
        super().__init__()
        self._mask = mask
        self.feature_extractor = FeatureExtractor()
        self.feature_projection = FeatureProjection()
        self.positional_embedding = PositionalConvEmbedding()
        self.norm = nn.LayerNorm(768)
        self.dropout = nn.Dropout(0.1)
        self.encoder = TransformerEncoder(
            nn.TransformerEncoderLayer(
                768, 12, 3072, activation="gelu", batch_first=True
            ),
            12,
        )
        self.proj = nn.Linear(768, 256)
        self.mask_prob: float = 0.60
        self.masked_spec_embed = nn.Parameter(torch.FloatTensor(768).uniform_())
        self.label_embedding = nn.Embedding(num_label_embeddings, 256)
        self.register_buffer("idx", torch.arange(50).unsqueeze(1) + torch.arange(0, 399, 50))
        self.weights = nn.Parameter(torch.randn(8, 8))
        self.mlp_head_ast = nn.ModuleList([nn.Sequential(
            nn.Linear(768, 256),
            nn.ReLU(),
            nn.Linear(256, 500))
            for _ in range(8)])

    def mask(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        if self._mask:
            mask = compute_mask_indices((x.size(0), x.size(1)), self.mask_prob, x.device)
            x[mask] = self.masked_spec_embed.to(x.dtype)
        return x, mask

    def encode(
        self, x: torch.Tensor, layer: Optional[int] = None
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        x = self.feature_extractor(x)
        x = self.feature_projection(x.transpose(1, 2))
        x, mask = self.mask(x)
        x = x + self.positional_embedding(x)
        x = self.dropout(self.norm(x))
        x = self.encoder(x, output_layer=layer)
        return x, mask

    def logits(self, x: torch.Tensor) -> torch.Tensor:
        logits = torch.cosine_similarity(
            x.unsqueeze(2),
            self.label_embedding.weight.unsqueeze(0).unsqueeze(0),
            dim=-1,
        )
        return logits / 0.1

    def logits_ast(self, x: torch.Tensor) -> torch.Tensor:
        B, T, D = x.shape
        group_size = 8
        block_len = (T + group_size - 1) // group_size

        needed_len = block_len * group_size
        if T < needed_len:
            pad_len = needed_len - T
            pad = torch.zeros(B, pad_len, D, device=x.device, dtype=x.dtype)
            x = torch.cat([x, pad], dim=1)
            T = needed_len

        idx = torch.arange(block_len * group_size, device=x.device).reshape(block_len, group_size)
        selected_x = x[:, idx, :]
        normalized_weights = torch.softmax(self.weights, dim=1)
        factor = normalized_weights.view(1, group_size, 1, group_size, 1).to(x.device)
        weighted_x = (selected_x.unsqueeze(1) * factor).sum(dim=3)
        all_logits = [self.mlp_head_ast[i](weighted_x[:, i, :, :]) for i in range(group_size)]
        out = torch.stack(all_logits, dim=1)
        target_len = 50
        curr_len = out.size(2)
        if curr_len < target_len:
            pad_len = target_len - curr_len
            pad = torch.zeros(B, 8, pad_len, 500, device=out.device, dtype=out.dtype)
            out = torch.cat([out, pad], dim=2)
        elif curr_len > target_len:
            out = out[:, :, :target_len, :]
        return out

    @staticmethod
    def get_feat_extract_output_lengths(input_lengths: torch.Tensor) -> torch.Tensor:
        """Map raw waveform sample counts to the FeatureExtractor's output frame count.

        Mirrors FeatureExtractor's conv stack exactly (kernel, stride pairs below) so the
        returned lengths tell us how many of the output frames correspond to real audio
        versus zero-padding, instead of assuming every frame is valid.
        """
        conv_kernel_strides = [(10, 5), (3, 2), (3, 2), (3, 2), (3, 2), (2, 2), (2, 2)]
        lengths = input_lengths.clone().to(torch.long)
        for kernel_size, stride in conv_kernel_strides:
            lengths = torch.div(lengths - kernel_size, stride, rounding_mode="floor") + 1
        return lengths.clamp(min=0)

    def extract_features(
        self,
        wavs: torch.Tensor,
        input_lengths: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """Run the frozen feature stack and return per-layer hidden states plus a
        frame-level validity mask (True = real audio, False = padding-derived frame).

        When input_lengths is None the returned mask is None and every frame is treated
        as valid, matching the previous behaviour.
        """
        self.eval()
        with torch.no_grad():
            x = self.feature_extractor(wavs)
            x = self.feature_projection(x.transpose(1, 2))
            x = x + self.positional_embedding(x)
            x = self.dropout(self.norm(x))

            frame_mask = None
            key_padding_mask = None
            if input_lengths is not None:
                out_lengths = self.get_feat_extract_output_lengths(input_lengths).to(x.device)
                frame_idx = torch.arange(x.size(1), device=x.device).unsqueeze(0)
                frame_mask = frame_idx < out_lengths.unsqueeze(1)
                key_padding_mask = ~frame_mask

            hidden_states = []
            for i, layer in enumerate(self.encoder.layers):
                x = layer(x, src_key_padding_mask=key_padding_mask)
                hidden_states.append(x)
        all_layer_out = torch.stack(hidden_states, dim=0)

        return all_layer_out, frame_mask

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        x, mask = self.encode(x)
        logits_ast = self.logits_ast(x)
        x = self.proj(x)
        logits_hubert = self.logits(x)
        return logits_hubert, logits_ast, mask


class FeatureExtractor(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv0 = nn.Conv1d(1, 512, 10, 5, bias=False)
        self.norm0 = nn.GroupNorm(512, 512)
        self.conv1 = nn.Conv1d(512, 512, 3, 2, bias=False)
        self.conv2 = nn.Conv1d(512, 512, 3, 2, bias=False)
        self.conv3 = nn.Conv1d(512, 512, 3, 2, bias=False)
        self.conv4 = nn.Conv1d(512, 512, 3, 2, bias=False)
        self.conv5 = nn.Conv1d(512, 512, 2, 2, bias=False)
        self.conv6 = nn.Conv1d(512, 512, 2, 2, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.gelu(self.norm0(self.conv0(x)))
        x = F.gelu(self.conv1(x))
        x = F.gelu(self.conv2(x))
        x = F.gelu(self.conv3(x))
        x = F.gelu(self.conv4(x))
        x = F.gelu(self.conv5(x))
        x = F.gelu(self.conv6(x))
        return x


class FeatureProjection(nn.Module):
    def __init__(self):
        super().__init__()
        self.norm = nn.LayerNorm(512)
        self.projection = nn.Linear(512, 768)
        self.dropout = nn.Dropout(0.1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.norm(x)
        x = self.projection(x)
        x = self.dropout(x)
        return x


class PositionalConvEmbedding(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Conv1d(
            768,
            768,
            kernel_size=128,
            padding=128 // 2,
            groups=16,
        )
        self.conv = nn.utils.parametrizations.weight_norm(
            self.conv, name="weight", dim=2
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv(x.transpose(1, 2))
        x = F.gelu(x[:, :, :-1])
        return x.transpose(1, 2)


class TransformerEncoder(nn.Module):
    def __init__(
        self, encoder_layer: nn.TransformerEncoderLayer, num_layers: int
    ) -> None:
        super(TransformerEncoder, self).__init__()
        self.layers = nn.ModuleList(
            [copy.deepcopy(encoder_layer) for _ in range(num_layers)]
        )
        self.num_layers = num_layers

    def forward(
        self,
        src: torch.Tensor,
        mask: torch.Tensor = None,
        src_key_padding_mask: torch.Tensor = None,
        output_layer: Optional[int] = None,
    ) -> torch.Tensor:
        output = src
        for layer in self.layers[:output_layer]:
            output = layer(
                output, src_mask=mask, src_key_padding_mask=src_key_padding_mask
            )
        return output
