"""Frozen JASPER backbone with learnable layer weights."""

import os
from typing import Optional, Tuple

import torch
import torch.nn as nn

from .model_hubast_500_new import Hubert
import logging

logger = logging.getLogger(__name__)

_CHECKPOINT_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..",
                                "checkpoints", "jasper_backbone.safetensors")
class JasperEncoder(nn.Module):

    def __init__(self, checkpoint_path: Optional[str] = None, num_layers: int = 12, **kwargs):
        super().__init__()

        self.model = Hubert()

        ckpt_path = checkpoint_path or os.environ.get("SPARK_JASPER", _CHECKPOINT_PATH)
        if ckpt_path.endswith(".safetensors"):
            from safetensors.torch import load_file
            backbone = load_file(ckpt_path)
        else:
            backbone = torch.load(ckpt_path, map_location="cpu")["hubert"]
        load_info = self.model.load_state_dict(backbone, strict=False)

        logger.debug(f"JASPER missing keys: {load_info.missing_keys}")
        logger.debug(f"JASPER unexpected keys: {load_info.unexpected_keys}")

        for p in self.model.parameters():
            p.requires_grad = False

        self.model.eval()

        self.num_layers = num_layers
        self.layer_weights = nn.Parameter(torch.zeros(num_layers))
        self.output_dim = 768

    def train(self, mode: bool = True):
        return super().train(False)

    def forward(
        self,
        audio: torch.Tensor,
        audio_lengths: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        audio_in = audio.unsqueeze(1)

        input_lengths = audio_lengths if audio_lengths is not None else None

        with torch.no_grad():
            feats, frame_mask = self.model.extract_features(audio_in, input_lengths=input_lengths)

        if feats.size(0) != self.num_layers:
            raise ValueError(
                f"Backbone returned {feats.size(0)} layer outputs but layer_weights "
                f"was sized for num_layers={self.num_layers}."
            )

        weights = torch.softmax(self.layer_weights, dim=0).view(-1, 1, 1, 1)
        combined = (feats * weights.to(dtype=feats.dtype)).sum(dim=0)

        return combined, frame_mask


if __name__ == "__main__":
    model = JasperEncoder()
    print(model.layer_weights)
    audio = torch.randn(2, 16000)
    lengths = torch.tensor([16000, 8000])
    output, mask = model(audio, audio_lengths=lengths)
    print("Output shape:", output.shape)
    print("Mask shape:", None if mask is None else mask.shape)
    output.sum().backward()
    print("layer_weights grad:", model.layer_weights.grad)
