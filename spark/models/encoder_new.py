from typing import Optional, Tuple

import torch
import torch.nn as nn
# from .jasper.jasper_new import JasperEncoder
from .jasper.jasper_layersum_new import JasperEncoder

class ALMEncoder(nn.Module):
    """Wraps JasperEncoder and threads real audio_lengths through instead of
    silently discarding them (see jasper_new.JasperEncoder for the underlying fix).
    """

    def __init__(self, checkpoint_path: Optional[str] = None):
        super().__init__()
        self.encoder = JasperEncoder(checkpoint_path=checkpoint_path)

    def train(self, mode: bool = True):
        # Backstop: keep this wrapper (and therefore JasperEncoder) in eval mode
        # even if something upstream calls .train() directly on this module.
        return super().train(False)

    def forward(
        self,
        audio: torch.Tensor,
        audio_lengths: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        audio, frame_mask = self.encoder(audio, audio_lengths=audio_lengths)
        if frame_mask is None:
            frame_mask = torch.ones(
                audio.size(0),
                audio.size(1),
                dtype=torch.int64,
                device=audio.device,
            )
        else:
            frame_mask = frame_mask.to(torch.int64)
        return audio, frame_mask
