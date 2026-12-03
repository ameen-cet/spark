import os
from typing import Optional, Tuple

import torch
import torch.nn as nn

from .model_hubast_500_new import Hubert
# from model_hubast_500_new import Hubert
import logging

logger = logging.getLogger(__name__)

# Frozen JASPER backbone. Override with the SPARK_JASPER environment variable.
_CHECKPOINT_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..",
                                "checkpoints", "jasper_backbone.safetensors")
class JasperEncoder(nn.Module):
    """Frozen HuBERT-style audio feature extractor with a learnable, softmax-
    weighted combination of ALL transformer layer outputs (SUPERB-style),
    instead of jasper_new.py's last-layer-only `feats[-1]`.

    Rationale: with a frozen backbone, different layers encode different
    information (lower layers more acoustic/phonetic, higher layers more
    semantic). A learnable weighted sum over layers consistently outperforms
    last-layer-only for frozen-encoder downstream tasks, and phonetic tasks
    (stress/phoneme QA) specifically benefit from mid-layer features. Cost: 12
    extra scalar parameters.

    Drop-in replacement for jasper_new.JasperEncoder -- identical constructor
    and forward signature, same 768 output_dim, loads the same backbone
    checkpoint -- so ALMEncoder/TinyALM/train_new.py need only their jasper
    import pointed here to use it. Notes:

      - layer_weights lives OUTSIDE the frozen backbone, so it stays
        requires_grad=True and is picked up by train_new.py's trainable-params
        collection automatically. The weighted combination happens outside the
        torch.no_grad() block, so gradients flow to the weights (and only to
        the weights -- the hidden states themselves are produced under
        no_grad and stay frozen).
      - Initialized to zeros => softmax gives a uniform average over layers at
        step 0 (a neutral starting point, rather than mimicking the old
        last-layer behaviour).
      - Checkpoints TRAINED with this encoder contain the extra
        `encoder.encoder.layer_weights` key: evaluate them with model code
        built on this class too (strict=True load fails against jasper_new
        otherwise). Conversely, loading an OLD (last-layer) checkpoint into
        this class needs strict=False and will start the weights at uniform.
    """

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

        # Expected: the pre-training heads (mlp_head_ast.*, ast_transformer_head.*) do not
        # match between the file and this class. SPARK only calls extract_features(),
        # which does not use them.
        logger.debug(f"JASPER missing keys: {load_info.missing_keys}")
        logger.debug(f"JASPER unexpected keys: {load_info.unexpected_keys}")

        for p in self.model.parameters():
            p.requires_grad = False

        self.model.eval()

        self.num_layers = num_layers
        self.layer_weights = nn.Parameter(torch.zeros(num_layers))
        self.output_dim = 768

    def train(self, mode: bool = True):
        # The backbone is frozen (requires_grad=False on all its params).
        # Force eval mode so its internal Dropout layers never reintroduce
        # stochastic noise during training. Module mode has no effect on
        # layer_weights (a bare Parameter), which trains regardless.
        return super().train(False)

    def forward(
        self,
        audio: torch.Tensor,
        audio_lengths: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        # audio: [B, T]
        audio_in = audio.unsqueeze(1)

        input_lengths = audio_lengths if audio_lengths is not None else None

        with torch.no_grad():
            # feats: [num_layers, B, T', 768] -- every transformer layer's output.
            feats, frame_mask = self.model.extract_features(audio_in, input_lengths=input_lengths)

        if feats.size(0) != self.num_layers:
            raise ValueError(
                f"Backbone returned {feats.size(0)} layer outputs but layer_weights "
                f"was sized for num_layers={self.num_layers}."
            )

        # Learnable combination -- deliberately OUTSIDE the no_grad block so
        # gradients reach layer_weights (the hidden states stay constant).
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
