"""SmolLM2 decoder."""

from typing import Optional

import torch
import torch.nn as nn
from transformers import AutoModelForCausalLM


class ALMDecoder(nn.Module):

    def __init__(
        self,
        model_id: str = "HuggingFaceTB/SmolLM2-135M",
        device: str = "cuda",
        sep_token_id: int = 1,
        pad_token_id: Optional[int] = None,
    ):
        super().__init__()
        self.model_id = model_id
        self.device = device
        self.model = AutoModelForCausalLM.from_pretrained(
            model_id,
            torch_dtype=torch.float32,
        )
        self.sep_token_id = sep_token_id
        self._pad_token_id = pad_token_id
        self.ignore_index = -100

    @property
    def embed_fn(self):
        return self.model.get_input_embeddings()

    @property
    def pad_token_id(self) -> Optional[int]:
        if self._pad_token_id is not None:
            return self._pad_token_id
        return getattr(self.model.config, "pad_token_id", None)

    @pad_token_id.setter
    def pad_token_id(self, value: Optional[int]) -> None:
        self._pad_token_id = value
