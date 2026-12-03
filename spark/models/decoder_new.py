from typing import Optional

import torch
import torch.nn as nn
from transformers import AutoModelForCausalLM


class ALMDecoder(nn.Module):
    """Fixes vs. decoder.py:

    - embed_fn is now a property that always resolves the model's *current* input
      embedding table (via get_input_embeddings()) instead of caching a reference
      at construction time. If resize_token_embeddings() ever actually reallocates
      the embedding matrix (e.g. because a genuinely new pad/special token is added
      instead of reusing an existing vocab entry), the old cached reference would
      silently point at an orphaned, un-trained embedding table disconnected from
      the optimizer. A property always reads the live module, so it can't go stale.
    - sep_token_id and pad_token_id are constructor arguments instead of hardcoded
      magic numbers (0 and 17), which only happened to be correct for this exact
      tokenizer/pad_token combination. Callers should resolve real ids from the
      tokenizer (see train_new.py) rather than relying on coincidental defaults.
      Default sep_token_id=1 corresponds to "<|im_start|>" for the SmolLM2 tokenizer
      family, which avoids overloading the true EOS/stop token (id 0) as a
      structural separator.
    """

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
