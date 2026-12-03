"""Tokenizer/checkpoint helpers shared by the inference scripts.

Duplicated from train_new.py so that inference does not import the training
module (whose top-level `from accelerate import ...` would make accelerate a
hard dependency of eval-only environments). Keep the two in sync if the
tokenizer/sep-token conventions ever change.
"""

from typing import Any, Dict

import torch
from transformers import AutoTokenizer


def safe_torch_load(path: str, map_location: str = "cpu") -> Any:
    try:
        return torch.load(path, map_location=map_location, weights_only=False)
    except TypeError:
        return torch.load(path, map_location=map_location)


def build_tokenizer(model_id: str, pad_token: str) -> AutoTokenizer:
    tokenizer = AutoTokenizer.from_pretrained(model_id)

    if tokenizer.pad_token != pad_token:
        tokenizer.add_special_tokens({"pad_token": pad_token})

    return tokenizer


def resolve_sep_token_id(tokenizer, preferred: str = "<|im_start|>") -> int:
    """Pick a structural separator token that is distinct from EOS/stop.

    Must match what the checkpoint was trained with (train_new.py resolves the
    same way at training time).
    """
    token_id = tokenizer.convert_tokens_to_ids(preferred)
    unk_id = getattr(tokenizer, "unk_token_id", None)
    if isinstance(token_id, int) and token_id >= 0 and token_id != unk_id:
        return int(token_id)

    print(
        f"[WARN] Tokenizer has no {preferred!r} token; falling back to eos_token_id "
        f"as SEP. Consider adding a dedicated separator token instead."
    )
    return int(tokenizer.eos_token_id)


def set_decoder_pad_token_id(model, pad_token_id: int) -> None:
    model.decoder.model.config.pad_token_id = pad_token_id

    if hasattr(model.decoder.model, "generation_config"):
        model.decoder.model.generation_config.pad_token_id = pad_token_id

    model.decoder.pad_token_id = pad_token_id


def load_model_checkpoint(
    model,
    checkpoint_path: str,
    strict: bool = True,
) -> Dict[str, Any]:
    ckpt = safe_torch_load(checkpoint_path, map_location="cpu")
    state_dict = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt
    model.load_state_dict(state_dict, strict=strict)
    return ckpt if isinstance(ckpt, dict) else {"model": state_dict}
