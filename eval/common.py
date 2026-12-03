"""Shared model loading, audio loading and scoring for eval_fixed/.

THE FIX
-------
The old evaluation path (TinyALM._load_one_audio -> data/utils.load_audio)
zero-pads every clip shorter than max_audio_duration up to the full window
and then reports that padded length as the audio length. The encoder and the
downsampler therefore treat several seconds of digital silence as real
audio. Training never does this: utils_new.load_audio_new returns the true
length and padding is masked. On MMAU test-mini 63% of clips are under 16 s
(26% of the window is padding on average), so every SPARK benchmark number
and every old WER was computed under a train/eval mismatch.

load_waveform() below returns the audio WITHOUT padding, so the length passed
to the model is the real one -- identical to training. Everything else
(prompt format, option scoring, 16 s front crop, greedy decoding) is kept
exactly as in the scripts that produced the published numbers, so any change
in a score is attributable to the fix alone.

Model code is imported from foundation/src (identical to speech_only/src);
every published checkpoint (layer-weighted JASPER, concat-4 downsampler,
projector with output_norm) loads with strict=True.
"""

import io
import logging
import os
import re
import string
import sys
from typing import List, Sequence, Union

import torch
import torch.nn.functional as F
import torchaudio

# Repository root (the folder that holds spark/, eval/, data/, checkpoints/).
REPO = os.environ.get("SPARK_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if REPO not in sys.path:
    sys.path.insert(0, REPO)

from spark.models.tinyalm_new import TinyALM  # noqa: E402
from spark.models.infer_utils import (  # noqa: E402
    build_tokenizer,
    resolve_sep_token_id,
    set_decoder_pad_token_id,
)

# Prefix of the frozen JASPER backbone inside TinyALM. The released SPARK checkpoints
# leave these weights out; they come from checkpoints/jasper_backbone.safetensors.
JASPER_PREFIX = "encoder.encoder.model."


def load_spark_weights(model, checkpoint: str):
    """Load a released SPARK checkpoint (.safetensors, JASPER backbone excluded) or an
    original training checkpoint (.pt with a 'model' state dict). Every key other than
    the frozen JASPER backbone must be present and match."""
    if checkpoint.endswith(".safetensors"):
        from safetensors.torch import load_file
        state = load_file(checkpoint)
    else:
        ckpt = torch.load(checkpoint, map_location="cpu", weights_only=False)
        state = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt
    info = model.load_state_dict(state, strict=False)
    missing = [k for k in info.missing_keys if not k.startswith(JASPER_PREFIX)]
    if missing or info.unexpected_keys:
        raise RuntimeError(f"checkpoint mismatch: missing {missing[:5]} unexpected {info.unexpected_keys[:5]}")


def resolve_path(p):
    """Manifests store audio paths as $MMAU_ROOT/..., $LIBRISPEECH_ROOT/... etc."""
    if isinstance(p, str):
        out = os.path.expandvars(p)
        if "$" in out:
            raise FileNotFoundError(f"environment variable not set for audio path {p}")
        return out
    return p

SR = 16000
LETTERS = string.ascii_uppercase
# training's load_and_concatenate_audios inserts this much silence between clips
MULTI_AUDIO_GAP_S = 2.0

logger = logging.getLogger("eval_fixed")


def setup_logging(log_path: str):
    os.makedirs(os.path.dirname(log_path) or ".", exist_ok=True)
    fmt = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s", "%Y-%m-%d %H:%M:%S")
    logger.handlers.clear()
    for h in (logging.FileHandler(log_path, mode="a"), logging.StreamHandler()):
        h.setFormatter(fmt)
        logger.addHandler(h)
    logger.setLevel(logging.INFO)


# ----------------------------------------------------------------- model
def build_model(checkpoint: str, decoder_model: str = "HuggingFaceTB/SmolLM2-135M",
                d_out: int = 576, d_in: int = 3072, downsample_factor: int = 4,
                max_audio_s: float = 16.0, max_input_tokens: int = 256,
                sep_token: str = "<|im_start|>"):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tokenizer = build_tokenizer(model_id=decoder_model, pad_token="!")
    sep_id = resolve_sep_token_id(tokenizer, preferred=sep_token)
    model = TinyALM(
        model_id=decoder_model, device=device, downsample_factor=downsample_factor,
        d_in=d_in, d_out=d_out, sample_rate=SR, max_duration=int(max_audio_s),
        max_input_token_length=max_input_tokens, sep_token_id=sep_id,
    )
    model.decoder.model.resize_token_embeddings(len(tokenizer))
    set_decoder_pad_token_id(model, tokenizer.pad_token_id)
    load_spark_weights(model, checkpoint)
    model = model.to(device).eval()
    logger.info(f"loaded {checkpoint} | decoder {decoder_model} d_out={d_out} | device {device} | "
                f"params {sum(p.numel() for p in model.parameters())/1e6:.2f}M")
    return model, tokenizer, device


# ----------------------------------------------------------------- audio
AudioSrc = Union[str, bytes, dict, Sequence]


def _load_mono(src) -> torch.Tensor:
    """path | raw bytes | {'bytes':..} | {'array','sampling_rate'} -> 1-D float tensor at SR."""
    if isinstance(src, dict):
        if src.get("array") is not None:
            wav = torch.as_tensor(src["array"], dtype=torch.float32).reshape(1, -1)
            sr = int(src["sampling_rate"])
        else:
            wav, sr = torchaudio.load(io.BytesIO(src["bytes"]))
    elif isinstance(src, (bytes, bytearray)):
        wav, sr = torchaudio.load(io.BytesIO(src))
    else:
        wav, sr = torchaudio.load(resolve_path(str(src)))
    if wav.size(0) > 1:
        wav = wav.mean(dim=0, keepdim=True)
    if sr != SR:
        wav = torchaudio.functional.resample(wav, sr, SR)
    return wav.squeeze(0)


def load_full(src: AudioSrc) -> torch.Tensor:
    """Whole audio (multi-clip sources joined with the training gap), no crop, no pad."""
    if isinstance(src, (list, tuple)) and not isinstance(src, (bytes, bytearray)):
        parts = [_load_mono(s) for s in src]
        gap = torch.zeros(int(MULTI_AUDIO_GAP_S * SR))
        joined = []
        for i, p in enumerate(parts):
            if i:
                joined.append(gap)
            joined.append(p)
        return torch.cat(joined) if joined else torch.zeros(SR)
    return _load_mono(src)


def load_waveform(src: AudioSrc, max_audio_s: float = 16.0) -> torch.Tensor:
    """Front-crop to the training window. NO zero-padding: the returned length is
    the real audio length, which is what the model is told."""
    wav = load_full(src)
    return wav[: int(max_audio_s * SR)]


# ----------------------------------------------------------------- text
def strip_letter(choice: str) -> str:
    return re.sub(r"^[A-Za-z][\.\)]\s*", "", str(choice).strip())


def format_mcq(question: str, choices: Sequence[str]):
    """Same prompt / answer format as speech_only/infer_mmau_score.py."""
    stripped = [strip_letter(c) for c in choices]
    prompt = f"{question}\n" + "\n".join(f"{LETTERS[i]}. {c}" for i, c in enumerate(stripped))
    options = [f"{LETTERS[i]}. {c}" for i, c in enumerate(stripped)]
    return prompt, options, stripped


# ----------------------------------------------------------------- model calls
@torch.no_grad()
def encode_prefix(model, tokenizer, waveforms: List[torch.Tensor], prompts: List[str], device):
    lengths = torch.tensor([w.numel() for w in waveforms], dtype=torch.long)
    max_len = int(lengths.max().item())
    audio = torch.stack([F.pad(w, (0, max_len - w.numel())) for w in waveforms]).to(device)
    tok = tokenizer(text=prompts, add_special_tokens=True, truncation=True,
                    max_length=model.max_input_token_length, padding=True, return_tensors="pt")
    tok = {k: v.to(device) for k, v in tok.items()}
    return model.forward(audio=audio, audio_lengths=lengths.to(device),
                         input_ids=tok["input_ids"], input_mask=tok["attention_mask"],
                         inference=True)


@torch.no_grad()
def score_options(model, tokenizer, waveform: torch.Tensor, prompt: str,
                  option_texts: List[str], device, norm: str = "mean") -> List[float]:
    """Length-normalised log-likelihood of each option given [audio][SEP][prompt].
    Identical to speech_only/infer_mmau_score.py except for the audio length."""
    prefix, prefix_mask = encode_prefix(model, tokenizer, [waveform], [prompt], device)
    n, plen = len(option_texts), prefix.size(1)
    opt = tokenizer(text=option_texts, add_special_tokens=True, padding=True, return_tensors="pt")
    ids, mask = opt["input_ids"].to(device), opt["attention_mask"].to(device)
    emb = model.decoder.embed_fn(ids).to(dtype=prefix.dtype)
    full = torch.cat([prefix.expand(n, -1, -1), emb], dim=1)
    full_mask = torch.cat([prefix_mask.expand(n, -1).to(mask.dtype), mask], dim=1)
    out = model.decoder.model(inputs_embeds=full, attention_mask=full_mask,
                              position_ids=model._position_ids_from_mask(full_mask))
    logp = F.log_softmax(out.logits.float(), dim=-1)
    pos = torch.arange(plen - 1, plen - 1 + ids.size(1), device=device)
    tok_lp = logp[:, pos, :].gather(-1, ids.unsqueeze(-1)).squeeze(-1) * mask
    sums, counts = tok_lp.sum(1), mask.sum(1).clamp(min=1)
    return (sums / counts if norm == "mean" else sums).tolist()


@torch.no_grad()
def generate(model, tokenizer, waveforms: List[torch.Tensor], prompts: List[str], device,
             max_new_tokens: int = 128) -> List[str]:
    prefix, prefix_mask = encode_prefix(model, tokenizer, waveforms, prompts, device)
    out = model._generate_batch(tokenizer=tokenizer, embed=prefix, attention_mask=prefix_mask,
                                entry_length=max_new_tokens, top_p=1.0, temperature=1.0,
                                strategy="greedy", show_progress=False)
    return [t.strip() for t in out]


# ----------------------------------------------------------------- long-form ASR
def split_at_silence(wav: torch.Tensor, max_chunk_s: float = 16.0, min_chunk_s: float = 8.0,
                     min_tail_s: float = 1.0, frame_s: float = 0.02) -> List[torch.Tensor]:
    """Chunks <= max_chunk_s, each cut at the quietest frame in
    [start+min_chunk_s, start+max_chunk_s], never leaving a tail < min_tail_s
    (a ~70 ms tail of near-silence makes the decoder hallucinate)."""
    n, max_len = wav.numel(), int(max_chunk_s * SR)
    if n <= max_len:
        return [wav]
    frame, tail = max(1, int(frame_s * SR)), int(min_tail_s * SR)
    chunks, start = [], 0
    while n - start > max_len:
        hi = min(start + max_len, n - tail)
        lo = min(start + int(min_chunk_s * SR), hi)
        seg = wav[lo:hi]
        nf = seg.numel() // frame
        if nf == 0:
            cut = hi
        else:
            energy = seg[: nf * frame].reshape(nf, frame).pow(2).mean(1)
            cut = lo + int(torch.argmin(energy).item()) * frame + frame // 2
        chunks.append(wav[start:cut])
        start = cut
    chunks.append(wav[start:])
    return chunks
