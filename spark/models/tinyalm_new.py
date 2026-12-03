import inspect
from typing import List, Optional, Sequence, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F
from tqdm import tqdm

from .decoder_new import ALMDecoder
from .encoder_new import ALMEncoder
from .downsample_new import Downsampler, AudioDownSampler
from .projector import Projector
from .data.utils import load_audio, load_and_concatenate_audios


AudioInput = Union[str, Sequence[str]]
Sample = Tuple[AudioInput, str]


class TinyALM(nn.Module):
    """Tiny audio-language model.

    The decoder is used as a causal LM over a sequence of embeddings:

        [projected audio tokens] [SEP] [prompt text tokens] [target text tokens]

    During training, the loss is applied only to target text tokens. During
    inference, the prefix [audio + SEP + prompt] is returned and used for
    autoregressive generation.

    Fixes vs. tinyalm.py:
      - Explicit position_ids are computed from the full attention mask (skipping
        padded positions) instead of relying on the decoder's default
        torch.arange(seq_len) behaviour. Because the prompt/instruction is
        right-padded to the batch's longest instruction *before* being
        concatenated with the target answer, padded positions previously sat in
        the middle of the sequence (between prompt and target) rather than at the
        very end. Since the underlying Llama-style model does not skip padding
        when assigning RoPE position ids, every target token's position used to
        drift by a batch-composition-dependent amount. Deriving position_ids from
        cumsum(attention_mask) makes padded slots get skipped in the numbering, so
        real tokens always get contiguous, content-determined positions.
      - audio_lengths is actually threaded into a length-aware encoder (see
        encoder_new.py / jasper_new.py) instead of being silently dropped.
      - sep_token_id is configurable (default resolved by the decoder) instead of
        colliding with the EOS/stop token.
    """

    def __init__(
        self,
        model_id: str = "HuggingFaceTB/SmolLM2-135M",
        device: str = "cuda",
        downsample_factor: int = 8,
        d_in: int = 768,
        d_out: int = 576,
        sample_rate: int = 16000,
        max_duration: int = 8,
        max_input_token_length: int = 256,
        sep_token_id: Optional[int] = None,
        pad_token_id: Optional[int] = None,
        jasper_checkpoint_path: Optional[str] = None,
    ):
        super().__init__()
        self.sample_rate = sample_rate
        self.max_duration = max_duration
        self.max_input_token_length = max_input_token_length

        self.encoder = ALMEncoder(checkpoint_path=jasper_checkpoint_path)
        decoder_kwargs = {}
        if sep_token_id is not None:
            decoder_kwargs["sep_token_id"] = sep_token_id
        if pad_token_id is not None:
            decoder_kwargs["pad_token_id"] = pad_token_id
        self.decoder = ALMDecoder(model_id, device, **decoder_kwargs)
        self.projector = Projector(d_in, d_out)
        self.downsampler = Downsampler(downsample_factor)
        self.audio_downsampler = AudioDownSampler(downsample_factor)

    # ---------------------------------------------------------------------
    # Helpers
    # ---------------------------------------------------------------------
    def _model_device(self) -> torch.device:
        return next(self.parameters()).device

    def _model_dtype(self) -> torch.dtype:
        return next(self.parameters()).dtype

    def _get_pad_token_id(self) -> Optional[int]:
        pad_id = getattr(self.decoder, "pad_token_id", None)
        if pad_id is None and hasattr(self.decoder, "model"):
            pad_id = getattr(self.decoder.model.config, "pad_token_id", None)
        return pad_id

    def _get_ignore_index(self) -> int:
        return int(getattr(self.decoder, "ignore_index", -100))

    @staticmethod
    def _position_ids_from_mask(mask: torch.Tensor) -> torch.Tensor:
        """Position ids that skip masked-out (padded) positions.

        Real tokens get contiguous positions in content order regardless of where
        padding sits in the sequence; padded slots get a harmless clamped value
        since they're excluded from attention anyway.
        """
        position_ids = mask.to(torch.long).cumsum(dim=-1) - 1
        return position_ids.clamp(min=0)

    def _encode_audio(
        self,
        audio: torch.Tensor,
        audio_lengths: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Encode audio while staying backward-compatible with alternate encoders.

        The default ALMEncoder (encoder_new.py) accepts audio_lengths directly and
        uses them to build a real validity mask. This inspect-based dispatch is
        kept so a differently-shaped custom encoder still works without lengths.
        """
        if audio_lengths is not None:
            try:
                sig = inspect.signature(self.encoder.forward)
                if "audio_lengths" in sig.parameters:
                    return self.encoder(audio, audio_lengths=audio_lengths)
                if "lengths" in sig.parameters:
                    return self.encoder(audio, lengths=audio_lengths)
            except (TypeError, ValueError):
                pass

        return self.encoder(audio)

    def _load_one_audio(self, audio_path_or_paths: AudioInput) -> torch.Tensor:
        """Load one audio item and clip it to max_duration.

        audio_path_or_paths can be either a single path or a list/tuple of paths
        that will be concatenated.
        """
        if isinstance(audio_path_or_paths, (list, tuple)):
            wav = load_and_concatenate_audios(audio_path_or_paths, self.sample_rate)
        else:
            wav = load_audio(audio_path_or_paths, self.sample_rate, self.max_duration)

        wav = wav.squeeze()
        if wav.dim() != 1:
            wav = wav.reshape(-1)

        max_samples = int(self.sample_rate * self.max_duration)
        if max_samples > 0 and wav.numel() > max_samples:
            wav = wav[:max_samples]

        return wav

    @staticmethod
    def _resolve_stop_token_id(tokenizer, stop_token: str) -> int:
        token_id = tokenizer.convert_tokens_to_ids(stop_token)
        unk_id = getattr(tokenizer, "unk_token_id", None)
        if isinstance(token_id, int) and token_id >= 0 and token_id != unk_id:
            return token_id

        stop_ids = tokenizer.encode(stop_token, add_special_tokens=False)
        if len(stop_ids) != 1:
            raise ValueError(
                f"stop_token={stop_token!r} must map to exactly one token id; "
                f"got ids={stop_ids}."
            )
        return int(stop_ids[0])

    @staticmethod
    def _top_p_filter(logits: torch.Tensor, top_p: float) -> torch.Tensor:
        if not (0.0 < top_p <= 1.0):
            raise ValueError(f"top_p must be in (0, 1], got {top_p}")

        if top_p >= 1.0:
            return logits

        sorted_logits, sorted_indices = torch.sort(logits, descending=True, dim=-1)
        sorted_probs = F.softmax(sorted_logits, dim=-1)
        cumulative_probs = torch.cumsum(sorted_probs, dim=-1)

        sorted_indices_to_remove = cumulative_probs > top_p
        sorted_indices_to_remove[..., 1:] = sorted_indices_to_remove[..., :-1].clone()
        sorted_indices_to_remove[..., 0] = False

        filtered_sorted_logits = sorted_logits.masked_fill(
            sorted_indices_to_remove,
            -float("inf"),
        )

        filtered_logits = torch.full_like(logits, -float("inf"))
        filtered_logits.scatter_(dim=-1, index=sorted_indices, src=filtered_sorted_logits)
        return filtered_logits

    # ---------------------------------------------------------------------
    # Forward
    # ---------------------------------------------------------------------
    def forward(
        self,
        input_ids: Optional[torch.Tensor] = None,
        input_mask: Optional[torch.Tensor] = None,
        target_ids: Optional[torch.Tensor] = None,
        target_mask: Optional[torch.Tensor] = None,
        inference: bool = False,
        audio: Optional[torch.Tensor] = None,
        audio_lengths: Optional[torch.Tensor] = None,
    ):
        if audio is None:
            raise ValueError("audio must be provided.")
        if input_ids is None:
            raise ValueError("input_ids must be provided.")

        device = self._model_device()
        audio = audio.to(device)
        input_ids = input_ids.to(device=device, dtype=torch.long)

        if input_mask is None:
            input_mask = torch.ones_like(input_ids, dtype=torch.long, device=device)
        else:
            input_mask = input_mask.to(device=device, dtype=torch.long)

        if audio_lengths is not None:
            audio_lengths = audio_lengths.to(device=device, dtype=torch.long)

        audio_features, audio_mask = self._encode_audio(audio, audio_lengths=audio_lengths)
        audio_mask = audio_mask.to(device=device)

        audio_features_downsampled = self.downsampler(audio_features, mask=audio_mask)
        audio_mask_downsampled = self.audio_downsampler(audio_mask)

        input_text_embeds = self.decoder.embed_fn(input_ids).contiguous()
        embed_dtype = input_text_embeds.dtype

        audio_features_projected = self.projector(audio_features_downsampled)
        audio_features_projected = audio_features_projected.to(
            device=device,
            dtype=embed_dtype,
        )

        if audio_mask_downsampled.dim() == 3 and audio_mask_downsampled.size(-1) == 1:
            audio_mask_downsampled = audio_mask_downsampled.squeeze(-1)
        audio_mask_downsampled = audio_mask_downsampled.to(device=device, dtype=input_mask.dtype)

        batch_size = audio_features_projected.size(0)
        sep_token_id = int(self.decoder.sep_token_id)
        sep_ids = torch.full(
            (batch_size, 1),
            fill_value=sep_token_id,
            dtype=torch.long,
            device=device,
        )
        sep_embed = self.decoder.embed_fn(sep_ids).contiguous().to(dtype=embed_dtype)
        sep_mask = torch.ones((batch_size, 1), dtype=input_mask.dtype, device=device)

        prefix = torch.cat(
            [audio_features_projected, sep_embed, input_text_embeds],
            dim=1,
        )
        prefix_mask = torch.cat(
            [audio_mask_downsampled, sep_mask, input_mask],
            dim=1,
        )

        if inference:
            return prefix, prefix_mask

        if target_ids is None:
            raise ValueError("target_ids must be provided when inference=False.")

        target_ids = target_ids.to(device=device, dtype=torch.long)
        if target_mask is None:
            target_mask = torch.ones_like(target_ids, dtype=torch.long, device=device)
        else:
            target_mask = target_mask.to(device=device, dtype=torch.long)

        target_text_embeds = self.decoder.embed_fn(target_ids).contiguous().to(dtype=embed_dtype)

        full_embeds = torch.cat([prefix, target_text_embeds], dim=1)
        full_mask = torch.cat([prefix_mask, target_mask], dim=1).to(dtype=torch.long)
        position_ids = self._position_ids_from_mask(full_mask)

        ignore_index = self._get_ignore_index()
        pad_token_id = self._get_pad_token_id()

        prefix_labels = torch.full(
            (batch_size, prefix.size(1)),
            fill_value=ignore_index,
            dtype=torch.long,
            device=device,
        )

        target_labels = target_ids.clone()
        target_labels = target_labels.masked_fill(target_mask == 0, ignore_index)
        if pad_token_id is not None:
            target_labels = target_labels.masked_fill(target_labels == int(pad_token_id), ignore_index)

        labels = torch.cat([prefix_labels, target_labels], dim=1)

        return self.decoder.model(
            inputs_embeds=full_embeds,
            attention_mask=full_mask,
            position_ids=position_ids,
            labels=labels,
        )

    # ---------------------------------------------------------------------
    # Generation
    # ---------------------------------------------------------------------
    @torch.no_grad()
    def generate(
        self,
        samples: List[Sample],
        tokenizer,
        max_output_length: int = 256,
        top_p: float = 0.9,
        temperature: float = 1.0,
        stop_token: str = "<|endoftext|>",
        device: Optional[str] = None,
        strategy: str = "greedy",
        show_progress: bool = True,
    ) -> List[str]:
        """Generate text for a batch of (audio_path_or_paths, prompt) samples."""
        self.eval()

        if len(samples) == 0:
            return []

        model_device = torch.device(device) if device is not None else self._model_device()
        self.to(model_device)

        audio_items: List[AudioInput] = [sample[0] for sample in samples]
        prompts: List[str] = [sample[1] for sample in samples]

        waveform_list = [self._load_one_audio(ap) for ap in audio_items]
        lengths = torch.tensor([w.numel() for w in waveform_list], dtype=torch.long)
        max_len = int(lengths.max().item())

        waveforms = torch.stack(
            [F.pad(w, (0, max_len - w.numel())) for w in waveform_list],
            dim=0,
        ).to(model_device)
        lengths = lengths.to(model_device)

        input_tok = tokenizer(
            text=prompts,
            add_special_tokens=True,
            truncation=True,
            max_length=self.max_input_token_length,
            padding=True,
            return_tensors="pt",
        )
        input_tok = {k: v.to(model_device) for k, v in input_tok.items()}

        prefix, prefix_mask = self.forward(
            audio=waveforms,
            audio_lengths=lengths,
            input_ids=input_tok["input_ids"],
            input_mask=input_tok["attention_mask"],
            inference=True,
        )

        return self._generate_batch(
            tokenizer=tokenizer,
            embed=prefix,
            attention_mask=prefix_mask,
            entry_length=max_output_length,
            top_p=top_p,
            temperature=temperature,
            stop_token=stop_token,
            strategy=strategy,
            show_progress=show_progress,
        )

    @torch.no_grad()
    def _generate_batch(
        self,
        tokenizer,
        embed: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        entry_length: int = 300,
        top_p: float = 0.8,
        temperature: float = 1.0,
        stop_token: str = "<|endoftext|>",
        strategy: str = "greedy",
        show_progress: bool = True,
    ) -> List[str]:
        """Autoregressive generation from prefix embeddings."""
        self.eval()

        if embed is None:
            raise ValueError("embed cannot be None.")
        if entry_length <= 0:
            return [""] * embed.size(0)
        if strategy not in {"greedy", "top-p"}:
            raise ValueError(f"Unknown generation strategy: {strategy}. Use 'greedy' or 'top-p'.")
        if temperature <= 0:
            raise ValueError(f"temperature must be > 0, got {temperature}")

        device = embed.device
        batch_size = embed.size(0)

        if attention_mask is None:
            attention_mask = torch.ones(embed.shape[:2], dtype=torch.long, device=device)
        else:
            attention_mask = attention_mask.to(device=device, dtype=torch.long)

        stop_token_id = self._resolve_stop_token_id(tokenizer, stop_token)
        pad_token_id = self._get_pad_token_id()
        if pad_token_id is None:
            pad_token_id = stop_token_id
        pad_token_id = int(pad_token_id)

        generated_embed = embed
        generated_tokens = []
        finished = torch.zeros(batch_size, dtype=torch.bool, device=device)

        iterator = range(entry_length)
        if show_progress:
            iterator = tqdm(iterator, desc="Generating", leave=False)

        for _ in iterator:
            position_ids = self._position_ids_from_mask(attention_mask)
            outputs = self.decoder.model(
                inputs_embeds=generated_embed,
                attention_mask=attention_mask,
                position_ids=position_ids,
            )
            logits = outputs.logits[:, -1, :]

            if strategy == "greedy":
                next_token = torch.argmax(logits, dim=-1, keepdim=True)
            else:
                filtered_logits = self._top_p_filter(logits / temperature, top_p=top_p)
                probs = F.softmax(filtered_logits, dim=-1)
                next_token = torch.multinomial(probs, num_samples=1)

            was_finished = finished.clone()
            next_token = torch.where(
                was_finished.unsqueeze(1),
                torch.full_like(next_token, pad_token_id),
                next_token,
            )

            generated_tokens.append(next_token)

            newly_finished = next_token.squeeze(1).eq(stop_token_id)
            finished = finished | newly_finished

            next_token_embed = self.decoder.embed_fn(next_token).to(dtype=generated_embed.dtype)
            generated_embed = torch.cat([generated_embed, next_token_embed], dim=1)

            new_attention = (~was_finished).to(dtype=attention_mask.dtype).unsqueeze(1)
            attention_mask = torch.cat([attention_mask, new_attention], dim=1)

            if finished.all():
                break

        if len(generated_tokens) == 0:
            return [""] * batch_size

        tokens = torch.cat(generated_tokens, dim=1)
        token_lists = tokens.detach().cpu().tolist()

        outputs_text: List[str] = []
        for seq in token_lists:
            if stop_token_id in seq:
                seq = seq[:seq.index(stop_token_id)]
            seq = [tok for tok in seq if tok != pad_token_id]

            text = tokenizer.decode(seq, skip_special_tokens=False)
            text = text.split(stop_token)[0]
            outputs_text.append(text.strip())

        return outputs_text
