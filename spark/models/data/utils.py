import torch
import torch.nn as nn
import torchaudio
import random

def load_audio(
    path: str,
    target_sr: int = 16000,
    max_duration: float = 8.0,
) -> torch.Tensor:

    max_samples = int(target_sr * max_duration)
    try:
        waveform, sr = torchaudio.load(path)
    except Exception as e:
        print(f"Failed to load {path}: {e}. Returning zeros.")
        return torch.zeros(1, max_samples)

    if waveform.shape[0] > 1:
        waveform = waveform.mean(dim=0, keepdim=True)

    if sr != target_sr:
        waveform = torchaudio.functional.resample(waveform, sr, target_sr)

    if waveform.size(1) > max_samples:
        # Deterministic front crop. In this pipeline load_audio is only reached
        # from TinyALM._load_one_audio (inference/generate); training goes
        # through utils_new.load_audio_new, which keeps its random crop as
        # augmentation. A random crop at eval made MMAU predictions
        # nondeterministic and could drop the very segment a question asks about.
        waveform = waveform[:, :max_samples]
    else:
        temp = torch.zeros(1, max_samples)
        temp[:, :waveform.size(1)] = waveform
        waveform = temp

    return waveform
    


def load_and_concatenate_audios(
    paths: list,
    target_sr: int = 16000,
    silence_duration: float = 2.0,
) -> torch.Tensor:

    silence_samples = int(target_sr * silence_duration)
    silence = torch.zeros(1, silence_samples)

    segments = []
    for i, path in enumerate(paths):
        try:
            waveform, sr = torchaudio.load(path)
        except Exception as e:
            print(f"Failed to load {path}: {e}. Skipping.")
            continue

        if waveform.shape[0] > 1:
            waveform = waveform.mean(dim=0, keepdim=True)

        if sr != target_sr:
            waveform = torchaudio.functional.resample(waveform, sr, target_sr)

        segments.append(waveform)

        if i < len(paths) - 1:
            segments.append(silence)

    if len(segments) == 0:
        print(f"Fallback Segments!")
        return torch.zeros(1, silence_samples)

    return torch.cat(segments, dim=1)
