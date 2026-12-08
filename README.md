# SPARK: Small-Parameter Audio Reasoning and Knowledge Model

Checkpoints, evaluation code and evaluation logs for the SPARK paper (under review).
SPARK connects a frozen JASPER speech–audio encoder to a SmolLM2 decoder through a
small projector (4-frame concatenation, then a two-layer MLP). It answers questions
about sound, music and speech, and it transcribes speech.

This release covers **inference and evaluation only**. The training code and the
SPARK-AQA training data will be released after the paper is accepted.

## Contents

| Path | What it is |
|---|---|
| `spark/models/` | Model definition (JASPER encoder wrapper, projector, decoder, generation) |
| `eval/` | Evaluation code: benchmarks (`eval_benchmarks.py`), ASR (`eval_asr.py`), scripts, the official MMAU matcher and MMAU-Pro evaluator (`third_party/`) |
| `data/` | Benchmark metadata and ASR manifests (audio paths use `$MMAU_ROOT` and similar variables, see below) |
| `checkpoints/` | Weights (downloaded separately from OneDrive, link under Checkpoints below) and `SHA256SUMS` |
| `logs/` | Logs and per-item predictions of the evaluation runs of exactly these checkpoints |
| `infer.py`, `examples/` | Ask the model about one audio file; example clips with the models' answers |

## Checkpoints

All released models use SmolLM2-360M as the decoder (hidden size 960) and the same
frozen JASPER encoder (97.3M parameters). The decoder, projector and the 12 JASPER
layer-mixing weights are stored per model; the frozen JASPER backbone is stored once.

**Download:** [OneDrive](https://indianinstituteofscience-my.sharepoint.com/:f:/g/personal/ameenudeenp_iisc_ac_in/IgBfUGJAghkPRZkYTeLLC2yLARJEn9jAF5c2mdodnD1xjY0?e=m3N6yE) (no sign-in needed; files in the subfolder
`spark/spark1_checkpoints/`). Licence: CC BY-NC 4.0.

| File | Model | Paper rows |
|---|---|---|
| `jasper_backbone.safetensors` | frozen JASPER backbone, shared by all models | – |
| `spark-360m-single-stage.safetensors` | single-stage training (alignment, transcription and reasoning together) | Table 3, "SPARK single-stage, 360M" |
| `spark-360m-s1deep-stage1.safetensors` | stage 1 only: transcription (S1-deep, 7.03M rows) | Table 4, "SPARK stage 1, S1-deep, 360M" |
| `spark-360m-s1deep-stage2.safetensors` | stage 2 from the S1-deep model: audio understanding + 25% transcription replay | Tables 3 and 4, "SPARK stage 2 (S1-deep), 360M" |

## Results of these checkpoints

Free generation with greedy decoding; MMAU and MMAR scored with the official MMAU
`string_match`, MMSU by resolving the answer to an option (accuracy, %). WER in %
(lower is better). Each number is read from the log in `logs/`.

| Model | MMAU test-mini | MMAU test | MMAR | MMSU | LibriSpeech test-clean | MLS English | LJSpeech held-out |
|---|---|---|---|---|---|---|---|
| single-stage | 59.20 | 58.17 | 32.60 | 41.18 | – | – | – |
| S1-deep, stage 1 | – | – | – | – | 2.45 | 12.61 | 2.33 |
| S1-deep, stage 2 | 59.00 | 59.22 | 34.30 | 41.72 | 2.94 | 15.41 | 2.37 |

MMAU test by category (sound / music / speech): single-stage 64.90 / 65.80 / 43.80,
S1-deep stage 2 63.80 / 66.67 / 47.20.

The benchmark logs also contain TREA (temporal reasoning) scores, which the paper does
not report. MMAU test (9,000 questions) has no public labels. We scored
`logs/*/benchmarks/mmau_test_predictions.json` on the official MMAU evaluation server
([sonalkum/MMAU-Eval](https://huggingface.co/spaces/sonalkum/MMAU-Eval)); its full output,
with difficulty and sub-category scores, is `logs/*/benchmarks/mmau_test_scores.txt`.
The server reads the `model_prediction` field; in the S1-deep file this field is named
`model_output`, so rename it before submitting. MMAU-Pro predictions are in
`logs/*/benchmarks/mmau_pro_predictions.parquet`; score them with the official
evaluator (below).

## Setup

```bash
pip install -r requirements.txt
```

Download the weights from [OneDrive](https://indianinstituteofscience-my.sharepoint.com/:f:/g/personal/ameenudeenp_iisc_ac_in/IgBfUGJAghkPRZkYTeLLC2yLARJEn9jAF5c2mdodnD1xjY0?e=m3N6yE) (subfolder
`spark/spark1_checkpoints/`) into `checkpoints/` and check them:

```bash
cd checkpoints && sha256sum -c SHA256SUMS && cd ..
```

The SmolLM2 tokenizer and configuration are downloaded from the Hugging Face Hub
(`HuggingFaceTB/SmolLM2-360M`) on first use.

### Benchmark and ASR audio

Download each test set from its official source and point a variable at it:

| Variable | Contents |
|---|---|
| `MMAU_ROOT` | MMAU audio: `test-mini-audios/` and `test-audios/` |
| `MMAR_ROOT` | MMAR audio: `audio/` |
| `MMSU_DIR` | Hugging Face dataset `ddwang2000/MMSU` (revision `ef71ab85cd62af80eb0e232cf8b71787f7609678`); must contain `data/train-*.parquet` |
| `MMAU_PRO_ROOT` | MMAU-Pro: `test.parquet` and the audio files it lists |
| `LIBRISPEECH_ROOT` | LibriSpeech (`test-clean/` inside it) |
| `MLS_ROOT` | Multilingual LibriSpeech English, Opus version (`test/` inside it) |
| `LJSPEECH_ROOT` | LJSpeech-1.1 (`wavs/` inside it); the held-out utterances are listed in `data/asr_ljspeech_heldout.json` |

## Quick start: ask about one audio file

```bash
python infer.py --checkpoint checkpoints/spark-360m-s1deep-stage2.safetensors \
    --audio examples/audio/emotion_cremad_angry.wav \
    --question "What emotion does the speaker express?" --choices Happy Sad Angry Neutral
```

Leave out `--choices` for an open question, or ask *"Transcribe what is said in this
audio."* for speech recognition. [`examples/`](examples/README.md) shows the
models' answers on speech, emotion, sound and music clips. Those examples are
cherry-picked (only correct answers are shown); accuracy is in `logs/`.

## Evaluation

Benchmarks (MMAU test-mini, MMAU test, MMAR, MMSU, MMAU-Pro; one GPU):

```bash
CHECKPOINT=checkpoints/spark-360m-s1deep-stage2.safetensors TAG=s1deep_stage2_360m \
  bash eval/run_benchmarks.sh
```

Speech recognition (LibriSpeech test-clean, MLS English test, LJSpeech held-out):

```bash
CHECKPOINT=checkpoints/spark-360m-s1deep-stage1.safetensors TAG=s1deep_stage1_360m \
  bash eval/run_asr.sh
```

Results go to `results/<TAG>/`; `python eval/summarize.py --tag <TAG>` prints them.
Pick benchmarks or ASR sets with `BENCHMARKS="mmau_mini mmar"` or `SETS="librispeech"`.

MMAU-Pro scoring alone (NV-Embed-v2 maps free-text answers to options and
Qwen2.5-7B-Instruct judges open-ended answers; needs about 44 GB of GPU memory):

```bash
cd logs/s1deep_stage2_360m/benchmarks
python ../../../eval/run_mmau_pro_official.py mmau_pro_predictions.parquet --model_output_column model_output
```

`eval/nvembed_compat.py` makes NV-Embed-v2 run under transformers 4.55 without changing
its outputs; the evaluator itself is unmodified.

### Protocol details

- The prompt is `[audio][SEP][question + lettered options]`; up to 50 new tokens for
  multiple-choice questions and 128 for open-ended MMAU-Pro questions. The model
  usually answers as `A. twelve`; the leading `A.` is removed and only `twelve` is
  scored with `string_match`, so the letter itself is never checked.
- Audio is cut to the first 16 s, the length the model was trained on, and the model
  is given the true audio length (no zero padding). Items with several clips are
  joined with 2 s of silence, as in training.
- ASR: utterances longer than 20 s are split at the quietest point into chunks of at
  most 20 s and the transcripts are joined. WER uses lower-casing and removes
  punctuation except apostrophes (`eval/wer.py`). The prompt of every utterance is
  stored in the manifest.

## Licence

- **Code**: MIT (see [`LICENSE`](LICENSE)). The files in `eval/third_party/` are the official
  benchmark evaluators and keep their original licences.
- **Weights** (`checkpoints/*.safetensors`): [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/)
  (attribution, non-commercial use only).
- The benchmark audio is not included; the manifests in `data/` follow the licences of
  the benchmarks they come from. The example clips are listed with their licences in
  [`examples/README.md`](examples/README.md).

## Citation

The paper is under review. The citation will be added after the review period.
