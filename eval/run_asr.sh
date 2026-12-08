#!/bin/bash
# WER on LibriSpeech test-clean, MLS English test (full, 3,769 utterances) and the
# LJSpeech held-out split for one SPARK checkpoint (greedy; utterances > 20 s are
# split at silences).
#
#   CHECKPOINT=checkpoints/spark-360m-s1deep-stage1.safetensors TAG=s1deep_stage1_360m \
#   DECODER=HuggingFaceTB/SmolLM2-360M D_OUT=960 bash eval/run_asr.sh
#
# Optional: SETS="librispeech mls ljspeech" (default: all three), RESULTS_DIR=results
set -u
HERE=$(cd "$(dirname "$0")" && pwd)
cd "$HERE" || exit 1
: "${CHECKPOINT:?set CHECKPOINT}" "${TAG:?set TAG}"
SETS="${SETS:-librispeech mls ljspeech}"
DECODER="${DECODER:-HuggingFaceTB/SmolLM2-360M}"
D_OUT="${D_OUT:-960}"
export RESULTS_DIR="${RESULTS_DIR:-$HERE/../results}"
case "$CHECKPOINT" in /*) ;; *) CHECKPOINT="$HERE/../$CHECKPOINT" ;; esac
[ -f "$CHECKPOINT" ] || { echo "checkpoint not found: $CHECKPOINT"; exit 1; }

python eval_asr.py --checkpoint "$CHECKPOINT" --tag "$TAG" --sets $SETS \
    --decoder_model "$DECODER" --d_out "$D_OUT"
STATUS=$?
python summarize.py --tag "$TAG"
exit $STATUS
