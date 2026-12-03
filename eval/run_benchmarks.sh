#!/bin/bash
# Audio-understanding benchmarks for one SPARK checkpoint (free generation, greedy).
#
#   CHECKPOINT=checkpoints/spark-360m-single-stage.safetensors TAG=single_stage_360m \
#   DECODER=HuggingFaceTB/SmolLM2-360M D_OUT=960 bash eval/run_benchmarks.sh
#
# Optional: BENCHMARKS="mmau_mini mmau_test mmar mmsu mmau_pro"   (default: all five)
#           PROTOCOLS="generate"   (paper protocol; "score" = option scoring, not in the paper)
#           RESULTS_DIR=results
# MMAU-Pro is then scored by the official evaluator (NV-Embed-v2 + Qwen2.5-7B judge,
# needs about 44 GB of GPU memory). MMAU test has no public labels: submit
# <RESULTS_DIR>/<TAG>/generate/mmau_test_predictions.json to the MMAU leaderboard.
set -u
HERE=$(cd "$(dirname "$0")" && pwd)
cd "$HERE" || exit 1
: "${CHECKPOINT:?set CHECKPOINT}" "${TAG:?set TAG}"
BENCHMARKS="${BENCHMARKS:-mmau_mini mmau_test mmar mmsu mmau_pro}"
PROTOCOLS="${PROTOCOLS:-generate}"
DECODER="${DECODER:-HuggingFaceTB/SmolLM2-360M}"
D_OUT="${D_OUT:-960}"
export RESULTS_DIR="${RESULTS_DIR:-$HERE/../results}"
case "$CHECKPOINT" in /*) ;; *) CHECKPOINT="$HERE/../$CHECKPOINT" ;; esac
[ -f "$CHECKPOINT" ] || { echo "checkpoint not found: $CHECKPOINT"; exit 1; }

python eval_benchmarks.py --checkpoint "$CHECKPOINT" --tag "$TAG" \
    --benchmarks $BENCHMARKS --protocols $PROTOCOLS --decoder_model "$DECODER" --d_out "$D_OUT"
STATUS=$?

if [[ " $BENCHMARKS " == *" mmau_pro "* ]]; then
    for P in $PROTOCOLS; do
        F="$RESULTS_DIR/$TAG/$P/mmau_pro_predictions.parquet"
        [ -f "$F" ] || continue
        ( cd "$(dirname "$F")" && python "$HERE/run_mmau_pro_official.py" \
              mmau_pro_predictions.parquet --model_output_column model_output ) || STATUS=$?
    done
fi
python summarize.py --tag "$TAG"
exit $STATUS
