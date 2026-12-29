#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
GENERATOR_DIR="$ROOT_DIR/generator"

# Override these values with environment variables or append MainCondition.py
# arguments to this script.
DATA_ROOT="${DATA_ROOT:-$ROOT_DIR/data}"
DATASET_FILE="${DATASET_FILE:-}"
WINDOW_SIZE="${WINDOW_SIZE:-48}"
WINDOW_STRIDE="${WINDOW_STRIDE:-16}"
EPOCHS="${EPOCHS:-50}"
BATCH_SIZE="${BATCH_SIZE:-64}"
LEARNING_RATE="${LEARNING_RATE:-0.002}"
DIFFUSION_STEPS="${DIFFUSION_STEPS:-500}"
SAMPLE_TYPE="${SAMPLE_TYPE:-ddim}"
SAMPLING_TIMESTEPS="${SAMPLING_TIMESTEPS:-50}"
STATE="${STATE:-train}"
MODEL_PATH="${MODEL_PATH:-}"
SYNDATA_PATH="${SYNDATA_PATH:-}"
DEVICE="${DEVICE:-}"

EXTRA_ARGS=()
if [[ -n "$DATASET_FILE" ]]; then
  EXTRA_ARGS+=(--dataset_file "$DATASET_FILE")
fi
if [[ -n "$MODEL_PATH" ]]; then
  EXTRA_ARGS+=(--model_path "$MODEL_PATH")
fi
if [[ -n "$SYNDATA_PATH" ]]; then
  EXTRA_ARGS+=(--syndata_path "$SYNDATA_PATH")
fi
if [[ -n "$DEVICE" ]]; then
  EXTRA_ARGS+=(--device "$DEVICE")
fi

cd "$GENERATOR_DIR"
exec python MainCondition.py \
  --dataset robot_fault \
  --model_name DiffUnet_fre \
  --state "$STATE" \
  --data_root "$DATA_ROOT" \
  --window_size "$WINDOW_SIZE" \
  --window_stride "$WINDOW_STRIDE" \
  --input_size 12 \
  --condition_dim 4 \
  --epoch "$EPOCHS" \
  --batch-size "$BATCH_SIZE" \
  --lr "$LEARNING_RATE" \
  --T "$DIFFUSION_STEPS" \
  --sample_type "$SAMPLE_TYPE" \
  --sampling_timesteps "$SAMPLING_TIMESTEPS" \
  "${EXTRA_ARGS[@]}" \
  "$@"
