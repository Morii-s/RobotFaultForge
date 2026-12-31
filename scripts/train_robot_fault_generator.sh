#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-python}"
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
DDIM_ETA="${DDIM_ETA:-1.0}"
COND_SCALE="${COND_SCALE:-2.0}"
COND_DROP_PROB="${COND_DROP_PROB:-0.2}"
CLIP_DENOISED="${CLIP_DENOISED:-1}"
USE_MINUS_TREND="${USE_MINUS_TREND:-1}"
USE_AXIS_GROUPED_STEM="${USE_AXIS_GROUPED_STEM:-0}"
CONDITION_BALANCED_SAMPLING="${CONDITION_BALANCED_SAMPLING:-1}"
CONDITION_ADAPTER="${CONDITION_ADAPTER:-1}"
DISCRETE_CONDITION_EMBEDDING="${DISCRETE_CONDITION_EMBEDDING:-1}"
X0_LOSS_WEIGHT="${X0_LOSS_WEIGHT:-0.1}"
ZERO_CHANNEL_LOSS_WEIGHT="${ZERO_CHANNEL_LOSS_WEIGHT:-0.2}"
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
exec "$PYTHON_BIN" MainCondition.py \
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
  --ddim_eta "$DDIM_ETA" \
  --cond_scale "$COND_SCALE" \
  --cond_drop_prob "$COND_DROP_PROB" \
  --clip_denoised "$CLIP_DENOISED" \
  --use_minus_trend "$USE_MINUS_TREND" \
  --use_axis_grouped_stem "$USE_AXIS_GROUPED_STEM" \
  --condition_balanced_sampling "$CONDITION_BALANCED_SAMPLING" \
  --condition_adapter "$CONDITION_ADAPTER" \
  --discrete_condition_embedding "$DISCRETE_CONDITION_EMBEDDING" \
  --x0_loss_weight "$X0_LOSS_WEIGHT" \
  --zero_channel_loss_weight "$ZERO_CHANNEL_LOSS_WEIGHT" \
  "${EXTRA_ARGS[@]}" \
  "$@"
