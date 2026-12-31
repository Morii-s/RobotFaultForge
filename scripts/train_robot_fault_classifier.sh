#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-python}"

# Override these values with environment variables or append run.py arguments
# to this script.
DATA_ROOT="${DATA_ROOT:-$ROOT_DIR/data}"
DATASET_FILE="${DATASET_FILE:-}"
SEQ_LEN="${SEQ_LEN:-48}"
WINDOW_STRIDE="${WINDOW_STRIDE:-16}"
EPOCHS="${EPOCHS:-100}"
BATCH_SIZE="${BATCH_SIZE:-32}"
LEARNING_RATE="${LEARNING_RATE:-0.0001}"
CHECKPOINTS="${CHECKPOINTS:-$ROOT_DIR/checkpoints}"
DES="${DES:-robot_fault}"
PATIENCE="${PATIENCE:-3}"
DROPOUT="${DROPOUT:-0.1}"
WEIGHT_DECAY="${WEIGHT_DECAY:-0}"
D_MODEL="${D_MODEL:-64}"
N_HEADS="${N_HEADS:-4}"
WAVELET_LEVELS="${WAVELET_LEVELS:-2}"
NUM_WORKERS="${NUM_WORKERS:-0}"
CROSS_SCALE_MODE="${CROSS_SCALE_MODE:-attention}"
PATCH_RELATION_MODE="${PATCH_RELATION_MODE:-local_conv}"
GRANULARITY_MODE="${GRANULARITY_MODE:-adaptive}"
USE_AXIS_GROUPED_FEATURES="${USE_AXIS_GROUPED_FEATURES:-0}"
GENERATED_PATH="${GENERATED_PATH:-}"

EXTRA_ARGS=()
if [[ -n "$DATASET_FILE" ]]; then
  EXTRA_ARGS+=(--dataset_file "$DATASET_FILE")
fi
if [[ -n "$GENERATED_PATH" ]]; then
  EXTRA_ARGS+=(--generated_path "$GENERATED_PATH")
fi

cd "$ROOT_DIR"
exec "$PYTHON_BIN" classifier/run.py \
  --task_name classification \
  --is_training 1 \
  --model_id robot_fault \
  --model FreqMixer \
  --data fault \
  --root_path "$DATA_ROOT" \
  --seq_len "$SEQ_LEN" \
  --window_stride "$WINDOW_STRIDE" \
  --enc_in 12 \
  --dec_in 12 \
  --c_out 12 \
  --num_class 4 \
  --train_epochs "$EPOCHS" \
  --batch_size "$BATCH_SIZE" \
  --learning_rate "$LEARNING_RATE" \
  --checkpoints "$CHECKPOINTS" \
  --des "$DES" \
  --patience "$PATIENCE" \
  --dropout "$DROPOUT" \
  --weight_decay "$WEIGHT_DECAY" \
  --d_model "$D_MODEL" \
  --n_heads "$N_HEADS" \
  --m "$WAVELET_LEVELS" \
  --num_workers "$NUM_WORKERS" \
  --cross_scale_mode "$CROSS_SCALE_MODE" \
  --patch_relation_mode "$PATCH_RELATION_MODE" \
  --granularity_mode "$GRANULARITY_MODE" \
  --use_axis_grouped_features "$USE_AXIS_GROUPED_FEATURES" \
  "${EXTRA_ARGS[@]}" \
  "$@"
