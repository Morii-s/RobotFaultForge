#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DATA_ROOT="${DATA_ROOT:-$ROOT_DIR/data}"
WINDOW_SIZE="${WINDOW_SIZE:-48}"
WINDOW_STRIDE="${WINDOW_STRIDE:-16}"
DATASET_FILE="${DATASET_FILE:-}"
SAMPLE_TYPE="${SAMPLE_TYPE:-ddim}"
STATE="${STATE:-train}"
if [[ -n "$DATASET_FILE" ]]; then
  DATASET_NAME="${DATASET_FILE%.csv}"
  DEFAULT_MODEL_PATH="$ROOT_DIR/generator/weights/robot_fault_${DATASET_NAME}_${WINDOW_SIZE}.pth"
  DEFAULT_GENERATED_PATH="$ROOT_DIR/generator/weights/syn_data/syn_robot_fault_${DATASET_NAME}_DiffUnet_fre_${WINDOW_SIZE}${SAMPLE_TYPE}.npz"
  DEFAULT_DES="robot_fault_${DATASET_NAME}"
else
  DEFAULT_MODEL_PATH="$ROOT_DIR/generator/weights/DiffUnet_fre_robot_fault_${WINDOW_SIZE}.pth"
  DEFAULT_GENERATED_PATH="$ROOT_DIR/generator/weights/syn_data/syn_robot_fault_DiffUnet_fre_${WINDOW_SIZE}${SAMPLE_TYPE}.npz"
  DEFAULT_DES="robot_fault"
fi
MODEL_PATH="${MODEL_PATH:-$DEFAULT_MODEL_PATH}"
GENERATED_PATH="${GENERATED_PATH:-$DEFAULT_GENERATED_PATH}"
DES="${DES:-$DEFAULT_DES}"

DATASET_FILE="$DATASET_FILE" \
DATA_ROOT="$DATA_ROOT" \
WINDOW_SIZE="$WINDOW_SIZE" \
WINDOW_STRIDE="$WINDOW_STRIDE" \
SAMPLE_TYPE="$SAMPLE_TYPE" \
STATE="$STATE" \
MODEL_PATH="$MODEL_PATH" \
SYNDATA_PATH="$GENERATED_PATH" \
bash "$ROOT_DIR/scripts/train_robot_fault_generator.sh"

if [[ ! -f "$GENERATED_PATH" ]]; then
  echo "generated data file not found after generation: $GENERATED_PATH" >&2
  exit 1
fi

SEQ_LEN="$WINDOW_SIZE" \
DATA_ROOT="$DATA_ROOT" \
WINDOW_STRIDE="$WINDOW_STRIDE" \
DATASET_FILE="$DATASET_FILE" \
GENERATED_PATH="$GENERATED_PATH" \
DES="$DES" \
bash "$ROOT_DIR/scripts/train_robot_fault_classifier.sh"
