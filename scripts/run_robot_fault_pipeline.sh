#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
WINDOW_SIZE="${WINDOW_SIZE:-48}"
SAMPLE_TYPE="${SAMPLE_TYPE:-ddim}"
GENERATED_PATH="${GENERATED_PATH:-$ROOT_DIR/MetaIndux-TS/weights/syn_data/syn_robot_fault_DiffUnet_fre_${WINDOW_SIZE}${SAMPLE_TYPE}.npz}"

bash "$ROOT_DIR/scripts/train_robot_fault_generator.sh"

if [[ ! -f "$GENERATED_PATH" ]]; then
  echo "generated data file not found after generation: $GENERATED_PATH" >&2
  exit 1
fi

SEQ_LEN="$WINDOW_SIZE" \
GENERATED_PATH="$GENERATED_PATH" \
bash "$ROOT_DIR/scripts/train_robot_fault_classifier.sh"
