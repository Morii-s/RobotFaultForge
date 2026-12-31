#!/usr/bin/env bash
set -euo pipefail

# Run a separate classifier grid for each robot CSV. The first positional
# argument selects one file. With no argument, all seven files are searched.

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DATA_ROOT="${DATA_ROOT:-$ROOT_DIR/data}"
OUTPUT_ROOT="${OUTPUT_ROOT:-$ROOT_DIR/runs/grid/classifier}"
EPOCHS="${EPOCHS:-100}"
BATCH_SIZE="${BATCH_SIZE:-32}"
WINDOW_SIZE="${WINDOW_SIZE:-48}"
WINDOW_STRIDE="${WINDOW_STRIDE:-16}"
NUM_WORKERS="${NUM_WORKERS:-0}"
STOP_ON_ERROR="${STOP_ON_ERROR:-0}"
DRY_RUN="${DRY_RUN:-0}"
USE_AXIS_GROUPED_FEATURES="${USE_AXIS_GROUPED_FEATURES:-0}"
ARCH_TAG=""
if [[ "$USE_AXIS_GROUPED_FEATURES" == "1" ]]; then
  ARCH_TAG="_axisgrouped"
fi

ALL_DATASETS=(
  normal.csv
  fault1.csv
  fault2.csv
  fault3.csv
  2021_59.csv
  2021_60.csv
  2021_61.csv
)

if [[ $# -gt 1 ]]; then
  echo "usage: $0 [dataset_file]" >&2
  exit 2
fi

if [[ $# -eq 1 ]]; then
  DATASETS=("$1")
else
  DATASETS=("${ALL_DATASETS[@]}")
fi

configure_grid() {
  local dataset="$1"
  case "$dataset" in
    normal.csv)
      GRID_D_MODELS="${GRID_NORMAL_D_MODELS:-32 64}"
      GRID_LEARNING_RATES="${GRID_NORMAL_LEARNING_RATES:-0.0001 0.0003}"
      GRID_N_HEADS="${GRID_NORMAL_N_HEADS:-4}"
      GRID_WAVELET_LEVELS="${GRID_NORMAL_WAVELET_LEVELS:-2}"
      ;;
    fault1.csv)
      GRID_D_MODELS="${GRID_FAULT1_D_MODELS:-64 96}"
      GRID_LEARNING_RATES="${GRID_FAULT1_LEARNING_RATES:-0.00005 0.0001}"
      GRID_N_HEADS="${GRID_FAULT1_N_HEADS:-4}"
      GRID_WAVELET_LEVELS="${GRID_FAULT1_WAVELET_LEVELS:-2}"
      ;;
    fault2.csv)
      GRID_D_MODELS="${GRID_FAULT2_D_MODELS:-64 128}"
      GRID_LEARNING_RATES="${GRID_FAULT2_LEARNING_RATES:-0.00005 0.0001}"
      GRID_N_HEADS="${GRID_FAULT2_N_HEADS:-4}"
      GRID_WAVELET_LEVELS="${GRID_FAULT2_WAVELET_LEVELS:-3}"
      ;;
    fault3.csv)
      GRID_D_MODELS="${GRID_FAULT3_D_MODELS:-64 96}"
      GRID_LEARNING_RATES="${GRID_FAULT3_LEARNING_RATES:-0.00005 0.0001}"
      GRID_N_HEADS="${GRID_FAULT3_N_HEADS:-4}"
      GRID_WAVELET_LEVELS="${GRID_FAULT3_WAVELET_LEVELS:-3}"
      ;;
    2021_59.csv)
      GRID_D_MODELS="${GRID_2021_59_D_MODELS:-32 64}"
      GRID_LEARNING_RATES="${GRID_2021_59_LEARNING_RATES:-0.0001 0.0003}"
      GRID_N_HEADS="${GRID_2021_59_N_HEADS:-4}"
      GRID_WAVELET_LEVELS="${GRID_2021_59_WAVELET_LEVELS:-2}"
      ;;
    2021_60.csv)
      GRID_D_MODELS="${GRID_2021_60_D_MODELS:-64 96}"
      GRID_LEARNING_RATES="${GRID_2021_60_LEARNING_RATES:-0.00005 0.0001}"
      GRID_N_HEADS="${GRID_2021_60_N_HEADS:-4}"
      GRID_WAVELET_LEVELS="${GRID_2021_60_WAVELET_LEVELS:-2}"
      ;;
    2021_61.csv)
      GRID_D_MODELS="${GRID_2021_61_D_MODELS:-64 96}"
      GRID_LEARNING_RATES="${GRID_2021_61_LEARNING_RATES:-0.00005 0.0001}"
      GRID_N_HEADS="${GRID_2021_61_N_HEADS:-4}"
      GRID_WAVELET_LEVELS="${GRID_2021_61_WAVELET_LEVELS:-2}"
      ;;
    *)
      echo "unknown robot dataset file: $dataset" >&2
      exit 2
      ;;
  esac

  # These generic overrides are useful when comparing the same grid across files.
  GRID_D_MODELS="${GRID_D_MODELS_OVERRIDE:-$GRID_D_MODELS}"
  GRID_LEARNING_RATES="${GRID_LEARNING_RATES_OVERRIDE:-$GRID_LEARNING_RATES}"
  GRID_N_HEADS="${GRID_N_HEADS_OVERRIDE:-$GRID_N_HEADS}"
  GRID_WAVELET_LEVELS="${GRID_WAVELET_LEVELS_OVERRIDE:-$GRID_WAVELET_LEVELS}"
}

mkdir -p "$OUTPUT_ROOT"
SUMMARY="$OUTPUT_ROOT/summary.csv"
printf 'dataset_file,axis_grouped_features,d_model,n_heads,wavelet_levels,learning_rate,status,log_dir,metric_line\n' > "$SUMMARY"

for dataset in "${DATASETS[@]}"; do
  if [[ ! -f "$DATA_ROOT/$dataset" ]]; then
    echo "dataset file not found: $DATA_ROOT/$dataset" >&2
    exit 1
  fi

  configure_grid "$dataset"
  read -r -a d_models <<< "$GRID_D_MODELS"
  read -r -a learning_rates <<< "$GRID_LEARNING_RATES"
  read -r -a n_heads <<< "$GRID_N_HEADS"
  read -r -a wavelet_levels <<< "$GRID_WAVELET_LEVELS"
  dataset_name="${dataset%.csv}"

  for d_model in "${d_models[@]}"; do
    for heads in "${n_heads[@]}"; do
      for levels in "${wavelet_levels[@]}"; do
        for learning_rate in "${learning_rates[@]}"; do
          rate_tag="${learning_rate//./p}"
          run_id="dm${d_model}_nh${heads}_m${levels}_lr${rate_tag}${ARCH_TAG}"
          run_dir="$OUTPUT_ROOT/$dataset_name/$run_id"
          checkpoint_dir="$run_dir/checkpoints"
          log_file="$run_dir/train.log"
          mkdir -p "$run_dir"

          echo "[classifier-grid] $dataset $run_id"
          if [[ "$DRY_RUN" == "1" ]]; then
            printf '%s,%s,%s,%s,%s,%s,dry-run,%s,\n' \
              "$dataset" "$USE_AXIS_GROUPED_FEATURES" "$d_model" "$heads" "$levels" "$learning_rate" "$run_dir" >> "$SUMMARY"
            continue
          fi

          if DATASET_FILE="$dataset" \
             DATA_ROOT="$DATA_ROOT" \
             SEQ_LEN="$WINDOW_SIZE" \
             WINDOW_STRIDE="$WINDOW_STRIDE" \
             EPOCHS="$EPOCHS" \
             BATCH_SIZE="$BATCH_SIZE" \
             LEARNING_RATE="$learning_rate" \
             D_MODEL="$d_model" \
             N_HEADS="$heads" \
             WAVELET_LEVELS="$levels" \
             CHECKPOINTS="$checkpoint_dir" \
             DES="$dataset_name-$run_id" \
             NUM_WORKERS="$NUM_WORKERS" \
             USE_AXIS_GROUPED_FEATURES="$USE_AXIS_GROUPED_FEATURES" \
             bash "$ROOT_DIR/scripts/train_robot_fault_classifier.sh" 2>&1 | tee "$log_file"; then
            status="ok"
          else
            status="failed"
          fi

          metric_line="$(grep -E 'test .*metrics:' "$log_file" | tail -1 | tr '\n' ' ' || true)"
          metric_line="${metric_line//\"/\"\"}"
          printf '%s,%s,%s,%s,%s,%s,%s,%s,"%s"\n' \
            "$dataset" "$USE_AXIS_GROUPED_FEATURES" "$d_model" "$heads" "$levels" "$learning_rate" \
            "$status" "$run_dir" "$metric_line" >> "$SUMMARY"

          if [[ "$status" == "failed" && "$STOP_ON_ERROR" == "1" ]]; then
            exit 1
          fi
        done
      done
    done
  done
done

echo "classifier grid completed: $SUMMARY"
