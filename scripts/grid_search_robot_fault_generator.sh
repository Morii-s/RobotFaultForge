#!/usr/bin/env bash
set -euo pipefail

# Run a separate conditional diffusion grid for each robot CSV. The first
# positional argument selects one file. With no argument, all seven files are searched.

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DATA_ROOT="${DATA_ROOT:-$ROOT_DIR/data}"
OUTPUT_ROOT="${OUTPUT_ROOT:-$ROOT_DIR/runs/grid/generator}"
EPOCHS="${EPOCHS:-50}"
WINDOW_SIZE="${WINDOW_SIZE:-48}"
WINDOW_STRIDE="${WINDOW_STRIDE:-16}"
SAMPLE_TYPE="${SAMPLE_TYPE:-ddim}"
USE_AXIS_GROUPED_STEM="${USE_AXIS_GROUPED_STEM:-0}"
STOP_ON_ERROR="${STOP_ON_ERROR:-0}"
DRY_RUN="${DRY_RUN:-0}"
ARCH_TAG=""
if [[ "$USE_AXIS_GROUPED_STEM" == "1" ]]; then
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
      GRID_LEARNING_RATES="${GRID_NORMAL_LEARNING_RATES:-0.001 0.002}"
      GRID_BATCH_SIZES="${GRID_NORMAL_BATCH_SIZES:-64}"
      GRID_DIFFUSION_STEPS="${GRID_NORMAL_DIFFUSION_STEPS:-500}"
      GRID_SAMPLING_TIMESTEPS="${GRID_NORMAL_SAMPLING_TIMESTEPS:-50}"
      ;;
    fault1.csv)
      GRID_LEARNING_RATES="${GRID_FAULT1_LEARNING_RATES:-0.0005 0.001}"
      GRID_BATCH_SIZES="${GRID_FAULT1_BATCH_SIZES:-64}"
      GRID_DIFFUSION_STEPS="${GRID_FAULT1_DIFFUSION_STEPS:-500}"
      GRID_SAMPLING_TIMESTEPS="${GRID_FAULT1_SAMPLING_TIMESTEPS:-50}"
      ;;
    fault2.csv)
      GRID_LEARNING_RATES="${GRID_FAULT2_LEARNING_RATES:-0.0005 0.001}"
      GRID_BATCH_SIZES="${GRID_FAULT2_BATCH_SIZES:-64}"
      GRID_DIFFUSION_STEPS="${GRID_FAULT2_DIFFUSION_STEPS:-500}"
      GRID_SAMPLING_TIMESTEPS="${GRID_FAULT2_SAMPLING_TIMESTEPS:-50}"
      ;;
    fault3.csv)
      GRID_LEARNING_RATES="${GRID_FAULT3_LEARNING_RATES:-0.0005 0.001}"
      GRID_BATCH_SIZES="${GRID_FAULT3_BATCH_SIZES:-64}"
      GRID_DIFFUSION_STEPS="${GRID_FAULT3_DIFFUSION_STEPS:-500}"
      GRID_SAMPLING_TIMESTEPS="${GRID_FAULT3_SAMPLING_TIMESTEPS:-50}"
      ;;
    2021_59.csv)
      GRID_LEARNING_RATES="${GRID_2021_59_LEARNING_RATES:-0.001 0.002}"
      GRID_BATCH_SIZES="${GRID_2021_59_BATCH_SIZES:-64 128}"
      GRID_DIFFUSION_STEPS="${GRID_2021_59_DIFFUSION_STEPS:-500}"
      GRID_SAMPLING_TIMESTEPS="${GRID_2021_59_SAMPLING_TIMESTEPS:-50}"
      ;;
    2021_60.csv)
      GRID_LEARNING_RATES="${GRID_2021_60_LEARNING_RATES:-0.0005 0.001}"
      GRID_BATCH_SIZES="${GRID_2021_60_BATCH_SIZES:-64 128}"
      GRID_DIFFUSION_STEPS="${GRID_2021_60_DIFFUSION_STEPS:-500}"
      GRID_SAMPLING_TIMESTEPS="${GRID_2021_60_SAMPLING_TIMESTEPS:-50}"
      ;;
    2021_61.csv)
      GRID_LEARNING_RATES="${GRID_2021_61_LEARNING_RATES:-0.0005 0.001}"
      GRID_BATCH_SIZES="${GRID_2021_61_BATCH_SIZES:-64 128}"
      GRID_DIFFUSION_STEPS="${GRID_2021_61_DIFFUSION_STEPS:-500}"
      GRID_SAMPLING_TIMESTEPS="${GRID_2021_61_SAMPLING_TIMESTEPS:-50}"
      ;;
    *)
      echo "unknown robot dataset file: $dataset" >&2
      exit 2
      ;;
  esac

  GRID_LEARNING_RATES="${GRID_LEARNING_RATES_OVERRIDE:-$GRID_LEARNING_RATES}"
  GRID_BATCH_SIZES="${GRID_BATCH_SIZES_OVERRIDE:-$GRID_BATCH_SIZES}"
  GRID_DIFFUSION_STEPS="${GRID_DIFFUSION_STEPS_OVERRIDE:-$GRID_DIFFUSION_STEPS}"
  GRID_SAMPLING_TIMESTEPS="${GRID_SAMPLING_TIMESTEPS_OVERRIDE:-$GRID_SAMPLING_TIMESTEPS}"
}

mkdir -p "$OUTPUT_ROOT"
SUMMARY="$OUTPUT_ROOT/summary.csv"
printf 'dataset_file,axis_grouped_stem,batch_size,learning_rate,diffusion_steps,sampling_timesteps,status,log_dir,metric_line\n' > "$SUMMARY"

for dataset in "${DATASETS[@]}"; do
  if [[ ! -f "$DATA_ROOT/$dataset" ]]; then
    echo "dataset file not found: $DATA_ROOT/$dataset" >&2
    exit 1
  fi

  configure_grid "$dataset"
  read -r -a learning_rates <<< "$GRID_LEARNING_RATES"
  read -r -a batch_sizes <<< "$GRID_BATCH_SIZES"
  read -r -a diffusion_steps <<< "$GRID_DIFFUSION_STEPS"
  read -r -a sampling_timesteps <<< "$GRID_SAMPLING_TIMESTEPS"
  dataset_name="${dataset%.csv}"

  for batch_size in "${batch_sizes[@]}"; do
    for learning_rate in "${learning_rates[@]}"; do
      for diffusion_step in "${diffusion_steps[@]}"; do
        for sampling_step in "${sampling_timesteps[@]}"; do
          rate_tag="${learning_rate//./p}"
          run_id="bs${batch_size}_lr${rate_tag}_T${diffusion_step}_st${sampling_step}${ARCH_TAG}"
          run_dir="$OUTPUT_ROOT/$dataset_name/$run_id"
          model_path="$run_dir/model.pth"
          syndata_path="$run_dir/synthetic.npz"
          log_file="$run_dir/train.log"
          mkdir -p "$run_dir"

          echo "[generator-grid] $dataset $run_id"
          if [[ "$DRY_RUN" == "1" ]]; then
            printf '%s,%s,%s,%s,%s,%s,dry-run,%s,\n' \
              "$dataset" "$USE_AXIS_GROUPED_STEM" "$batch_size" "$learning_rate" "$diffusion_step" \
              "$sampling_step" "$run_dir" >> "$SUMMARY"
            continue
          fi

          if DATASET_FILE="$dataset" \
             DATA_ROOT="$DATA_ROOT" \
             WINDOW_SIZE="$WINDOW_SIZE" \
             WINDOW_STRIDE="$WINDOW_STRIDE" \
             EPOCHS="$EPOCHS" \
             BATCH_SIZE="$batch_size" \
             LEARNING_RATE="$learning_rate" \
             DIFFUSION_STEPS="$diffusion_step" \
             SAMPLE_TYPE="$SAMPLE_TYPE" \
             USE_AXIS_GROUPED_STEM="$USE_AXIS_GROUPED_STEM" \
             SAMPLING_TIMESTEPS="$sampling_step" \
             STATE="all" \
             MODEL_PATH="$model_path" \
             SYNDATA_PATH="$syndata_path" \
             bash "$ROOT_DIR/scripts/train_robot_fault_generator.sh" 2>&1 | tee "$log_file"; then
            status="ok"
          else
            status="failed"
          fi

          metric_line="$(grep -E 'Context_FID_score|CrossCorrel_Loss|discriminative' "$log_file" | tail -3 | tr '\n' ' ' || true)"
          metric_line="${metric_line//\"/\"\"}"
          printf '%s,%s,%s,%s,%s,%s,%s,%s,"%s"\n' \
            "$dataset" "$USE_AXIS_GROUPED_STEM" "$batch_size" "$learning_rate" "$diffusion_step" \
            "$sampling_step" "$status" "$run_dir" "$metric_line" >> "$SUMMARY"

          if [[ "$status" == "failed" && "$STOP_ON_ERROR" == "1" ]]; then
            exit 1
          fi
        done
      done
    done
  done
done

echo "generator grid completed: $SUMMARY"
