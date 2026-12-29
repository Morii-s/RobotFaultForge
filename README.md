# RobotFaultForge

RobotFaultForge is the end to end pipeline for conditional robot fault sequence generation and multi label classification.

Pinned dependencies for both modules are documented in [requirements.md](requirements.md). Installable versions are listed in the root [requirements.txt](requirements.txt).

## Project layout

```text
generator/      conditional diffusion generation and generation quality metrics
classifier/     FreqMixer model, data loader, training, and classification evaluation
common/         shared robot fault labels, window loading, and generated-file validation
data/           source robot CSV files
scripts/        generator, classifier, and end-to-end run scripts
```

## Pipeline

```text
robot fault CSV files
  -> shared 12 channel windows and 4 dimensional fault labels
  -> conditional DiffUnet_fre generation
  -> generated sequences restored to sensor units
  -> FreqMixer multi label fault classification
```

The generator uses `robot_fault` with 48 step windows and four fault conditions. The classifier uses `data=fault` with the same source files, labels, and time ordered split.

## Train the generator

The parameterized wrapper is [scripts/train_robot_fault_generator.sh](scripts/train_robot_fault_generator.sh).

```bash
bash scripts/train_robot_fault_generator.sh
```

The defaults use 48 step windows, stride 16, 50 epochs, DDIM sampling, and 50 sampling steps. Environment variables such as `EPOCHS`, `BATCH_SIZE`, `WINDOW_SIZE`, `SAMPLE_TYPE`, and `STATE` override the defaults. Extra arguments are passed through to `generator/MainCondition.py`.

```bash
STATE=sample SAMPLE_TYPE=ddim bash scripts/train_robot_fault_generator.sh
```

The equivalent direct command is:

```bash
python generator/MainCondition.py \
  --dataset robot_fault \
  --model_name DiffUnet_fre \
  --state train \
  --data_root ./data \
  --window_size 48 \
  --window_stride 16 \
  --input_size 12 \
  --condition_dim 4 \
  --sample_type ddim \
  --sampling_timesteps 50
```

## Train the classifier

The parameterized wrapper is [scripts/train_robot_fault_classifier.sh](scripts/train_robot_fault_classifier.sh).

```bash
bash scripts/train_robot_fault_classifier.sh
```

The defaults use 48 step windows, stride 16, a 64 dimensional model, four attention heads, two wavelet levels, adaptive granularity, and local patch mixing. Environment variables such as `EPOCHS`, `BATCH_SIZE`, `D_MODEL`, `N_HEADS`, `WAVELET_LEVELS`, `CROSS_SCALE_MODE`, and `GRANULARITY_MODE` override the defaults. Extra arguments are passed through to `classifier/run.py`.

```bash
D_MODEL=32 N_HEADS=4 EPOCHS=50 bash scripts/train_robot_fault_classifier.sh
```

If `GENERATED_PATH` points to a diffusion output `.npz`, the trained classifier evaluates those generated windows after the real CSV training finishes. The labels saved by the generator are used as evaluation targets. The classifier training split remains the original CSV data.

```bash
GENERATED_PATH=generator/weights/syn_data/syn_robot_fault_DiffUnet_fre_48ddim.npz \
  bash scripts/train_robot_fault_classifier.sh
```

To evaluate an existing classifier checkpoint without retraining, use the same classifier arguments with `--is_training 0`. The checkpoint directory must match the training settings.

```bash
python classifier/run.py \
  --task_name classification \
  --is_training 0 \
  --model_id robot_fault \
  --model FreqMixer \
  --data fault \
  --root_path ./data \
  --seq_len 48 \
  --window_stride 16 \
  --generated_path generator/weights/syn_robot_fault_DiffUnet_fre_48ddim.npz
```

To run the two stages in sequence, use [scripts/run_robot_fault_pipeline.sh](scripts/run_robot_fault_pipeline.sh).

```bash
bash scripts/run_robot_fault_pipeline.sh
```

The equivalent direct command is:

```bash
python classifier/run.py \
  --task_name classification \
  --is_training 1 \
  --model_id robot_fault \
  --model FreqMixer \
  --data fault \
  --root_path ./data \
  --seq_len 48 \
  --window_stride 16
```

Raw datasets, generated samples, checkpoints, and caches stay outside the repository commit.

## Run in a container

The Docker image uses PyTorch 2.1.2 with CUDA 12.1 and installs the shared runtime dependencies for both tasks. The CSV files and output directories should be mounted at runtime.

```bash
docker build -t robotfaultforge:latest .
docker run --rm --gpus all \
  -v "$PWD/data:/workspace/data:ro" \
  -v "$PWD/runs/generator:/workspace/generator/weights" \
  -v "$PWD/runs/classifier:/workspace/checkpoints" \
  robotfaultforge:latest \
  bash scripts/train_robot_fault_generator.sh
```

Run the classifier with the same image and mounts:

```bash
docker run --rm --gpus all \
  -v "$PWD/data:/workspace/data:ro" \
  -v "$PWD/runs/generator:/workspace/generator/weights" \
  -v "$PWD/runs/classifier:/workspace/checkpoints" \
  -v "$PWD/runs/results:/workspace/results" \
  -e GENERATED_PATH=/workspace/generator/weights/syn_data/syn_robot_fault_DiffUnet_fre_48ddim.npz \
  robotfaultforge:latest \
  bash scripts/train_robot_fault_classifier.sh
```

The complete container pipeline can run in one container so the generated file is available to the classifier:

```bash
docker run --rm --gpus all \
  -v "$PWD/data:/workspace/data:ro" \
  -v "$PWD/runs/generator:/workspace/generator/weights" \
  -v "$PWD/runs/classifier:/workspace/checkpoints" \
  -v "$PWD/runs/results:/workspace/results" \
  robotfaultforge:latest \
  bash scripts/run_robot_fault_pipeline.sh
```

The container is intended for NVIDIA GPU execution and requires the NVIDIA Container Toolkit on the host.
