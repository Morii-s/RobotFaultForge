# RobotFaultForge

RobotFaultForge is the end to end pipeline for conditional robot fault sequence generation and multi label classification.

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

The defaults use 48 step windows, stride 16, 50 epochs, DDIM sampling, and 50 sampling steps. Environment variables such as `EPOCHS`, `BATCH_SIZE`, `WINDOW_SIZE`, `SAMPLE_TYPE`, and `STATE` override the defaults. Extra arguments are passed through to `MainCondition.py`.

```bash
STATE=sample SAMPLE_TYPE=ddim bash scripts/train_robot_fault_generator.sh
```

The equivalent direct command is:

```bash
python MetaIndux-TS/MainCondition.py \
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

The defaults use 48 step windows, stride 16, a 64 dimensional model, four attention heads, two wavelet levels, adaptive granularity, and local patch mixing. Environment variables such as `EPOCHS`, `BATCH_SIZE`, `D_MODEL`, `N_HEADS`, `WAVELET_LEVELS`, `CROSS_SCALE_MODE`, and `GRANULARITY_MODE` override the defaults. Extra arguments are passed through to `run.py`.

```bash
D_MODEL=32 N_HEADS=4 EPOCHS=50 bash scripts/train_robot_fault_classifier.sh
```

The equivalent direct command is:

```bash
python run.py \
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
