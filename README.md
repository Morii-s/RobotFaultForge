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

```bash
python MetaIndux-TS/MainCondition.py \\
  --dataset robot_fault \\
  --model_name DiffUnet_fre \\
  --state train \\
  --data_root ./data \\
  --window_size 48 \\
  --window_stride 16 \\
  --input_size 12 \\
  --condition_dim 4 \\
  --sample_type ddim \\
  --sampling_timesteps 50
```

## Train the classifier

```bash
python run.py \\
  --task_name classification \\
  --is_training 1 \\
  --model_id robot_fault \\
  --model FreqMixer \\
  --data fault \\
  --root_path ./data \\
  --seq_len 48 \\
  --window_stride 16
```

Raw datasets, generated samples, checkpoints, and caches stay outside the repository commit.
