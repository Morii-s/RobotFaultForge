# Classifier

This directory contains the FreqMixer classification model, data provider, supervised training loop, and generated-data evaluation entry point.

Run from the repository root:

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

The classifier trains on the original CSV windows. Pass `--generated_path` to evaluate a generated `.npz` after the checkpoint is loaded.
