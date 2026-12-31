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

## Data contract and labels

The robot mode expects seven CSV files under `data/`. Every file contains 12
numeric sensor channels. The loader keeps the time order inside each file and
creates windows with length 48 and stride 16 by default.

| File | Four dimensional condition label |
| --- | --- |
| `normal.csv` | `[0, 0, 0, 0]` |
| `fault1.csv` | `[0, 0, 1, 0]` |
| `fault2.csv` | `[0, 1, 0, 0]` |
| `fault3.csv` | `[0, 0, 0, 1]` |
| `2021_59.csv` | `[1, 1, 0, 0]` |
| `2021_60.csv` | `[1, 0, 1, 0]` |
| `2021_61.csv` | `[0, 0, 1, 1]` |

The default mode reads all seven files and concatenates their windows. Setting
`DATASET_FILE` or passing `--dataset_file` restricts both models to one CSV.
This selection is implemented in [common/fault_data.py](common/fault_data.py)
and [classifier/data_provider/data_loader.py](classifier/data_provider/data_loader.py).

Each file is split by time into 70% train, 15% validation, and 15% test. The
generator uses the train and test portions and leaves the validation portion
unused. The classifier uses all three portions. Windows never cross a split
boundary.

The generator fits a per-channel min-max scaler on the training portion and
restores generated windows to the original sensor units before saving them.
The classifier fits its own per-channel standardization statistics on its
training portion. During generated-data evaluation, the raw generated windows
are transformed with those classifier statistics before the FreqMixer forward
pass.

## End-to-end flow

```mermaid
flowchart LR
    A[Seven robot CSV files] --> B[Time ordered split]
    B --> C[48 step windows and 12 channels]
    C --> D[Conditional DiffUnet_fre training]
    D --> E[DDIM or DDPM sampling]
    E --> F[Generated NPZ in sensor units]
    C --> G[FreqMixer training on original CSV windows]
    F --> H[Classifier generated-data evaluation]
    G --> H
    D --> I[Optional generation quality metrics]
```

The normal pipeline runs the generator first. It trains on original windows,
generates a synthetic window for each training condition label, and saves
`data` and `label` arrays in an `.npz` file. The classifier then trains only on
the original CSV windows. After the best validation checkpoint is restored, it
evaluates both the held-out test split and the generated windows.

The generated-data evaluation uses the labels stored in the `.npz` file. It
reports exact match, micro-F1, and macro-F1. The original training split is
never replaced by generated windows.

## Generator technical details

The robot generator is [generator/MainCondition.py](generator/MainCondition.py)
with `model_name=DiffUnet_fre`. It uses a one dimensional conditional Gaussian
diffusion model.

- The input is arranged as `[batch, channels, length]` with 12 channels and a
  default length of 48.
- The model predicts diffusion noise with classifier-free condition dropout.
- At inference, classifier-free guidance evaluates the conditioned branch with
  condition dropout disabled and the unconditional branch with dropout set to
  one. The constant-channel auxiliary loss also evaluates the conditioned
  branch explicitly, so randomly dropped labels do not send that supervision
  through the unconditional path.
- A four dimensional file condition is embedded and injected into the U-Net
  residual blocks together with the diffusion time embedding.
- The U-Net uses residual convolution blocks, downsampling, upsampling, and
  skip connections.
- An optional axis-grouped stem pairs `vfb0` with `current0` through
  `vfb5` with `current5`. A shared temporal encoder processes each pair, then
  cross-axis attention mixes the six axis representations before they join the
  original U-Net stem. Enable it with `USE_AXIS_GROUPED_STEM=1`. It is disabled
  by default and requires the 12 input channels in that order.
- `Adaptive_Spectral_Block_c` and `Adaptive_Spectral_Block_t` apply FFT based
  frequency processing. The channel branch forms channel-domain attention and
  the temporal branch forms time-domain attention. The temporal branch also
  applies an adaptive high-frequency mask.
- Training uses 500 diffusion steps by default. DDIM uses 50 reverse steps by
  default, while DDPM uses the full diffusion step count.
- Sampling exposes `ddim_eta`, `cond_scale`, and `clip_denoised`. Training
  exposes `cond_drop_prob`, and `use_minus_trend` controls the frequency U-Net
  minus-trend block. If condition dropout is zero, CFG scale is forced to 1.
- Robot training balances condition sampling, adds a condition-specific output
  adapter, and applies an auxiliary `x_start` loss. A separate constant-channel
  `x_start` loss detects channels that are constant within each condition's
  training windows and supervises their true values through the conditional
  model path. Detection is per condition, so a channel that varies within a
  condition remains learned from its observed values.
- The seven known multi-hot conditions also use a discrete lookup embedding, so
  the model does not interpolate between unrelated fault combinations.
- Training data stays on the CPU dataset. Only the current batch is moved to
  the GPU. Sampling also processes labels in batches and immediately copies
  generated windows back to CPU memory.

The generator states have the following behavior.

| State | Operation |
| --- | --- |
| `train` | Train the diffusion model and sample generated windows |
| `sample` | Load a generator checkpoint, sample, and run quality metrics |
| `eval` | Load an existing generated `.npz` and run quality metrics |
| `all` | Train, sample, and run quality metrics |

The pipeline defaults to `STATE=train` so it can produce data for classifier
evaluation without running the slower quality metrics. Use `STATE=all` when a
complete generation quality report is required.

## Generator quality metrics

For robot data, RUL prediction metrics are skipped because the labels describe
fault conditions rather than remaining useful life. The optional evaluation
stage computes distribution, temporal, and margin measurements.

- The discriminative metric trains a GRU discriminator to distinguish real and
  generated windows.
- Context-FID trains TS2Vec representations and computes a Fréchet distance
  between real and generated representations.
- Cross-correlation loss compares channel cross-correlation statistics.
- Margin statistics report per-channel spread and zero-rate preservation. This
  keeps the stopped fourth axis in `2021_61.csv` as a physical signal.

Overall metrics use the real training distribution for compatibility with the
original evaluation. Robot data also receives a per-condition report that
matches each generated label to held-out test windows before computing
Context-FID, discriminator score, cross-correlation, spread ratio, and zero-rate
error.

## Classifier technical details

The classifier entry point is [classifier/run.py](classifier/run.py) with
`task_name=classification`, `data=fault`, and `model=FreqMixer`. Its output is
four logits, trained with `BCEWithLogitsLoss` for the four dimensional labels.

The FreqMixer forward pass has these stages.

1. RevIN normalizes each input window before frequency processing.
2. A stationary wavelet transform decomposes every sensor channel into the
   approximation and detail scales. With `m=2`, the model uses three wavelet
   levels.
3. Each wavelet level is converted into patches. Adaptive granularity creates
   several patch sizes and strides, aligns their patch counts, and fuses them
   with learned gates.
4. The first cross-scale attention layer exchanges patch features between
   adjacent wavelet levels. Its attention inputs are query, key, and value
   projections with multi-head scaled dot-product attention.
5. Local patch mixing uses depthwise and pointwise temporal convolutions to
   model neighboring patches.
6. Patch mixing and channel mixing MLPs process the fused frequency features.
7. A second cross-scale attention stage pools one summary token per wavelet
   level, performs global scale interaction, and broadcasts the residual update
   back to all patches.
8. The pooled multi-scale representation goes through a LayerNorm and MLP
   classifier to produce the four fault logits.

The two attention stages have different roles. The first preserves local patch
interactions between neighboring frequency scales. The second models global
relationships between wavelet scales through summary tokens, which limits its
attention map size.

During training, the checkpoint with the lowest validation BCE loss is saved.
Early stopping uses the `patience` setting. The final test evaluation saves
logits and labels under `results/` and prints exact-match, micro-F1, and
macro-F1.

Single-file classifier runs are useful for source-specific experiments. A
single CSV has one fixed file-derived label, so its classifier metrics measure
fit to that condition. Cross-fault classification requires the default mode
that loads all seven files or a leave-one-file-out experiment.

## Train the generator

The parameterized wrapper is [scripts/train_robot_fault_generator.sh](scripts/train_robot_fault_generator.sh).

```bash
bash scripts/train_robot_fault_generator.sh
```

The defaults use 48 step windows, stride 16, 50 epochs, DDIM sampling, and 50 sampling steps. Environment variables such as `EPOCHS`, `BATCH_SIZE`, `WINDOW_SIZE`, `SAMPLE_TYPE`, and `STATE` override the defaults. Extra arguments are passed through to `generator/MainCondition.py`.

```bash
STATE=sample SAMPLE_TYPE=ddim bash scripts/train_robot_fault_generator.sh
```

To train or sample with the optional axis-grouped stem, use the same switch for
both commands. The model and generated-data default paths include an
`axisgrouped` suffix so the two architectures do not reuse each other's files.

```bash
USE_AXIS_GROUPED_STEM=1 STATE=train bash scripts/train_robot_fault_generator.sh
USE_AXIS_GROUPED_STEM=1 STATE=sample bash scripts/train_robot_fault_generator.sh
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

The classifier can optionally encode the six `vfb_i`/`current_i` sensor-axis
pairs and attend across the six axes with `USE_AXIS_GROUPED_FEATURES=1`. The
baseline remains the default. This setting changes the classifier architecture
and gets a separate checkpoint path, so use the same value for training and
evaluation.

```bash
USE_AXIS_GROUPED_FEATURES=1 bash scripts/train_robot_fault_classifier.sh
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

## Run one robot CSV at a time

The seven robot CSV files can also be treated as separate datasets. Pass the
file name through `DATASET_FILE` when running the pipeline:

```bash
DATASET_FILE=fault2.csv bash scripts/run_robot_fault_pipeline.sh
```

When `DATASET_FILE` is set, both stages load only that CSV and write their
checkpoint and generated data to dataset-specific paths.

## Robot dataset grid search

The repository includes separate grids for the classifier and conditional
generator. Each script contains an initial grid for every robot CSV, so the
files are searched independently:

```bash
# Search all seven CSV files
bash scripts/grid_search_robot_fault_classifier.sh
bash scripts/grid_search_robot_fault_generator.sh

# Search one CSV only
bash scripts/grid_search_robot_fault_classifier.sh fault2.csv
bash scripts/grid_search_robot_fault_generator.sh fault2.csv
```

Each run writes a `train.log`, its own checkpoint or generated `.npz`, and a
`summary.csv` under `runs/grid/classifier/` or `runs/grid/generator/`. The
per-file defaults can be overridden with variables such as
`GRID_FAULT2_D_MODELS`, `GRID_FAULT2_LEARNING_RATES`,
`GRID_FAULT2_BATCH_SIZES`, and `GRID_FAULT2_DIFFUSION_STEPS`. Values in a grid
variable are separated by spaces. Set `DRY_RUN=1` to list all combinations
without starting training.
