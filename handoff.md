# Handoff Decision Record

- Date: 2026-12-31
- Project: RobotFaultForge
- Source task: Improve robot fault sequence generation quality after comparing the first classifier results with the thesis results.

## Decision

The seven robot CSV files describe discrete fault-condition distributions. Their signal characteristics differ by failed axis, fault type, channel coupling, and zero-channel behavior. A single conditional generator can still share common sensor structure, but a fully shared U-Net can cause interference between conditions and average away condition-specific features.

The generator now uses a shared `DiffUnet_fre` backbone with condition-specific capacity:

- balanced condition sampling
- a discrete lookup embedding for the seven known multi-hot conditions
- a condition-specific output adapter
- an auxiliary `x_start` loss
- a zero-channel loss for the `2021_61` condition

The existing `DATASET_FILE` interface remains the independent-model baseline. Each CSV can be trained and sampled separately so that the project can compare three settings:

1. the original seven-condition joint model
2. the improved shared model with condition-specific modules
3. one generator trained independently for each CSV

## Evaluation decision

Model selection will use condition-aware downstream metrics. Overall FID or channel variance alone is insufficient. The comparison should report generated-data exact match, micro-F1, macro-F1, per-condition exact match, discriminator accuracy, standard deviation ratios, and zero-rate preservation. The `2021_61` fourth-axis zero channels require a dedicated zero-rate check.

The classifier remains trained on original CSV windows. Generated data is evaluated after the classifier checkpoint is fixed. RUL metrics remain disabled for the robot dataset.

## Data-order assumption

The CSV files do not contain explicit timestamps. The loader treats row order as the local sampling order and never creates windows across CSV files or split boundaries. A row-shuffle ablation should be used before drawing conclusions from temporal metrics. If shuffling rows leaves results unchanged, the data should be treated as independent observations and the temporal generator and discriminator should be reconsidered.

## Runtime and compatibility

The supported GPU environment is a host installation with PyTorch 2.1.2 and the
matching CUDA 12.1 wheel. The Apple Silicon PyTorch installation was used for
local MPS smoke tests. Old generator checkpoints load with new condition modules
disabled when their weights are absent.

## Parameter adjustment logic

The classifier checkpoint is fixed during generator tuning. Generated windows are evaluated with the same classifier after every generator run so that changes in generated quality are comparable.

The tuning order is:

1. Reuse an existing generator checkpoint and sweep sampling parameters first. Test `cond_scale` values around `1.5`, `2.0`, `2.5`, and `3.0`, then compare `ddim_eta` values `0`, `0.5`, and `1.0`, `clip_denoised` values `0` and `1`, and sampling steps such as `25`, `50`, and `75`.
2. Retrain only after the best sampling region is identified. Compare `use_minus_trend`, `condition_adapter`, and `discrete_condition_embedding` as structural switches.
3. Tune training parameters after the structure is selected. Search learning rate, batch size, diffusion steps, training epochs, `cond_drop_prob`, `x0_loss_weight`, and `zero_channel_loss_weight`.
4. Compare the selected shared model against one independently trained generator per CSV. The independent runs use `DATASET_FILE` and keep separate model and generated-data paths.

The current default values are starting points, not final conclusions:

| Parameter | Current default | Adjustment purpose |
| --- | ---: | --- |
| `cond_scale` | `3.0` | Controls classifier-free guidance strength during sampling |
| `ddim_eta` | `1.0` | Controls stochasticity in DDIM sampling |
| `clip_denoised` | `1` | Keeps predicted denoised values within the training range |
| `cond_drop_prob` | `0.2` | Controls classifier-free condition dropout during training |
| `use_minus_trend` | `1` | Ablates the frequency U-Net minus-trend block |
| `condition_balanced_sampling` | `1` | Gives each observed condition equal sampling weight |
| `condition_adapter` | `1` | Enables the condition-specific output adapter |
| `discrete_condition_embedding` | `1` | Uses a lookup embedding for the seven known conditions |
| `x0_loss_weight` | `0.1` | Adds a denoised signal-space reconstruction term |
| `zero_channel_loss_weight` | `0.2` | Preserves `vfb3` and `current3` for `2021_61` |

A candidate is accepted using generated-data exact match and per-condition exact match as the main semantic criteria. Micro-F1, macro-F1, discriminator accuracy, Context-FID, cross-correlation, standard-deviation ratio, and zero-rate error are reported alongside them. A lower FID or a closer global variance is not sufficient when a condition classifier fails to recognize the generated condition.

## Generator structure changes

The original `DiffUnet_fre` already used a shared one-dimensional U-Net with frequency blocks and classifier-free condition scale-shift modulation in its residual blocks. The updated structure adds the following path:

```text
4-bit condition label
        ├── continuous condition MLP
        └── seven-condition lookup embedding
                    ↓
          combined condition representation
                    ↓
   U-Net residual blocks with time and condition modulation
                    ↓
          final residual feature map
                    ↓
          condition-specific output adapter
                    ↓
             predicted diffusion output
```

The discrete lookup embedding prevents the seven known multi-hot combinations from being treated as a smoothly interpolated numeric space. The output adapter gives the final denoising representation additional condition-specific capacity while retaining the shared sensor representation in the backbone.

Training also adds an auxiliary denoised `x_start` loss. For the `2021_61` label `[0, 0, 1, 1]`, a dedicated loss compares the predicted fourth-axis channels with the target zero channels. This encodes the physical stopped-axis signature directly in the generator objective.

Condition-balanced sampling is implemented before the diffusion batch reaches the network. It changes the frequency of training examples by condition and does not alter the source values or labels.
