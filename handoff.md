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
- an automatically detected constant-channel loss for each robot condition
- an optional axis-grouped input stem for paired `vfb_i`/`current_i` channels

The existing `DATASET_FILE` interface remains the independent-model baseline. Each CSV can be trained and sampled separately so that the project can compare three settings:

1. the original seven-condition joint model
2. the improved shared model with condition-specific modules
3. one generator trained independently for each CSV

## Evaluation decision

Model selection will use condition-aware downstream metrics. Overall FID or channel variance alone is insufficient. The comparison should report generated-data exact match, micro-F1, macro-F1, per-condition exact match, discriminator accuracy, standard deviation ratios, and zero-rate preservation. The `2021_61` fourth-axis zero channels require a dedicated zero-rate check.

The classifier remains trained on original CSV windows. Generated data is evaluated after the classifier checkpoint is fixed. RUL metrics remain disabled for the robot dataset.

## Recent experiment findings

The reported `2021_61` run produced zero exact-match accuracy. The real data has
zero-valued `vfb3` and `current3` channels, while the generated channels had a
zero rate near 4%, standard deviation near 0.012, and nonzero extrema around
0.12 to 0.15. Replacing those generated channels with real zeros raised
exact-match to 0.9994 and micro-F1 to 0.9998. This is a diagnostic showing that
the two channels dominate the classifier failure. The manually altered output
is not an accepted generator result.

The reported zero-channel auxiliary loss fell from about 10.4 at epoch 1 to
0.0617 at epoch 50, while the sampled channel spread remained essentially
unchanged. Source review found a condition-path mismatch. Training calculated
that auxiliary loss from a model pass that randomly drops the condition, and
the classifier-free guidance conditional branch also used the training dropout
probability during sampling. The conditional branch could therefore lose its
fault label at inference.

The current working changes address that mismatch. Guidance inference disables
dropout for the conditional prediction and uses dropout one for the
unconditional prediction. Constant channels are detected separately for every
condition from the training windows. Their auxiliary `x_start` loss uses an
additional conditional forward pass with dropout disabled. Generated samples
are not overwritten after sampling. These changes require retraining to assess
their effect on generator quality.

The reported overall exact-match change from 0.6121 to 0.6177 was small, and
`2021_59` fell from 0.6214 to 0.5745. These results came from runs before the
condition-path fix and do not justify increasing U-Net depth yet. The reported
`eta=0` result also does not rule out initial sampling noise because DDIM still
starts from a Gaussian latent when eta is zero.

A prior sampling sweep found `cond_scale=2` gave the best reported result. This
was measured before fixing inference-time condition dropout. The generator and
pipeline defaults are now set to 2.0, with a small resweep planned to verify
the ranking on the corrected inference path.

For `2021_61`, exact-match was 0.0 in all three reported settings. Context-FID
was 0.652 for baseline, 0.699 for improved shared, and 0.629 for per-file.
Zero-rate MAE was 0.1690 for both joint settings and 0.1620 for per-file. The
overall discriminator run reported fake accuracy 0.545 and real accuracy
0.700. Its score should be treated cautiously because the discriminator was
undertrained; per-condition scores of 0.42 to 0.50 indicated that real and
generated windows remained readily distinguishable.

The experiment notes raised a per-file scaler mismatch. In the current source,
the generator inverse-transforms samples to sensor units before writing NPZ,
and the classifier applies its own training-split standardization to external
samples. The mismatch claim remains unverified for older NPZ artifacts until
their producing code and evaluation arguments are traced.

## Data-order assumption

The CSV files do not contain explicit timestamps. The loader treats row order as the local sampling order and never creates windows across CSV files or split boundaries. A row-shuffle ablation should be used before drawing conclusions from temporal metrics. If shuffling rows leaves results unchanged, the data should be treated as independent observations and the temporal generator and discriminator should be reconsidered.

## Runtime and compatibility

The supported GPU environment is a host installation with PyTorch 2.1.2 and the
matching CUDA 12.1 wheel. The Apple Silicon PyTorch installation was used for
local MPS smoke tests. Old generator checkpoints load with new condition modules
disabled when their weights are absent.

## Parameter adjustment logic

The classifier checkpoint is fixed during generator tuning. Generated windows are evaluated with the same classifier after every generator run so that changes in generated quality are comparable.

The next experiments follow this order:

1. Reuse the existing `2021_61` checkpoint with the corrected inference path. Fix the random seed and compare `cond_scale` values `1`, `1.5`, `2`, and `2.5`, using 2 as the prior best. Record zero rate, absolute standard deviation, extrema, and generated-data classifier metrics per condition.
2. Retrain `2021_61` with the conditional constant-channel auxiliary loss. Match the logged run's training settings and compare against its unmodified generated output.
3. Retrain the seven-condition joint model with the same change. Compare per-condition metrics with the fixed classifier and repeat the selected runs across five seeds.
4. Trace the scaler and arguments used to create each per-file NPZ before using the older per-file results to rule on shared-model interference.
5. After these comparisons, evaluate EMA weights and validation-based checkpoint selection. Then test the row-order shuffle ablation before considering deeper U-Net or additional attention modules.

An optional architecture ablation is now available through
`--use_axis_grouped_stem 1` or `USE_AXIS_GROUPED_STEM=1`. It reshapes the
12-channel input into six `(vfb_i, current_i)` axis pairs, applies a shared
temporal encoder per pair, mixes the six axes with attention at each time step,
and adds the result to the existing U-Net input stem. The switch defaults off.
The sampler rejects a checkpoint if the selected switch does not match the
checkpoint architecture. Run the baseline and grouped-stem variants with the
same seed, data split, CFG scale, and training settings.

The classifier also has an optional paired-axis feature path through
`--use_axis_grouped_features 1` or `USE_AXIS_GROUPED_FEATURES=1`. It combines
the learned features for each `vfb_i`/`current_i` pair, then applies attention
across the six axes before classification. This supplements the existing
channel-wise FreqMixer features. It is disabled by default and uses a separate
checkpoint setting when enabled. Compare both settings on identical splits and
hyperparameters before adopting the new path.

The current checkout does not contain the robot checkpoint from the reported
experiment. The inference-only comparison in step 1 depends on restoring that
artifact from the experiment output; the retraining steps use the normal
generator scripts and produce new checkpoints.

The current default values are starting points, not final conclusions:

| Parameter | Current default | Adjustment purpose |
| --- | ---: | --- |
| `cond_scale` | `2.0` | Prior sweep found the best result at 2.0. Recheck after fixing inference dropout |
| `ddim_eta` | `1.0` | Controls stochasticity in DDIM sampling |
| `clip_denoised` | `1` | Keeps predicted denoised values within the training range |
| `cond_drop_prob` | `0.2` | Controls classifier-free condition dropout during training |
| `use_minus_trend` | `1` | Ablates the frequency U-Net minus-trend block |
| `condition_balanced_sampling` | `1` | Gives each observed condition equal sampling weight |
| `condition_adapter` | `1` | Enables the condition-specific output adapter |
| `discrete_condition_embedding` | `1` | Uses a lookup embedding for the seven known conditions |
| `use_axis_grouped_stem` | `0` | Adds paired sensor-axis encoding and cross-axis attention |
| `x0_loss_weight` | `0.1` | Adds a denoised signal-space reconstruction term |
| `zero_channel_loss_weight` | `0.2` | Weights the conditional `x_start` loss on condition-specific constant channels |

The current 15% validation split is not consumed by generator training or
checkpoint selection. Training currently saves the checkpoint with the lowest
training loss. Validation-based selection is listed as a follow-up before using
training loss as evidence of generation quality.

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

Training also adds an auxiliary denoised `x_start` loss. A condition-specific
constant-channel loss is detected from the training windows and compares the
conditional prediction with the actual training values on those channels. For
`2021_61`, this covers the stopped-axis channels. It does not replace generated
values with constants during sampling.

Classifier-free guidance evaluates the conditional branch with condition
dropout disabled and the unconditional branch with dropout set to one. The
constant-channel auxiliary loss uses a separate conditioned forward pass,
so its supervision cannot be assigned to the unconditional branch when the
main diffusion training pass randomly drops the condition. Channels that vary
within a condition receive the ordinary diffusion and `x_start` objectives.

Condition-balanced sampling is implemented before the diffusion batch reaches the network. It changes the frequency of training examples by condition and does not alter the source values or labels.
