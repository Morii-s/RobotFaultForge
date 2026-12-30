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

The CUDA training environment remains the Docker configuration with PyTorch 2.1.2 and CUDA 12.1. The Apple Silicon PyTorch installation was used only for local MPS smoke tests. Old generator checkpoints load with new condition modules disabled when their weights are absent.
