# RobotFaultForge dependencies

The repository contains two model modules that share one runtime environment.

## Version matrix

| Component | Package | Version |
| --- | --- | --- |
| Both | Python | 3.10 or 3.11 |
| Both | PyTorch | 2.1.2 |
| Both | torchvision | 0.16.2 |
| Both | NumPy | 1.23.5 |
| Both | pandas | 2.2.3 |
| Both | einops | 0.8.0 |
| Both | matplotlib | 3.8.3 |
| Both | tqdm | 4.66.5 |
| Both | scikit-learn | 1.4.1.post1 |
| Both | SciPy | 1.14.1 |
| Both | joblib | 1.4.2 |
| Both | PyWavelets | 1.8.0 |
| Both | wandb | 0.19.1 |
| Generator | ema-pytorch | 0.7.3 |
| Generator | linear-attention-transformer | 0.19.1 |
| Generator | PyTorch Lightning | 2.2.0.post0 |
| Generator | timm | 1.0.11 |
| Generator | TensorFlow | 2.12.0 |
| Generator | opt-einsum | 3.3.0 |
| Generator | pykeops | 2.2.3 |
| Generator | dm-control | 1.0.24 |
| Generator | auto-mix-prep | 0.2.0 |
| Generator | mkl | 2025.0.0 |
| Generator | extensions | 0.4 |
| Classifier | statsmodels | 0.14.4 |
| Classifier | seaborn | 0.13.2 |

## Install with NVIDIA CUDA

The supported container uses PyTorch 2.1.2 with CUDA 12.1:

```bash
docker build -t robotfaultforge:latest .
```

For a host environment, install the CUDA matching PyTorch 2.1.2 first, then install the pinned packages:

```bash
python -m pip install --index-url https://download.pytorch.org/whl/cu121 \
  torch==2.1.2 torchvision==0.16.2
python -m pip install -r requirements.txt
```

The Docker dependency list is [docker/requirements-runtime.txt](docker/requirements-runtime.txt). It excludes PyTorch because the base image supplies it.

The module-specific lists are [classifier/requirements.txt](classifier/requirements.txt) and [generator/requirements.txt](generator/requirements.txt). The root `requirements.txt` is the pinned combined list for the complete RobotFaultForge pipeline.
