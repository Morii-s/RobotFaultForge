"""Channel-wise margin statistics for generated robot windows."""

import numpy as np


def compare_margin_stats(real, generated, zero_tolerance=1e-6):
    """Compare spread, extrema, and exact-zero preservation by channel.

    Standard-deviation ratios exclude constant reference channels because their
    ratio is undefined. Zero-rate preservation is reported separately so a
    stopped axis is treated as a physical signal rather than missing data.
    """
    real = np.asarray(real, dtype=np.float64)
    generated = np.asarray(generated, dtype=np.float64)
    if real.ndim != 3 or generated.ndim != 3 or real.shape[-1] != generated.shape[-1]:
        raise ValueError('real and generated must have shape [N, seq_len, channels]')
    real_flat = real.reshape(-1, real.shape[-1])
    generated_flat = generated.reshape(-1, generated.shape[-1])
    real_std = real_flat.std(axis=0)
    generated_std = generated_flat.std(axis=0)
    varying = real_std > zero_tolerance
    std_ratio = generated_std[varying] / real_std[varying] if np.any(varying) else np.array([])
    real_zero = np.mean(np.abs(real_flat) <= zero_tolerance, axis=0)
    generated_zero = np.mean(np.abs(generated_flat) <= zero_tolerance, axis=0)
    return {
        'std_ratio': float(np.mean(std_ratio)) if len(std_ratio) else float('nan'),
        'std_ratio_by_channel': (generated_std / np.maximum(real_std, zero_tolerance)).tolist(),
        'std_ratio_defined_channels': np.flatnonzero(varying).tolist(),
        'real_min': real_flat.min(axis=0).tolist(),
        'real_max': real_flat.max(axis=0).tolist(),
        'generated_min': generated_flat.min(axis=0).tolist(),
        'generated_max': generated_flat.max(axis=0).tolist(),
        'real_zero_rate': real_zero.tolist(),
        'generated_zero_rate': generated_zero.tolist(),
        'zero_rate_mae': float(np.mean(np.abs(generated_zero - real_zero))),
    }
