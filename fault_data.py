"""Shared robot fault CSV windowing and label utilities."""

import os
from collections import OrderedDict

import numpy as np
import pandas as pd


FAULT_LABELS = OrderedDict([
    ('normal.csv', [0.0, 0.0, 0.0, 0.0]),
    ('fault1.csv', [0.0, 0.0, 1.0, 0.0]),
    ('fault2.csv', [0.0, 1.0, 0.0, 0.0]),
    ('fault3.csv', [0.0, 0.0, 0.0, 1.0]),
    ('2021_59.csv', [1.0, 1.0, 0.0, 0.0]),
    ('2021_60.csv', [1.0, 0.0, 1.0, 0.0]),
    ('2021_61.csv', [0.0, 0.0, 1.0, 1.0]),
])


def _split_bounds(length, flag, train_ratio, val_ratio):
    if flag == 'train':
        return 0, int(length * train_ratio)
    if flag == 'val':
        return int(length * train_ratio), int(length * (train_ratio + val_ratio))
    if flag == 'test':
        return int(length * (train_ratio + val_ratio)), length
    raise ValueError('flag must be train, val, or test')


def _read_files(root_path):
    values = OrderedDict()
    for name in FAULT_LABELS:
        path = os.path.join(root_path, name)
        if os.path.isfile(path):
            values[name] = pd.read_csv(path).to_numpy(dtype=np.float32)
    if not values:
        raise ValueError('no robot fault CSV files found under {}'.format(root_path))
    return values


def fit_scaler(root_path, train_ratio=0.7):
    """Fit a per-channel min-max scaler on the training portion only."""
    files = _read_files(root_path)
    train_values = [values[:int(len(values) * train_ratio)] for values in files.values()]
    train_values = np.concatenate(train_values, axis=0)
    minimum = train_values.min(axis=0).astype(np.float32)
    maximum = train_values.max(axis=0).astype(np.float32)
    scale = maximum - minimum
    scale[scale < 1e-6] = 1.0
    return {'min': minimum, 'max': maximum, 'scale': scale}


def scale_values(values, scaler):
    return (values - scaler['min']) / scaler['scale']


def inverse_scale_values(values, scaler):
    return values * scaler['scale'] + scaler['min']


def load_generated_windows(path, seq_len=48, channels=12):
    """Load and validate generated windows saved by the diffusion model."""
    if not os.path.isfile(path):
        raise FileNotFoundError('generated data file not found: {}'.format(path))

    with np.load(path) as generated:
        if 'data' not in generated or 'label' not in generated:
            raise ValueError('generated data must contain data and label arrays')

        values = np.asarray(generated['data'], dtype=np.float32)
        labels = np.asarray(generated['label'], dtype=np.float32)
    if values.ndim != 3 or values.shape[1:] != (seq_len, channels):
        raise ValueError(
            'generated data must have shape [N, {}, {}], got {}'.format(
                seq_len, channels, values.shape
            )
        )
    if labels.ndim != 2 or labels.shape != (len(values), 4):
        raise ValueError(
            'generated labels must have shape [N, 4], got {}'.format(labels.shape)
        )
    return values, labels


def load_fault_windows(root_path, seq_len=48, stride=16, flag='train',
                       train_ratio=0.7, val_ratio=0.15, scale='minmax'):
    """Load robot windows and file-derived multi-label conditions.

    Returns windows shaped [N, seq_len, 12], labels shaped [N, 4], and the
    training-only scaler used for this split.
    """
    files = _read_files(root_path)
    scaler = fit_scaler(root_path, train_ratio=train_ratio)
    windows = []
    labels = []

    for name, values in files.items():
        start, end = _split_bounds(len(values), flag, train_ratio, val_ratio)
        segment = values[start:end]
        if scale == 'minmax':
            segment = scale_values(segment, scaler)
        elif scale != 'raw':
            raise ValueError("scale must be 'minmax' or 'raw'")
        if len(segment) < seq_len:
            continue
        starts = range(0, len(segment) - seq_len + 1, max(1, int(stride)))
        file_windows = np.stack([segment[i:i + seq_len] for i in starts])
        file_labels = np.repeat(
            np.asarray(FAULT_LABELS[name], dtype=np.float32)[None, :],
            len(file_windows),
            axis=0,
        )
        windows.append(file_windows)
        labels.append(file_labels)

    if not windows:
        raise ValueError('no windows could be created for {}'.format(flag))
    return (
        np.concatenate(windows, axis=0).astype(np.float32),
        np.concatenate(labels, axis=0).astype(np.float32),
        scaler,
    )
