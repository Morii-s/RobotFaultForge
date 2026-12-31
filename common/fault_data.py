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

_LABEL_TO_CONDITION = {
    tuple(int(value) for value in label): name
    for name, label in FAULT_LABELS.items()
}


def condition_names(labels):
    """Return source-file condition names for a batch of four-bit labels."""
    labels = np.asarray(labels)
    if labels.ndim == 1:
        labels = labels[None, :]
    names = []
    for label in labels:
        key = tuple(int(round(value)) for value in label)
        names.append(_LABEL_TO_CONDITION.get(key, 'unknown_' + ''.join(map(str, key))))
    return np.asarray(names, dtype=object)


def group_by_condition(values, labels):
    """Group windows by their file-derived fault condition.

    The returned mapping preserves the order in ``FAULT_LABELS`` and contains
    only conditions present in ``labels``.
    """
    values = np.asarray(values)
    labels = np.asarray(labels)
    if len(values) != len(labels):
        raise ValueError('values and labels must contain the same number of samples')
    names = condition_names(labels)
    groups = OrderedDict()
    for name in FAULT_LABELS:
        mask = names == name
        if np.any(mask):
            groups[name] = values[mask]
    unknown = [name for name in np.unique(names) if name not in groups]
    for name in unknown:
        groups[name] = values[names == name]
    return groups


def detect_constant_condition_channels(values, labels, tolerance=1e-6):
    """Detect channels constant across training windows within each condition."""
    values = np.asarray(values, dtype=np.float32)
    labels = np.asarray(labels, dtype=np.float32)
    if values.ndim != 3:
        raise ValueError('values must have shape [N, seq_len, channels]')
    if labels.ndim != 2 or len(values) != len(labels):
        raise ValueError('labels must have shape [N, condition_dim] and match values')

    condition_labels = []
    channel_masks = []
    for condition in np.unique(labels, axis=0):
        rows = np.isclose(labels, condition).all(axis=1)
        condition_values = values[rows].reshape(-1, values.shape[-1])
        constant_channels = (
            condition_values.max(axis=0) - condition_values.min(axis=0)
        ) <= tolerance
        if np.any(constant_channels):
            condition_labels.append(condition)
            channel_masks.append(constant_channels)

    if not condition_labels:
        return None
    return {
        'labels': np.asarray(condition_labels, dtype=np.float32),
        'mask': np.asarray(channel_masks, dtype=bool),
    }


def _split_bounds(length, flag, train_ratio, val_ratio):
    if flag == 'train':
        return 0, int(length * train_ratio)
    if flag == 'val':
        return int(length * train_ratio), int(length * (train_ratio + val_ratio))
    if flag == 'test':
        return int(length * (train_ratio + val_ratio)), length
    raise ValueError('flag must be train, val, or test')


def _read_files(root_path, dataset_file=None):
    if dataset_file is not None and dataset_file not in FAULT_LABELS:
        raise ValueError(
            'dataset_file must be one of: {}'.format(', '.join(FAULT_LABELS))
        )
    values = OrderedDict()
    for name in FAULT_LABELS:
        if dataset_file is not None and name != dataset_file:
            continue
        path = os.path.join(root_path, name)
        if os.path.isfile(path):
            values[name] = pd.read_csv(path).to_numpy(dtype=np.float32)
    if not values:
        raise ValueError('no robot fault CSV files found under {}'.format(root_path))
    return values


def fit_scaler(root_path, train_ratio=0.7, dataset_file=None):
    """Fit a per-channel min-max scaler on the training portion only."""
    files = _read_files(root_path, dataset_file=dataset_file)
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
                       train_ratio=0.7, val_ratio=0.15, scale='minmax',
                       dataset_file=None):
    """Load robot windows and file-derived multi-label conditions.

    Returns windows shaped [N, seq_len, 12], labels shaped [N, 4], and the
    training-only scaler used for this split.
    """
    files = _read_files(root_path, dataset_file=dataset_file)
    scaler = fit_scaler(
        root_path,
        train_ratio=train_ratio,
        dataset_file=dataset_file,
    )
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
