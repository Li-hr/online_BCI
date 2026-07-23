"""Simulated motor-imagery EEG data and PyTorch datasets."""

from __future__ import annotations

import numpy as np
import torch
from torch.utils.data import Dataset

from .augment import eeg_augmentation


# Class cue templates for MI-style simulation.
# Each entry: (base_freq_hz, freq_jitter, spatial_gain_fn)
# spatial_gain_fn(ch, n_channels) -> multiplicative bias ≥ 1
_CLASS_CUES = {
    2: {
        0: (10.0, 0.5, lambda ch, n: 1.15 if ch < n // 2 else 1.0),  # mu, left bias
        1: (20.0, 1.0, lambda ch, n: 1.15 if ch >= n // 2 else 1.0),  # beta, right bias
    },
    3: {
        # Left-hand MI: mu, contralateral (right-hemisphere) emphasis
        0: (10.0, 0.5, lambda ch, n: 1.25 if ch >= n // 2 else 1.0),
        # Right-hand MI: mu, contralateral (left-hemisphere) emphasis
        1: (10.0, 0.5, lambda ch, n: 1.25 if ch < n // 2 else 1.0),
        # Feet / idle: beta + mid-central emphasis
        2: (
            20.0,
            1.0,
            lambda ch, n: 1.25 if (n // 4) <= ch < (3 * n // 4) else 1.0,
        ),
    },
}


def generate_eeg(
    n_trials: int = 1000,
    channels: int = 8,
    fs: int = 256,
    duration: float = 2.0,
    n_classes: int = 2,
    seed: int | None = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Simulate multi-channel MI EEG with rhythm / spatial class cues.

    n_classes=2:
        0: mu-dominant (≈10 Hz), left-hemisphere bias
        1: beta-dominant (≈20 Hz), right-hemisphere bias

    n_classes=3 (classic MI triad):
        0: left-hand  — mu (≈10 Hz), right-hemisphere bias
        1: right-hand — mu (≈10 Hz), left-hemisphere bias
        2: feet/idle  — beta (≈20 Hz), central-channel bias

    Returns:
        X: (n_trials, channels, n_samples)
        y: (n_trials,)
    """
    if n_classes not in _CLASS_CUES:
        raise ValueError(f"n_classes must be one of {sorted(_CLASS_CUES)}, got {n_classes}")

    cues = _CLASS_CUES[n_classes]
    rng = np.random.default_rng(seed)
    t = np.arange(0, duration, 1.0 / fs)
    n_samples = len(t)

    X = np.zeros((n_trials, channels, n_samples), dtype=np.float32)
    y = np.zeros(n_trials, dtype=np.int64)

    for i in range(n_trials):
        label = int(rng.integers(0, n_classes))
        y[i] = label
        base_freq, freq_jitter, spatial_gain = cues[label]

        for ch in range(channels):
            signal = rng.standard_normal(n_samples) * 0.5
            freq = base_freq + rng.normal(0.0, freq_jitter)
            amp = 2.0 * (0.8 + 0.4 * rng.random())
            phase = rng.uniform(0, 2 * np.pi)
            signal += amp * np.sin(2 * np.pi * freq * t + phase)
            signal *= spatial_gain(ch, channels)
            X[i, ch] = signal.astype(np.float32)

    return X, y


class EEGDataset(Dataset):
    """Returns two augmented views + label for contrastive / supervised training."""

    def __init__(
        self,
        X: np.ndarray,
        y: np.ndarray,
        augment: bool = True,
    ):
        self.X = X.astype(np.float32)
        self.y = y.astype(np.int64)
        self.augment = augment

    def __len__(self) -> int:
        return len(self.X)

    def __getitem__(self, index: int):
        x = self.X[index]
        label = torch.tensor(self.y[index], dtype=torch.long)

        if self.augment:
            x1 = eeg_augmentation(x)
            x2 = eeg_augmentation(x)
        else:
            x1 = x.copy()
            x2 = x.copy()

        return (
            torch.from_numpy(x1).float(),
            torch.from_numpy(x2).float(),
            label,
        )


class EEGLabeledDataset(Dataset):
    """Single-view labeled dataset for evaluation / fine-tuning."""

    def __init__(self, X: np.ndarray, y: np.ndarray, augment: bool = False):
        self.X = X.astype(np.float32)
        self.y = y.astype(np.int64)
        self.augment = augment

    def __len__(self) -> int:
        return len(self.X)

    def __getitem__(self, index: int):
        x = self.X[index]
        if self.augment:
            x = eeg_augmentation(x)
        return torch.from_numpy(x.copy()).float(), torch.tensor(
            self.y[index], dtype=torch.long
        )
