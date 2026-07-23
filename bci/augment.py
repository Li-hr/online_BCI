"""EEG-specific augmentations for contrastive learning."""

from __future__ import annotations

import numpy as np


def eeg_augmentation(
    x: np.ndarray,
    noise_std: float = 0.1,
    scale_range: tuple[float, float] = (0.8, 1.2),
    channel_drop_prob: float = 0.3,
    time_mask_prob: float = 0.3,
    time_mask_ratio: float = 0.1,
) -> np.ndarray:
    """
    Apply stochastic EEG augmentations.

    Args:
        x: array of shape (channels, time)
    """
    x = x.copy()

    # Amplitude scaling
    scale = np.random.uniform(*scale_range)
    x *= scale

    # Gaussian noise
    x += np.random.randn(*x.shape) * noise_std

    # Channel dropout
    if np.random.rand() < channel_drop_prob:
        ch = np.random.randint(x.shape[0])
        x[ch] = 0.0

    # Time masking
    if np.random.rand() < time_mask_prob:
        t_len = x.shape[1]
        mask_len = max(1, int(t_len * time_mask_ratio))
        start = np.random.randint(0, t_len - mask_len + 1)
        x[:, start : start + mask_len] = 0.0

    return x
