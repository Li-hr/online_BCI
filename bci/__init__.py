"""8-channel EEG multi-class BCI decoding with SimCLR-style contrastive learning."""

from .data import EEGDataset, EEGLabeledDataset, generate_eeg
from .models import EEGClassifier, EEGEncoder, ProjectionHead
from .real_eeg import RealEEGConfig, load_real_eeg, save_processed_npz

__all__ = [
    "generate_eeg",
    "EEGDataset",
    "EEGLabeledDataset",
    "EEGEncoder",
    "ProjectionHead",
    "EEGClassifier",
    "RealEEGConfig",
    "load_real_eeg",
    "save_processed_npz",
]
