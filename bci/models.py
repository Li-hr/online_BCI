"""EEGNet-style encoder, projection head, and classifier."""

from __future__ import annotations

import torch
import torch.nn as nn


class EEGEncoder(nn.Module):
    """
    Compact EEGNet-inspired 1D CNN for small-channel EEG.

    Input:  (B, C, T)
    Output: (B, embed_dim)
    """

    def __init__(
        self,
        channels: int = 8,
        embed_dim: int = 64,
        temporal_filters: int = 32,
    ):
        super().__init__()

        self.temporal = nn.Sequential(
            nn.Conv1d(
                channels,
                temporal_filters,
                kernel_size=25,
                padding=12,
                bias=False,
            ),
            nn.BatchNorm1d(temporal_filters),
            nn.ELU(),
            nn.Dropout(0.25),
        )

        # Depthwise-ish spatial / channel mixing
        self.spatial = nn.Sequential(
            nn.Conv1d(
                temporal_filters,
                embed_dim,
                kernel_size=8,
                groups=min(8, temporal_filters),
                bias=False,
            ),
            nn.BatchNorm1d(embed_dim),
            nn.ELU(),
            nn.Dropout(0.25),
            nn.AdaptiveAvgPool1d(1),
        )

        self.embed_dim = embed_dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, C, T]
        z = self.temporal(x)
        z = self.spatial(z)
        return z.squeeze(-1)  # [B, embed_dim]


class ProjectionHead(nn.Module):
    """MLP projection head used only during contrastive pretraining."""

    def __init__(self, in_dim: int = 64, hidden_dim: int = 128, out_dim: int = 64):
        super().__init__()
        self.fc = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, out_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc(x)


class EEGClassifier(nn.Module):
    """Encoder + linear head for binary (or multiclass) decoding."""

    def __init__(self, encoder: EEGEncoder, n_classes: int = 2, freeze_encoder: bool = True):
        super().__init__()
        self.encoder = encoder
        self.fc = nn.Linear(encoder.embed_dim, n_classes)

        if freeze_encoder:
            for p in self.encoder.parameters():
                p.requires_grad = False

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = self.encoder(x)
        return self.fc(z)

    def unfreeze_encoder(self) -> None:
        for p in self.encoder.parameters():
            p.requires_grad = True
