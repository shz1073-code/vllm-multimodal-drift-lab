"""Lightweight temporal heads on frozen VLM vision features (lazy PyTorch import).

- H1-MLP-Diff: LayerNorm + MLP over TemporalDiffPool features (0.74 GiB peak VRAM).
- H2-Temporal-1DConv: Depthwise-separable 1D conv over [f_t, f_t - f_{t-1}] + attention pool.
- H3-Tiny-Transformer: 2-layer pre-norm Transformer encoder with learned CLS + positional tokens.
"""
from __future__ import annotations

from typing import Any

HEADS = ('H1-MLP-Diff', 'H2-Temporal-1DConv', 'H3-Tiny-Transformer')


def build_temporal_head(head: str, dimension: int, frames: int, num_classes: int = 6) -> Any:
    import torch
    from torch import nn

    if head == 'H1-MLP-Diff':
        return nn.Sequential(
            nn.LayerNorm(dimension),
            nn.Linear(dimension, 128),
            nn.GELU(),
            nn.Dropout(0.3),
            nn.Linear(128, num_classes),
        )

    if head == 'H2-Temporal-1DConv':
        class TemporalConv(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.projection = nn.Conv1d(dimension * 2, 128, 1)
                self.local = nn.Sequential(
                    nn.Conv1d(128, 128, 3, padding=1, groups=128),
                    nn.Conv1d(128, 128, 1),
                    nn.GELU(),
                    nn.Dropout(0.1),
                    nn.Conv1d(128, 128, 3, padding=1),
                    nn.GELU(),
                )
                self.attention = nn.Linear(128, 1)
                self.classifier = nn.Linear(128, num_classes)

            def forward(self, value: Any) -> Any:
                diff = torch.cat([torch.zeros_like(value[:, :1]), value[:, 1:] - value[:, :-1]], 1)
                channels = torch.cat([value, diff], -1).transpose(1, 2)
                encoded = self.local(self.projection(channels)).transpose(1, 2)
                weights = self.attention(encoded).softmax(dim=1)
                return self.classifier((encoded * weights).sum(dim=1))

        return TemporalConv()

    if head == 'H3-Tiny-Transformer':
        class TinyTransformer(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.projection = nn.Linear(dimension, 192)
                self.cls = nn.Parameter(torch.zeros(1, 1, 192))
                self.position = nn.Parameter(torch.randn(1, frames + 1, 192) * 0.02)
                layer = nn.TransformerEncoderLayer(
                    192, 4, 384, dropout=0.1, activation='gelu',
                    batch_first=True, norm_first=True,
                )
                self.encoder = nn.TransformerEncoder(layer, 2, enable_nested_tensor=False)
                self.classifier = nn.Sequential(nn.LayerNorm(192), nn.Linear(192, num_classes))

            def forward(self, value: Any) -> Any:
                encoded = self.projection(value)
                encoded = torch.cat([self.cls.expand(len(value), -1, -1), encoded], 1)
                encoded = self.encoder(encoded + self.position)
                return self.classifier(encoded[:, 0])

        return TinyTransformer()

    raise ValueError(f'unknown_temporal_head:{head}')
