"""Frozen-vision temporal feature pooling, sliding-window proposals, and Soft-NMS."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass(frozen=True)
class LocalizationConfig:
    step: int = 8
    window_cells: int = 8
    hop_cells: int = 1
    threshold: float = 0.4
    smoothing: int = 3
    merge_gap: int = 0
    soft_nms_sigma: float = 0.5

    def __post_init__(self) -> None:
        if self.step < 1 or self.window_cells != 8 or self.hop_cells < 1:
            raise ValueError('invalid_frozen_head_sampling')
        if not 0 < self.threshold < 1 or self.smoothing < 1 or self.merge_gap < 0:
            raise ValueError('invalid_localization_parameters')
        if self.soft_nms_sigma <= 0:
            raise ValueError('invalid_soft_nms_sigma')


def temporal_iou(left: dict[str, Any], right: dict[str, Any]) -> float:
    overlap = max(0, min(left['stop'], right['stop']) - max(left['start'], right['start']) + 1)
    union = max(left['stop'], right['stop']) - min(left['start'], right['start']) + 1
    return overlap / union


def temporal_diff_pool(features: np.ndarray) -> np.ndarray:
    """Pool an (8, D) sequence of frozen vision embeddings into a 5D temporal signature."""
    if features.ndim != 2 or features.shape[0] < 2 or not np.isfinite(features).all():
        raise ValueError('finite_2d_sequence_required')
    value = features.astype('float32')
    value /= np.maximum(np.linalg.norm(value, axis=1, keepdims=True), 1e-12)
    changes = np.diff(value, axis=0)
    return np.concatenate([
        value.mean(0),
        value.std(0),
        value[-1] - value[0],
        np.abs(changes).mean(0),
        changes.mean(0),
    ])


def soft_nms(proposals: list[dict[str, Any]], sigma: float) -> list[dict[str, Any]]:
    pending = [dict(row) for row in proposals]
    selected = []
    while pending:
        best = max(range(len(pending)), key=lambda idx: pending[idx]['score'])
        current = pending.pop(best)
        selected.append(current)
        for row in pending:
            if row['label'] == current['label']:
                row['score'] *= float(np.exp(-temporal_iou(row, current) ** 2 / sigma))
        pending = [row for row in pending if row['score'] >= 0.001]
    return selected


def decode_proposals(
    video: str,
    centers: np.ndarray,
    probabilities: np.ndarray,
    bounds: tuple[int, int],
    config: LocalizationConfig,
    observable: np.ndarray | None = None,
    smooth: bool = True,
) -> list[dict[str, Any]]:
    """Decode sliding-window probabilities into inclusive source-frame intervals."""
    num_classes = probabilities.shape[1] - 1
    if probabilities.ndim != 2 or len(centers) == 0 or len(centers) != len(probabilities):
        raise ValueError('aligned_probabilities_required')
    scores = probabilities.copy()
    if smooth and config.smoothing > 1:
        radius = config.smoothing // 2
        scores = np.stack([
            scores[max(0, i - radius):i + radius + 1].mean(0) for i in range(len(scores))
        ])
    if smooth and observable is not None:
        scores[~observable, :num_classes] = 0
    result = []
    half_window = config.step * config.window_cells / 2
    for label in range(num_classes):
        active = (scores[:, label] >= config.threshold) & (scores.argmax(1) == label)
        indices = np.flatnonzero(active)
        groups = np.split(indices, np.where(np.diff(indices) > config.merge_gap + 1)[0] + 1)
        for group in groups:
            if not len(group):
                continue
            result.append({
                'video_id': video,
                'label': label,
                'start': max(bounds[0], int(centers[group[0]] - half_window)),
                'stop': min(bounds[1], int(centers[group[-1]] + half_window)),
                'score': float(scores[group, label].max()),
            })
    return soft_nms(result, config.soft_nms_sigma) if smooth else result
