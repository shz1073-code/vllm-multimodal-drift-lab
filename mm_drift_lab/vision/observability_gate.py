"""Model-free physical pixel observability gate across all 120 frame pairs."""
from __future__ import annotations

from dataclasses import asdict, dataclass
from itertools import combinations
from typing import Any

import numpy as np


@dataclass(frozen=True)
class ObservabilityConfig:
    exact_threshold: float = 0.05
    near_threshold: float = 0.50


@dataclass(frozen=True)
class ObservabilityReport:
    status: str
    bucket: str
    max_pair_mad: float
    end_mad: float
    pairs_checked: int
    all_sample_pixels_identical: bool
    rule_code: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def pixel_statistics(images: list[np.ndarray]) -> dict[str, Any]:
    if len(images) < 2 or any(image.shape != images[0].shape for image in images):
        raise ValueError('gate_requires_equal_shape_frames')
    distances = [
        float(np.abs(first.astype(np.int16) - second.astype(np.int16)).mean())
        for first, second in combinations(images, 2)
    ]
    maximum = max(distances)
    end = float(np.abs(images[0].astype(np.int16) - images[-1].astype(np.int16)).mean())
    return {
        'max_pair_mad': maximum,
        'end_mad': end,
        'all_sample_pixels_identical': maximum == 0.0,
        'pairs_checked': len(distances),
    }


class ObservabilityGate:
    """Flag frozen or near-frozen video clips before expensive VLM inference."""

    def __init__(self, config: ObservabilityConfig = ObservabilityConfig()) -> None:
        self.config = config

    def check(self, images: list[np.ndarray]) -> ObservabilityReport:
        if len(images) != 16 or any(img.dtype != np.uint8 or img.ndim != 2 for img in images):
            raise ValueError('gate_requires_16_raw_grayscale_frames')
        stats = pixel_statistics(images)
        maximum = stats['max_pair_mad']
        if maximum < self.config.exact_threshold:
            bucket = 'exact_frozen'
        elif maximum < self.config.near_threshold:
            bucket = 'near_frozen'
        else:
            bucket = 'observable'
        insufficient = bucket != 'observable'
        return ObservabilityReport(
            status='insufficient_temporal_evidence' if insufficient else 'observable',
            bucket=bucket,
            max_pair_mad=maximum,
            end_mad=stats['end_mad'],
            pairs_checked=stats['pairs_checked'],
            all_sample_pixels_identical=stats['all_sample_pixels_identical'],
            rule_code='TEMPORAL_EVIDENCE_LOW' if insufficient else 'PIXEL_CHANGE_PRESENT',
        )
