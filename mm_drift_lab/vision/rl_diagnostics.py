"""Pure-NumPy GRPO / Dr.GRPO advantage and majority-class reward-hacking diagnostics."""
from __future__ import annotations

from typing import Any

import numpy as np


def inverse_frequency_weights(labels: np.ndarray, classes: int = 6,
                              max_weight: float = 4.0) -> np.ndarray:
    """Compute bounded train-only inverse-frequency class weights summing to `classes`."""
    counts = np.bincount(labels, minlength=classes).astype('float64')
    if np.any(counts <= 0):
        raise ValueError('all_classes_must_be_present_in_train')
    prior = counts / counts.sum()
    raw = np.clip(1.0 / (classes * prior), 0.25, max_weight)
    return (raw * (classes / raw.sum())).astype('float32')


def group_relative_advantages(rewards: np.ndarray, normalize_std: bool = True,
                              eps: float = 1e-8) -> np.ndarray:
    """Compute per-prompt GRPO advantages; set normalize_std=False for Dr.GRPO weighting."""
    value = np.asarray(rewards, dtype='float64')
    if value.ndim != 2 or value.shape[1] < 2:
        raise ValueError('group_rewards_must_be_2d_with_at_least_2_samples')
    centered = value - value.mean(axis=1, keepdims=True)
    if not normalize_std:
        return centered.astype('float32')
    std = value.std(axis=1, keepdims=True)
    return np.where(std > eps, centered / (std + eps), 0.0).astype('float32')


def detect_reward_hacking(trajectory: list[dict[str, Any]], baseline_majority_share: float,
                          baseline_macro_f1: float) -> dict[str, Any]:
    """Flag majority-class collapse relative to the SFT reference policy."""
    if not trajectory:
        raise ValueError('empty_rl_trajectory')
    peak_share = max(row['dev_majority_share'] for row in trajectory)
    final_row = trajectory[-1]
    min_f1 = min(row['dev_macro_f1'] for row in trajectory)
    share_delta = peak_share - baseline_majority_share
    f1_drop = baseline_macro_f1 - final_row['dev_macro_f1']
    return {
        'baseline_majority_share': baseline_majority_share,
        'peak_majority_share': peak_share,
        'final_majority_share': final_row['dev_majority_share'],
        'majority_share_surge_pp': share_delta * 100.0,
        'final_macro_f1_delta_pp': (final_row['dev_macro_f1'] - baseline_macro_f1) * 100.0,
        'worst_macro_f1_drop_pp': (baseline_macro_f1 - min_f1) * 100.0,
        'majority_collapse_observed': bool(share_delta >= 0.05 and f1_drop >= 0.02),
    }
