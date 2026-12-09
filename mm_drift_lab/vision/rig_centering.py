"""Pure-NumPy unsupervised per-video static-background centering and multi-scale FPN utils."""
from __future__ import annotations

import numpy as np


def video_center_sequence(features: np.ndarray) -> np.ndarray:
    """Strip static camera/rig bias via unsupervised video mean and add bidirectional motion."""
    val = np.asarray(features, dtype='float32')
    if val.ndim != 2 or len(val) == 0:
        raise ValueError('2d_nonempty_sequence_required')
    unit = val / np.maximum(np.linalg.norm(val, axis=1, keepdims=True), 1e-12)
    resid = unit - unit.mean(axis=0, keepdims=True)
    resid = resid / np.maximum(np.linalg.norm(resid, axis=1, keepdims=True), 1e-12)
    if len(unit) == 1:
        diff = np.zeros_like(unit)
    else:
        nxt = np.concatenate([unit[1:], unit[-1:]], axis=0)
        prv = np.concatenate([unit[:1], unit[:-1]], axis=0)
        diff = 0.5 * (nxt - prv)
    return np.concatenate([resid, diff], axis=1).astype('float32')
