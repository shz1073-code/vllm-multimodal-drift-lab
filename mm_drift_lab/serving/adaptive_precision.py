"""Margin routing against a deterministic reference with optional binomial risk control.

Only recheck decisions depend on fast logits. Freeze the policy before evaluation.
Calibration pairs must be iid with future traffic for the confidence statement.
The reference is the safe pass itself, so rechecked items have zero reference flips.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from importlib import resources
import json
import math
from typing import Any

import numpy as np


def _margins(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    if not x.size or x.ndim not in (1, 2) or not np.isfinite(x).all():
        raise ValueError('expected finite nonempty logits or margins')
    if x.ndim == 1:
        if np.any(x < 0):
            raise ValueError('negative margin')
        return x
    if x.shape[1] < 2:
        raise ValueError('at least two classes required')
    top = np.partition(x, -2, axis=1)
    with np.errstate(over='raise'):
        return top[:, -1] - top[:, -2]


def _pairs(fast: np.ndarray, ref: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    fast, ref = np.asarray(fast, dtype=float), np.asarray(ref, dtype=float)
    margins = _margins(fast)
    if fast.shape != ref.shape or not np.isfinite(ref).all():
        raise ValueError('paired shapes and finite values required')
    if fast.ndim == 1:
        if not np.isin(ref, [0, 1]).all():
            raise ValueError('expected binary flip indicators')
        return margins, ref.astype(bool)
    return margins, fast.argmax(1) != ref.argmax(1)


def _log_cdf(n: int, k: int, p: float) -> float:
    if p <= 0 or k == n:
        return 0.
    if p >= 1:
        return -math.inf
    log_p, log_q = math.log(p), math.log1p(-p)
    if k == 0:
        return n * log_q
    i = np.arange(1, k + 1, dtype=float)
    steps = np.log(n + 1 - i) - np.log(i) + log_p - log_q
    return float(n * log_q + np.logaddexp.reduce(np.cumsum(steps), initial=0.))


def _upper(n: int, errors: int, alpha: float) -> float:
    """One-sided Clopper-Pearson upper limit, via binomial CDF inversion."""
    if not errors:
        return -math.expm1(math.log(alpha) / n)
    lo, hi = 0., 1.
    for _ in range(54):
        mid = (lo + hi) / 2
        if _log_cdf(n, errors, mid) > math.log(alpha):
            lo = mid
        else:
            hi = mid
    return hi


def _budget(n: int, rate: float, alpha: float) -> int:
    """Deterministic error rank fixed without inspecting calibration margins."""
    if rate == 1:
        return n
    lo, hi = -1, n
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if _log_cdf(n, mid, rate) <= math.log(alpha):
            lo = mid
        else:
            hi = mid
    return lo


@dataclass(frozen=True)
class AdaptivePrecisionPolicy:
    """Margins <= threshold escalate, -1 routes none, None routes every item."""

    threshold: float | None
    empirical_threshold: float
    ucb_threshold: float | None
    ucb_error_budget: int
    ucb_flip_rate: float
    alpha_conformal: float | None
    max_flip_rate: float
    calibration_size: int
    calibration_escalation_rate: float
    calibration_residual_flips: int
    fast_sec_per_item: float
    safe_sec_per_item: float
    static_sec_per_item: float
    static_flip_rate: float | None
    static_eligible: bool
    recommended_mode: str

    @property
    def esc_crossover(self) -> float:
        return (self.static_sec_per_item - self.fast_sec_per_item) / self.safe_sec_per_item

    def to_dict(self) -> dict[str, Any]:
        cost = self.fast_sec_per_item + self.calibration_escalation_rate * self.safe_sec_per_item
        return {
            **asdict(self), 'esc_crossover': self.esc_crossover,
            'selection': 'empirical' if self.alpha_conformal is None else 'ucb',
            'ucb_requires_all_rechecks': self.ucb_threshold is None,
            'calibration_routed_throughput': 1 / cost,
            'calibration_speedup_vs_static': self.static_sec_per_item / cost,
        }


@dataclass(frozen=True)
class PrecisionRoutingEvaluation:
    n: int
    fast_flips: int
    escalations: int
    escalation_rate: float
    residual_flips: int
    flip_rate: float
    effective_throughput: float
    static_throughput: float
    fast_throughput: float
    speedup_vs_static: float
    esc_crossover: float
    recommended_mode: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def calibrate_margin_threshold(
    fast_logits: np.ndarray, ref_logits: np.ndarray, *, fast_sec_per_item: float,
    safe_sec_per_item: float, static_sec_per_item: float | None = None,
    max_flip_rate: float = 0., alpha_conformal: float | None = None,
    static_logits: np.ndarray | None = None,
) -> AdaptivePrecisionPolicy:
    """Fit on calibration only. Accept logits or 1D margins and flip flags.

    Sort flip margins descending. Escalating through rank k+1 leaves at most k
    errors. Equivalently use score -1 for nonflips. For fixed k the probability
    that the population upper tail exceeds epsilon is at most
    P(Binomial(n, epsilon) <= k), with ties conservative. Select k using only
    n, epsilon and alpha. This avoids post-selection pointwise confidence bounds.

    Without alpha select the empirical policy and report a separate 95% option.
    Static defaults to safe-pass cost. Without static observations only the
    empirical cost comparison assumes static is reference-equivalent. With
    observations split confidence error equally across routed and static arms.
    """
    m, flip = _pairs(fast_logits, ref_logits)
    n = len(m)
    fast, safe = float(fast_sec_per_item), float(safe_sec_per_item)
    static = safe if static_sec_per_item is None else float(static_sec_per_item)
    if not all(math.isfinite(v) and v > 0 for v in (fast, safe, static)):
        raise ValueError('invalid per-item cost')
    alpha = .05 if alpha_conformal is None else float(alpha_conformal)
    if not 0 < alpha < 1 or not 0 <= max_flip_rate <= 1:
        raise ValueError('invalid confidence error or flip budget')
    static_rate = None
    eligible = alpha_conformal is None
    if static_logits is not None:
        alpha /= 2
        if np.ndim(fast_logits) == 1:
            _, flags = _pairs(fast_logits, static_logits)
        else:
            _, flags = _pairs(static_logits, ref_logits)
        static_rate = float(flags.mean())
        risk = static_rate if alpha_conformal is None else _upper(n, int(flags.sum()), alpha)
        eligible = risk <= max_flip_rate
    errors = np.sort(m[flip])[::-1]
    # Use the same comparison as reported residual rates at floating-point ties.
    empirical_k = math.floor(n * max_flip_rate)
    if (empirical_k + 1) / n <= max_flip_rate:
        empirical_k += 1
    elif empirical_k / n > max_flip_rate:
        empirical_k -= 1
    k = _budget(n, max_flip_rate, alpha)
    empirical = float(errors[empirical_k]) if empirical_k < len(errors) else -1.
    ucb = None if k < 0 else (float(errors[k]) if k < len(errors) else -1.)
    bound = 0. if k < 0 else _upper(n, k, alpha)
    threshold = empirical if alpha_conformal is None else ucb
    escalated = np.ones(n, dtype=bool) if threshold is None else m <= threshold
    rate = float(escalated.mean())
    if eligible and static <= fast + rate * safe:
        mode = 'static_fp32_vision_guard'
    elif threshold == -1.:
        mode = 'fast_bf16'
    else:
        mode = 'two_tier_margin_routed'
    return AdaptivePrecisionPolicy(
        threshold, empirical, ucb, k, bound, alpha_conformal, max_flip_rate, n, rate,
        int((flip & ~escalated).sum()), fast, safe, static, static_rate, eligible, mode,
    )


class MarginAdaptivePrecisionRouter:
    """Evaluate a frozen two-tier rule even if calibration favors static execution."""

    def __init__(self, policy: AdaptivePrecisionPolicy) -> None:
        self.policy = policy

    def route(self, fast_logits: np.ndarray) -> np.ndarray:
        """Boolean escalation mask, using no reference information."""
        m = _margins(fast_logits)
        t = self.policy.threshold
        return np.ones(len(m), dtype=bool) if t is None else m <= t

    def evaluate(
        self, fast_logits: np.ndarray, ref_logits: np.ndarray,
    ) -> PrecisionRoutingEvaluation:
        """Report held-out risk and additive cost without reselecting a mode."""
        m, flip = _pairs(fast_logits, ref_logits)
        mask = self.route(m)
        n, r = len(m), float(mask.mean())
        left = int((flip & ~mask).sum())
        p = self.policy
        cost = p.fast_sec_per_item + r * p.safe_sec_per_item
        return PrecisionRoutingEvaluation(
            n, int(flip.sum()), int(mask.sum()), r, left, left / n, 1 / cost,
            1 / p.static_sec_per_item, 1 / p.fast_sec_per_item, p.static_sec_per_item / cost,
            p.esc_crossover, p.recommended_mode,
        )


def adaptive_precision_demo() -> dict[str, Any]:
    """Replay archived V9 geometry. Aggregate cell timings are cost inputs only."""
    path = resources.files('mm_drift_lab').joinpath('configs/precision/v9_margins.json')
    data = json.loads(path.read_text(encoding='utf-8'))
    m = np.array(data['margins'])
    f = np.array(data['flips'])
    s = data['seconds']
    split = len(m) // 2
    policy = calibrate_margin_threshold(
        m[:split], f[:split], fast_sec_per_item=s['bf16_b4'] / len(m),
        safe_sec_per_item=s['fp32_b1'] / len(m), static_sec_per_item=s['guarded_b4'] / len(m),
        static_logits=np.array(data['static_flips'][:split]),
    )
    result = MarginAdaptivePrecisionRouter(policy).evaluate(m[split:], f[split:])
    return {
        'source': data['source'], 'split': 'first half calibration, second half evaluation',
        'cost_model': 'V9 full-run average timings, additive recheck, no new GPU measurement',
        'confidence': 'Empirical only. Zero risk UCB requires unconditional reference recheck.',
        'calibration': policy.to_dict(), 'held_out': result.to_dict(),
        'all_fast_flips': int(f.sum()), 'all_static_flips': sum(data['static_flips']),
    }
