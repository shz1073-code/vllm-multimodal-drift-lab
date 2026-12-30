"""Confidence-bounded serving stability router and stability-goodput Pareto frontier.

Selects argmax LCB(Goodput) subject to UCB(Drift) <= max_drift, P95 TTFT/TPOT SLA bounds,
VRAM limits, deployment scope ('request' vs 'worker'), and verified audit provenance.
Abstains cleanly with exact per-policy violation reasons whenever no policy is demonstrably safe.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
import math
from typing import Any, Sequence

VALID_SCOPES: frozenset[str] = frozenset({'request', 'worker'})


def _check_nonneg_finite(val: float, name: str) -> float:
    x = float(val)
    if not math.isfinite(x) or x < 0.0:
        raise ValueError(f'{name}_must_be_finite_nonnegative:{val}')
    return x


@dataclass(frozen=True)
class ServingPolicyProfile:
    """Verified confidence-bounded performance and drift profile for one serving configuration."""

    policy_id: str
    deployment_scope: str  # 'request' | 'worker'
    goodput_lcb: float
    drift_ucb: float
    ttft_p95_ms: float
    tpot_p95_ms: float
    peak_vram_gib: float
    verified: bool = False
    notes: str = ''
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.policy_id:
            raise ValueError('empty_policy_id')
        if self.deployment_scope not in VALID_SCOPES:
            raise ValueError(f'invalid_deployment_scope:{self.deployment_scope}')
        _check_nonneg_finite(self.goodput_lcb, 'goodput_lcb')
        if not math.isfinite(self.drift_ucb) or not (0.0 <= self.drift_ucb <= 1.0):
            raise ValueError(f'drift_ucb_must_lie_in_0_1:{self.drift_ucb}')
        _check_nonneg_finite(self.ttft_p95_ms, 'ttft_p95_ms')
        _check_nonneg_finite(self.tpot_p95_ms, 'tpot_p95_ms')
        _check_nonneg_finite(self.peak_vram_gib, 'peak_vram_gib')

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ServingPolicyProfile:
        return cls(
            policy_id=str(data['policy_id']),
            deployment_scope=str(data['deployment_scope']),
            goodput_lcb=float(data['goodput_lcb']),
            drift_ucb=float(data['drift_ucb']),
            ttft_p95_ms=float(data['ttft_p95_ms']),
            tpot_p95_ms=float(data['tpot_p95_ms']),
            peak_vram_gib=float(data['peak_vram_gib']),
            verified=bool(data.get('verified', False)),
            notes=str(data.get('notes', '')),
            metadata=dict(data.get('metadata', {})),
        )


@dataclass(frozen=True)
class StabilityConstraint:
    """Hard SLA, drift-UCB, VRAM, and deployment-scope feasibility bounds."""

    max_drift: float
    max_ttft_p95_ms: float | None = None
    max_tpot_p95_ms: float | None = None
    max_vram_gib: float | None = None
    allowed_scopes: tuple[str, ...] = ('request', 'worker')

    def __post_init__(self) -> None:
        if not math.isfinite(self.max_drift) or not (0.0 <= self.max_drift <= 1.0):
            raise ValueError(f'max_drift_must_lie_in_0_1:{self.max_drift}')
        if self.max_ttft_p95_ms is not None:
            _check_nonneg_finite(self.max_ttft_p95_ms, 'max_ttft_p95_ms')
        if self.max_tpot_p95_ms is not None:
            _check_nonneg_finite(self.max_tpot_p95_ms, 'max_tpot_p95_ms')
        if self.max_vram_gib is not None:
            _check_nonneg_finite(self.max_vram_gib, 'max_vram_gib')
        if not self.allowed_scopes or any(s not in VALID_SCOPES for s in self.allowed_scopes):
            raise ValueError(f'invalid_allowed_scopes:{self.allowed_scopes}')

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class PolicyAuditResult:
    policy_id: str
    deployment_scope: str
    feasible: bool
    violations: tuple[str, ...]
    goodput_lcb: float
    drift_ucb: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class RoutingDecision:
    status: str  # 'SELECTED' | 'ABSTAIN'
    selected_policy_id: str | None
    deployment_scope: str | None
    selected_profile: ServingPolicyProfile | None
    feasible_policy_ids: tuple[str, ...]
    pareto_policy_ids: tuple[str, ...]
    audits: tuple[PolicyAuditResult, ...]
    reason: str

    def to_dict(self) -> dict[str, Any]:
        return {
            'status': self.status,
            'selected_policy_id': self.selected_policy_id,
            'deployment_scope': self.deployment_scope,
            'selected_profile': (
                self.selected_profile.to_dict() if self.selected_profile is not None else None
            ),
            'feasible_policy_ids': list(self.feasible_policy_ids),
            'pareto_policy_ids': list(self.pareto_policy_ids),
            'audits': [a.to_dict() for a in self.audits],
            'reason': self.reason,
        }


def pareto_frontier(
    profiles: Sequence[ServingPolicyProfile],
    *,
    verified_only: bool = True,
) -> list[ServingPolicyProfile]:
    """Compute non-dominated stability-goodput Pareto frontier (min drift_ucb, max goodput_lcb)."""
    pool = [p for p in profiles if (p.verified or not verified_only)]
    if not pool:
        return []
    ordered = sorted(pool, key=lambda p: (p.drift_ucb, -p.goodput_lcb, p.policy_id))
    frontier: list[ServingPolicyProfile] = []
    best_goodput = -1.0
    for prof in ordered:
        if prof.goodput_lcb > best_goodput + 1e-12:
            frontier.append(prof)
            best_goodput = prof.goodput_lcb
        elif (
            frontier
            and math.isclose(prof.drift_ucb, frontier[-1].drift_ucb, abs_tol=1e-12)
            and math.isclose(prof.goodput_lcb, best_goodput, abs_tol=1e-12)
        ):
            frontier.append(prof)
    return frontier


class StabilityRouter:
    """Confidence-bounded policy selector maximizing LCB(Goodput) under verified safety bounds."""

    def audit_profile(
        self,
        profile: ServingPolicyProfile,
        constraint: StabilityConstraint,
    ) -> PolicyAuditResult:
        violations: list[str] = []
        if not profile.verified:
            violations.append('profile_unverified')
        if profile.deployment_scope not in constraint.allowed_scopes:
            violations.append(f'scope_disallowed({profile.deployment_scope})')
        if profile.drift_ucb > constraint.max_drift + 1e-12:
            violations.append(
                f'drift_ucb_exceeds_max({profile.drift_ucb:.4f}>{constraint.max_drift:.4f})'
            )
        if (
            constraint.max_ttft_p95_ms is not None
            and profile.ttft_p95_ms > constraint.max_ttft_p95_ms + 1e-12
        ):
            violations.append(
                f'ttft_p95_exceeds_max({profile.ttft_p95_ms:.2f}>{constraint.max_ttft_p95_ms:.2f})'
            )
        if (
            constraint.max_tpot_p95_ms is not None
            and profile.tpot_p95_ms > constraint.max_tpot_p95_ms + 1e-12
        ):
            violations.append(
                f'tpot_p95_exceeds_max({profile.tpot_p95_ms:.2f}>{constraint.max_tpot_p95_ms:.2f})'
            )
        if (
            constraint.max_vram_gib is not None
            and profile.peak_vram_gib > constraint.max_vram_gib + 1e-12
        ):
            violations.append(
                f'vram_exceeds_max({profile.peak_vram_gib:.2f}>{constraint.max_vram_gib:.2f})'
            )
        return PolicyAuditResult(
            policy_id=profile.policy_id,
            deployment_scope=profile.deployment_scope,
            feasible=not violations,
            violations=tuple(violations),
            goodput_lcb=profile.goodput_lcb,
            drift_ucb=profile.drift_ucb,
        )

    def select(
        self,
        profiles: Sequence[ServingPolicyProfile],
        constraint: StabilityConstraint,
    ) -> RoutingDecision:
        """Select argmax goodput_lcb among demonstrably feasible verified profiles, or ABSTAIN."""
        if not profiles:
            return RoutingDecision(
                status='ABSTAIN',
                selected_policy_id=None,
                deployment_scope=None,
                selected_profile=None,
                feasible_policy_ids=(),
                pareto_policy_ids=(),
                audits=(),
                reason='no_profiles_supplied',
            )
        seen_ids: set[str] = set()
        for prof in profiles:
            if prof.policy_id in seen_ids:
                raise ValueError(f'duplicate_policy_id:{prof.policy_id}')
            seen_ids.add(prof.policy_id)

        audits = tuple(self.audit_profile(p, constraint) for p in profiles)
        by_id = {p.policy_id: p for p in profiles}
        feasible_profiles = [by_id[a.policy_id] for a in audits if a.feasible]
        pareto_ids = tuple(p.policy_id for p in pareto_frontier(profiles, verified_only=True))

        if not feasible_profiles:
            return RoutingDecision(
                status='ABSTAIN',
                selected_policy_id=None,
                deployment_scope=None,
                selected_profile=None,
                feasible_policy_ids=(),
                pareto_policy_ids=pareto_ids,
                audits=audits,
                reason='no_demonstrably_feasible_verified_policy',
            )

        best = min(
            feasible_profiles,
            key=lambda p: (
                -p.goodput_lcb,
                p.drift_ucb,
                p.ttft_p95_ms,
                p.tpot_p95_ms,
                p.peak_vram_gib,
                p.policy_id,
            ),
        )
        return RoutingDecision(
            status='SELECTED',
            selected_policy_id=best.policy_id,
            deployment_scope=best.deployment_scope,
            selected_profile=best,
            feasible_policy_ids=tuple(p.policy_id for p in feasible_profiles),
            pareto_policy_ids=pareto_ids,
            audits=audits,
            reason='argmax_goodput_lcb_under_verified_stability_constraints',
        )


def default_rtx4090_policy_profiles() -> list[ServingPolicyProfile]:
    """Reference RTX 4090 worker-pool profiles derived from reconciled 2x2 measurements."""
    return [
        ServingPolicyProfile(
            policy_id='worker_deterministic_seq1_prefix_off',
            deployment_scope='worker',
            goodput_lcb=38.5,
            drift_ucb=0.171,  # 0/16 drift => 95% Clopper-Pearson UCB = 1 - 0.05^(1/16)
            ttft_p95_ms=145.0,
            tpot_p95_ms=18.5,
            peak_vram_gib=11.4,
            verified=True,
            notes='Cell 1 (seq=1, prefix=off): 40.83 req/min, 0/16 motion-slot drift.',
        ),
        ServingPolicyProfile(
            policy_id='worker_batch_seq4_prefix_off',
            deployment_scope='worker',
            goodput_lcb=88.0,
            drift_ucb=0.484,  # 4/16 motion-slot drift
            ttft_p95_ms=210.0,
            tpot_p95_ms=22.0,
            peak_vram_gib=14.2,
            verified=True,
            notes='Cell 2 (seq=4, prefix=off): 93.91 req/min, 25% motion-slot drift.',
        ),
        ServingPolicyProfile(
            policy_id='worker_prefix_seq1_prefix_on',
            deployment_scope='worker',
            goodput_lcb=44.0,
            drift_ucb=0.916,  # 12/16 motion-slot drift
            ttft_p95_ms=130.0,
            tpot_p95_ms=18.0,
            peak_vram_gib=12.1,
            verified=True,
            notes='Cell 3 (seq=1, prefix=on): 46.73 req/min, 75% motion-slot drift (dominated).',
        ),
        ServingPolicyProfile(
            policy_id='worker_throughput_seq4_prefix_on',
            deployment_scope='worker',
            goodput_lcb=119.5,
            drift_ucb=0.822,  # 10/16 motion-slot drift
            ttft_p95_ms=195.0,
            tpot_p95_ms=21.5,
            peak_vram_gib=14.8,
            verified=True,
            notes='Cell 4 (seq=4, prefix=on): 127.42 req/min, 62.5% motion-slot drift.',
        ),
    ]
