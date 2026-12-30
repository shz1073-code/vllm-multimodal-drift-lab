"""Backend-agnostic single-factor causal drift dissector and receipt analyzer.

Supports three explicit backend observability levels:
  - 'blackbox': output text and structured JSON schema disagreement only.
  - 'logits': blackbox + exact softmax KL divergence, logit L-infinity, and Top-1 agreement.
  - 'activations': logits + final hidden-state relative L2 and per-layer local operator injection.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
import hashlib
import json
import os
from pathlib import Path
from typing import Any, Protocol, Sequence, runtime_checkable

import numpy as np

from mm_drift_lab.serving.drift_attribution import compare_structured_outputs

CAPABILITY_LEVELS: tuple[str, ...] = ('blackbox', 'logits', 'activations')
_CAPABILITY_RANK: dict[str, int] = {'blackbox': 0, 'logits': 1, 'activations': 2}

STANDARD_FACTORS: tuple[str, ...] = (
    'R1_parity',
    'F1_batch',
    'F2_leftpad',
    'F3a_cache_alloc',
    'F3b_split_cache',
    'V2_vision_batch',
    'P_precision',
    'L_local_injection',
)

PERTURBATION_FACTORS: frozenset[str] = frozenset({
    'F1_batch',
    'F2_leftpad',
    'F3a_cache_alloc',
    'F3b_split_cache',
    'V2_vision_batch',
})


def rel_l2(ref: np.ndarray, cand: np.ndarray, eps: float = 1e-12) -> float:
    """Relative L2 drift ||cand - ref||_2 / max(||ref||_2, eps)."""
    a = np.asarray(ref, dtype=np.float64).ravel()
    b = np.asarray(cand, dtype=np.float64).ravel()
    if a.shape != b.shape or a.size == 0:
        raise ValueError('rel_l2 requires non-empty matching tensor shapes')
    if not (np.isfinite(a).all() and np.isfinite(b).all()):
        raise ValueError('rel_l2 requires finite tensors')
    denom = max(float(np.linalg.norm(a)), eps)
    return float(np.linalg.norm(b - a) / denom)


def _log_softmax(logits: np.ndarray) -> np.ndarray:
    x = np.asarray(logits, dtype=np.float64).ravel()
    if x.size == 0 or not np.isfinite(x).all():
        raise ValueError('logits must be finite and non-empty')
    shifted = x - float(np.max(x))
    lse = float(np.log(np.sum(np.exp(shifted))))
    return shifted - lse


def logit_kl(logits_ref: np.ndarray, logits_cand: np.ndarray) -> float:
    """Exact softmax KL divergence D_KL(softmax(ref) || softmax(cand)) >= 0."""
    lr = _log_softmax(logits_ref)
    lc = _log_softmax(logits_cand)
    if lr.shape != lc.shape:
        raise ValueError('logit_kl requires matching vocabulary size')
    pr = np.exp(lr)
    kl = float(np.sum(pr * (lr - lc)))
    return max(0.0, kl)


def logit_linf(logits_ref: np.ndarray, logits_cand: np.ndarray) -> float:
    """Maximum absolute logit deviation ||cand - ref||_inf."""
    a = np.asarray(logits_ref, dtype=np.float64).ravel()
    b = np.asarray(logits_cand, dtype=np.float64).ravel()
    if a.shape != b.shape or a.size == 0:
        raise ValueError('logit_linf requires matching non-empty arrays')
    if not (np.isfinite(a).all() and np.isfinite(b).all()):
        raise ValueError('logit_linf requires finite arrays')
    return float(np.max(np.abs(b - a)))


def top1_agreement(logits_ref: np.ndarray, logits_cand: np.ndarray) -> bool:
    """Exact greedy Top-1 argmax token agreement."""
    a = np.asarray(logits_ref, dtype=np.float64).ravel()
    b = np.asarray(logits_cand, dtype=np.float64).ravel()
    if a.shape != b.shape or a.size == 0:
        raise ValueError('top1_agreement requires matching non-empty arrays')
    return bool(int(np.argmax(a)) == int(np.argmax(b)))


def schema_disagreement(
    ref_structured: dict[str, Any] | None,
    cand_structured: dict[str, Any] | None,
    ref_text: str,
    cand_text: str,
) -> float:
    """Leaf-level schema disagreement in [0, 1] (falls back to exact text mismatch)."""
    if ref_structured is not None and cand_structured is not None:
        cmp = compare_structured_outputs(ref_structured, cand_structured)
        return float(1.0 - cmp['leaf_match_rate'])
    return 0.0 if ref_text == cand_text else 1.0


@dataclass(frozen=True)
class FactorObservation:
    """Single sample observation returned by any ProbeBackend for a given factor."""

    sample_id: str
    factor: str
    output_text: str
    structured_output: dict[str, Any] | None = None
    logits: np.ndarray | None = None
    hidden_state: np.ndarray | None = None
    layer_local_rel_l2: dict[str, float] | None = None
    latency_ms: float = 0.0
    peak_vram_gib: float = 0.0
    metadata: dict[str, Any] = field(default_factory=dict)


@runtime_checkable
class ProbeBackend(Protocol):
    """Backend-agnostic probe interface for causal serving-drift dissection."""

    name: str
    capability: str  # 'blackbox' | 'logits' | 'activations'
    supported_factors: tuple[str, ...]

    def run_factor(self, sample_id: str, factor: str) -> FactorObservation: ...


@dataclass(frozen=True)
class SampleDriftMetrics:
    sample_id: str
    factor: str
    rel_l2: float | None
    logit_kl: float | None
    logit_linf: float | None
    top1_agreement: bool | None
    schema_disagreement: float
    exact_text_match: bool


@dataclass(frozen=True)
class FactorSummary:
    factor: str
    n_samples: int
    capability_used: str
    median_rel_l2: float | None
    p95_rel_l2: float | None
    median_logit_kl: float | None
    p95_logit_linf: float | None
    top1_agreement_rate: float | None
    schema_disagreement_rate: float
    exact_text_rate: float
    mean_latency_ms: float
    peak_vram_gib: float
    layer_family_local_rel_l2: dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class DissectionReport:
    backend_name: str
    capability: str
    reference_factor: str
    n_samples: int
    factors: dict[str, FactorSummary]
    dominant_factor: str | None
    causal_ranking: tuple[str, ...]
    warnings: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            'backend_name': self.backend_name,
            'capability': self.capability,
            'reference_factor': self.reference_factor,
            'n_samples': self.n_samples,
            'dominant_factor': self.dominant_factor,
            'causal_ranking': list(self.causal_ranking),
            'warnings': list(self.warnings),
            'factors': {k: v.to_dict() for k, v in self.factors.items()},
        }

    def save_receipt(self, path: Path) -> None:
        dest = Path(path)
        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp = dest.with_suffix(dest.suffix + '.tmp')
        with tmp.open('w', encoding='utf-8') as stream:
            json.dump(self.to_dict(), stream, indent=2, ensure_ascii=False, allow_nan=False)
            stream.write('\n')
            stream.flush()
            os.fsync(stream.fileno())
        tmp.replace(dest)


class SyntheticHybridBackend:
    """Deterministic pure-NumPy hybrid VLM backend reproducing V7-3 causal drift structure."""

    def __init__(
        self,
        *,
        seed: int = 20261229,
        capability: str = 'activations',
        hidden_dim: int = 64,
        vocab_size: int = 128,
        name: str = 'synthetic-hybrid-vlm',
    ) -> None:
        if capability not in CAPABILITY_LEVELS:
            raise ValueError(f'invalid_capability:{capability}')
        self.name = name
        self.capability = capability
        self.supported_factors = STANDARD_FACTORS
        self.seed = seed
        self.hidden_dim = hidden_dim
        self.vocab_size = vocab_size
        rng = np.random.default_rng(seed)
        self._lm_head = rng.normal(scale=0.35, size=(hidden_dim, vocab_size))

    def _sample_rng(self, sample_id: str, salt: str) -> np.random.Generator:
        digest = hashlib.sha256(f'{self.seed}:{sample_id}:{salt}'.encode('utf-8')).digest()
        return np.random.default_rng(int.from_bytes(digest[:8], 'big'))

    def run_factor(self, sample_id: str, factor: str) -> FactorObservation:
        if factor not in self.supported_factors and factor != 'reference':
            raise ValueError(f'unsupported_factor:{factor}')
        base_rng = self._sample_rng(sample_id, 'base')
        h_ref = base_rng.normal(scale=1.0, size=self.hidden_dim)
        h_norm = float(np.linalg.norm(h_ref))

        # Calibrated relative L2 perturbation magnitudes mirroring V7-3 causal structure
        scale_map = {
            'reference': 0.0,
            'R1_parity': 0.0,
            'F3a_cache_alloc': 0.0,
            'F1_batch': 0.048,
            'F2_leftpad': 0.050,
            'F3b_split_cache': 0.052,
            'V2_vision_batch': 0.106,
            'P_precision': 0.00003,
            'L_local_injection': 0.048,
        }
        rel_scale = scale_map[factor]
        if rel_scale > 0.0:
            p_rng = self._sample_rng(sample_id, factor)
            noise = p_rng.normal(size=self.hidden_dim)
            noise = noise / max(float(np.linalg.norm(noise)), 1e-12)
            h_cur = h_ref + (rel_scale * h_norm) * noise
        else:
            h_cur = h_ref.copy()

        logits = h_cur @ self._lm_head
        # Create realistic close runner-up logit so larger drift induces occasional Top-1 flips
        top2 = np.argsort(logits)[-2:]
        logits = logits.copy()
        # Anchor base margin deterministically on h_ref
        ref_logits = h_ref @ self._lm_head
        ref_top2 = np.argsort(ref_logits)[-2:]
        gap_boost = (ref_logits[ref_top2[1]] - ref_logits[ref_top2[0]]) - 0.18
        if gap_boost > 0.0:
            logits[ref_top2[1]] -= gap_boost

        top_tok = int(np.argmax(logits))
        label_bucket = top_tok % 4
        confidence = round(float(1.0 / (1.0 + np.exp(-logits[top_tok]))), 3)
        structured = {
            'prediction': {'token_id': top_tok, 'class_bucket': label_bucket},
            'meta': {'status_family': 'native'},
            'status': 'ok',
        }
        text = json.dumps(structured, sort_keys=True)

        local_inj: dict[str, float] | None = None
        if factor == 'L_local_injection' and self.capability == 'activations':
            local_inj = {
                'full_attention': 0.0064,
                'linear_attention': 0.0043,
                'mlp': 0.0039,
            }

        latency_map = {
            'reference': 103.0, 'R1_parity': 103.0, 'F3a_cache_alloc': 103.5,
            'F1_batch': 42.0, 'F2_leftpad': 105.0, 'F3b_split_cache': 92.0,
            'V2_vision_batch': 84.0, 'P_precision': 110.0, 'L_local_injection': 103.0,
        }
        vram_map = {'P_precision': 17.06}

        cap_rank = _CAPABILITY_RANK[self.capability]
        return FactorObservation(
            sample_id=sample_id,
            factor=factor,
            output_text=text,
            structured_output=structured,
            logits=logits if cap_rank >= 1 else None,
            hidden_state=h_cur if cap_rank >= 2 else None,
            layer_local_rel_l2=local_inj,
            latency_ms=latency_map.get(factor, 100.0),
            peak_vram_gib=vram_map.get(factor, 8.66),
            metadata={
                'top2_ids': [int(top2[0]), int(top2[1])],
                'confidence': confidence,
                'factor_family': 'closed' if factor == 'P_precision' else 'native',
            },
        )


def _factor_severity(summary: FactorSummary, capability: str) -> float:
    if capability == 'activations' and summary.median_rel_l2 is not None:
        return summary.median_rel_l2
    if capability in ('logits', 'activations') and summary.median_logit_kl is not None:
        return summary.median_logit_kl
    return summary.schema_disagreement_rate


class CausalDriftDissector:
    """Runs single-factor serving-drift interventions against any ProbeBackend."""

    def __init__(self, backend: ProbeBackend) -> None:
        if backend.capability not in CAPABILITY_LEVELS:
            raise ValueError(f'invalid_backend_capability:{backend.capability}')
        self.backend = backend

    def run(
        self,
        sample_ids: Sequence[str],
        factors: Sequence[str] | None = None,
        *,
        reference_factor: str = 'R1_parity',
    ) -> DissectionReport:
        if not sample_ids:
            raise ValueError('empty_sample_ids')
        chosen = tuple(factors) if factors is not None else tuple(self.backend.supported_factors)
        if not chosen:
            raise ValueError('empty_factors')

        cap = self.backend.capability
        cap_rank = _CAPABILITY_RANK[cap]

        # Capture baseline reference per sample
        refs: dict[str, FactorObservation] = {}
        ref_call = 'reference' if isinstance(self.backend, SyntheticHybridBackend) else (
            reference_factor
        )
        for sid in sample_ids:
            refs[sid] = self.backend.run_factor(sid, ref_call)

        summaries: dict[str, FactorSummary] = {}
        warnings: list[str] = []
        if cap == 'blackbox':
            warnings.append('blackbox_capability_rel_l2_and_logit_metrics_unavailable')

        for factor in chosen:
            rel_vals: list[float] = []
            kl_vals: list[float] = []
            linf_vals: list[float] = []
            top1_vals: list[bool] = []
            schema_vals: list[float] = []
            exact_vals: list[bool] = []
            latencies: list[float] = []
            vrams: list[float] = []
            layer_buckets: dict[str, list[float]] = {}

            for sid in sample_ids:
                ref = refs[sid]
                obs = self.backend.run_factor(sid, factor)
                latencies.append(obs.latency_ms)
                vrams.append(obs.peak_vram_gib)
                schema_vals.append(schema_disagreement(
                    ref.structured_output, obs.structured_output, ref.output_text, obs.output_text,
                ))
                exact_vals.append(ref.output_text == obs.output_text)

                if cap_rank >= 1 and ref.logits is not None and obs.logits is not None:
                    kl_vals.append(logit_kl(ref.logits, obs.logits))
                    linf_vals.append(logit_linf(ref.logits, obs.logits))
                    top1_vals.append(top1_agreement(ref.logits, obs.logits))
                if cap_rank >= 2 and ref.hidden_state is not None and obs.hidden_state is not None:
                    rel_vals.append(rel_l2(ref.hidden_state, obs.hidden_state))
                if obs.layer_local_rel_l2:
                    for fam, val in obs.layer_local_rel_l2.items():
                        layer_buckets.setdefault(fam, []).append(float(val))

            layer_means = {
                fam: float(np.mean(vals)) for fam, vals in sorted(layer_buckets.items())
            }
            summaries[factor] = FactorSummary(
                factor=factor,
                n_samples=len(sample_ids),
                capability_used=cap,
                median_rel_l2=float(np.median(rel_vals)) if rel_vals else None,
                p95_rel_l2=float(np.percentile(rel_vals, 95)) if rel_vals else None,
                median_logit_kl=float(np.median(kl_vals)) if kl_vals else None,
                p95_logit_linf=float(np.percentile(linf_vals, 95)) if linf_vals else None,
                top1_agreement_rate=float(np.mean(top1_vals)) if top1_vals else None,
                schema_disagreement_rate=float(np.mean(schema_vals)),
                exact_text_rate=float(np.mean(exact_vals)),
                mean_latency_ms=float(np.mean(latencies)),
                peak_vram_gib=float(max(vrams)) if vrams else 0.0,
                layer_family_local_rel_l2=layer_means,
            )

        if 'R1_parity' in summaries:
            r1 = summaries['R1_parity']
            if (r1.median_rel_l2 is not None and r1.median_rel_l2 > 1e-4) or (
                r1.schema_disagreement_rate > 0.0
            ):
                warnings.append('parity_control_non_zero_drift_check_harness_determinism')

        rankable = [f for f in chosen if f in PERTURBATION_FACTORS]
        if not rankable:
            rankable = [f for f in chosen if f != reference_factor]
        ranked = tuple(
            sorted(rankable, key=lambda f: (-_factor_severity(summaries[f], cap), f))
        )
        dominant = ranked[0] if ranked and _factor_severity(summaries[ranked[0]], cap) > 0.0 else (
            None
        )
        return DissectionReport(
            backend_name=self.backend.name,
            capability=cap,
            reference_factor=reference_factor,
            n_samples=len(sample_ids),
            factors=summaries,
            dominant_factor=dominant,
            causal_ranking=ranked,
            warnings=tuple(warnings),
        )


def analyze_receipts(receipts: Sequence[dict[str, Any] | Path | str]) -> dict[str, Any]:
    """Aggregate one or more saved causal dissection receipts into root-cause recommendations."""
    if not receipts:
        raise ValueError('no_receipts_supplied')
    loaded: list[dict[str, Any]] = []
    for item in receipts:
        if isinstance(item, dict):
            loaded.append(item)
        else:
            loaded.append(json.loads(Path(item).read_text(encoding='utf-8')))

    factor_rel_l2: dict[str, list[float]] = {}
    factor_kl: dict[str, list[float]] = {}
    factor_schema: dict[str, list[float]] = {}
    backends: list[str] = []
    parity_ok = True

    for rec in loaded:
        backends.append(str(rec.get('backend_name', 'unknown')))
        factors = rec.get('factors') or {}
        if 'R1_parity' in factors:
            r1 = factors['R1_parity']
            r1_l2 = r1.get('median_rel_l2')
            if (r1_l2 is not None and float(r1_l2) > 1e-4) or float(
                r1.get('schema_disagreement_rate', 0.0)
            ) > 0.0:
                parity_ok = False
        for fname, fdata in factors.items():
            if fdata.get('median_rel_l2') is not None:
                factor_rel_l2.setdefault(fname, []).append(float(fdata['median_rel_l2']))
            if fdata.get('median_logit_kl') is not None:
                factor_kl.setdefault(fname, []).append(float(fdata['median_logit_kl']))
            factor_schema.setdefault(fname, []).append(
                float(fdata.get('schema_disagreement_rate', 0.0))
            )

    agg_factors: dict[str, dict[str, float | None]] = {}
    for fname in sorted(set(factor_schema) | set(factor_rel_l2) | set(factor_kl)):
        agg_factors[fname] = {
            'mean_median_rel_l2': (
                float(np.mean(factor_rel_l2[fname])) if fname in factor_rel_l2 else None
            ),
            'mean_median_logit_kl': (
                float(np.mean(factor_kl[fname])) if fname in factor_kl else None
            ),
            'mean_schema_disagreement': float(np.mean(factor_schema[fname])),
        }

    candidates = [f for f in agg_factors if f in PERTURBATION_FACTORS]
    if not candidates:
        candidates = [f for f in agg_factors if f != 'R1_parity']

    def _score(fname: str) -> float:
        row = agg_factors[fname]
        if row['mean_median_rel_l2'] is not None:
            return float(row['mean_median_rel_l2'])
        if row['mean_median_logit_kl'] is not None:
            return float(row['mean_median_logit_kl'])
        return float(row['mean_schema_disagreement'] or 0.0)

    ranking = sorted(candidates, key=lambda f: (-_score(f), f))
    dominant = ranking[0] if ranking and _score(ranking[0]) > 0.0 else None

    precision_closed: bool | None = None
    if 'P_precision' in agg_factors and dominant is not None:
        dom_score = _score(dominant)
        prec_score = _score('P_precision')
        precision_closed = bool(dom_score > 0.0 and prec_score <= 0.05 * dom_score)

    recommendations: list[str] = []
    if not parity_ok:
        recommendations.append(
            'R1_parity control drifted: fix harness determinism before attributing serving factors.'
        )
    if dominant == 'V2_vision_batch':
        recommendations.append(
            'Vision encoder batching dominates drift: isolate vision prefill at batch=1 or '
            'promote vision tower to FP32 and re-measure internal consistency.'
        )
    elif dominant in ('F1_batch', 'F2_leftpad', 'F3b_split_cache'):
        recommendations.append(
            f'{dominant} dominates LM drift: route audit-critical traffic to a dedicated '
            'deterministic worker (max_num_seqs=1, prefix_caching=False).'
        )
    if precision_closed is True:
        recommendations.append(
            'Precision intervention P_precision collapsed drift >=20x: confirms BF16/FP16 '
            'non-associative rounding root cause.'
        )

    return {
        'num_receipts': len(loaded),
        'backends': backends,
        'parity_control_passed': parity_ok,
        'dominant_factor': dominant,
        'causal_ranking': ranking,
        'precision_closure_verified': precision_closed,
        'factors': agg_factors,
        'recommendations': recommendations,
    }
