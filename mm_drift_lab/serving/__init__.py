"""Serving infrastructure: KV planner, SSE benchmarker, drift attribution, dissector, router."""
from __future__ import annotations

from mm_drift_lab.serving.kv_planner import MATRIX_MODELS, ModelSpec, compare_model_matrix
from mm_drift_lab.serving.adaptive_precision import (
    AdaptivePrecisionPolicy,
    MarginAdaptivePrecisionRouter,
    PrecisionRoutingEvaluation,
    calibrate_margin_threshold,
)
from mm_drift_lab.serving.selective_precision import (
    VisionModuleMatch,
    SelectivePrecisionReport,
    PrecisionGuardHandle,
    inspect_vision_modules,
    enable_fp32_vision_guard,
    fp32_vision_guard,
    estimate_selective_precision_cost,
)
from mm_drift_lab.serving import (
    audit_vllm_lora,
    causal_dissector,
    drift_attribution,
    kv_planner,
    selective_precision,
    sse_bench,
    stability_router,
    vllm_worker,
)

__all__ = [
    'AdaptivePrecisionPolicy',
    'MarginAdaptivePrecisionRouter',
    'PrecisionRoutingEvaluation',
    'calibrate_margin_threshold',
    'MATRIX_MODELS',
    'compare_model_matrix',
    'ModelSpec',
    'selective_precision',
    'VisionModuleMatch',
    'SelectivePrecisionReport',
    'PrecisionGuardHandle',
    'inspect_vision_modules',
    'enable_fp32_vision_guard',
    'fp32_vision_guard',
    'estimate_selective_precision_cost',
    'audit_vllm_lora',
    'causal_dissector',
    'drift_attribution',
    'kv_planner',
    'sse_bench',
    'stability_router',
    'vllm_worker',
]
