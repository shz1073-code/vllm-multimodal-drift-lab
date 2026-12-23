"""Analytical KV-cache, hybrid-attention state, and concurrency planner for LLM/VLM serving."""
from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from typing import Any


DTYPE_BYTES: dict[str, float] = {
    'fp32': 4.0,
    'bf16': 2.0,
    'fp16': 2.0,
    'fp8': 1.0,
    'int8': 1.0,
    'int4': 0.5,
}


@dataclass(frozen=True)
class ModelArchSpec:
    """Architecture parameters needed to compute exact KV-cache and recurrent state footprint."""

    name: str
    params_billions: float
    num_full_attn_layers: int
    num_kv_heads: int
    head_dim: int
    num_linear_attn_layers: int = 0
    linear_state_bytes_per_layer: int = 0
    vision_encoder_params_b: float = 0.0
    default_weight_dtype: str = 'bf16'
    default_kv_dtype: str = 'bf16'


PRESETS: dict[str, ModelArchSpec] = {
    # Qwen3.5-4B: 32 decoder layers = 24 Gated-DeltaNet linear + 8 full GQA + 0.33B vision tower
    'qwen35-4b': ModelArchSpec(
        name='Qwen3.5-4B (Hybrid 24-Linear + 8-Full + Vision)',
        params_billions=4.54,
        num_full_attn_layers=8,
        num_kv_heads=4,
        head_dim=256,
        num_linear_attn_layers=24,
        linear_state_bytes_per_layer=2 * 16 * 128 * 128,
        vision_encoder_params_b=0.33,
    ),
    'qwen25-vl-7b': ModelArchSpec(
        name='Qwen2.5-VL-7B (28 Full GQA + Vision)',
        params_billions=8.29,
        num_full_attn_layers=28,
        num_kv_heads=4,
        head_dim=128,
        vision_encoder_params_b=0.67,
    ),
    'llama31-8b': ModelArchSpec(
        name='Llama-3.1-8B (32 Full GQA)',
        params_billions=8.03,
        num_full_attn_layers=32,
        num_kv_heads=8,
        head_dim=128,
    ),
    'qwen25-32b': ModelArchSpec(
        name='Qwen2.5-32B (64 Full GQA)',
        params_billions=32.5,
        num_full_attn_layers=64,
        num_kv_heads=8,
        head_dim=128,
    ),
}


@dataclass(frozen=True)
class CapacityPlan:
    model_name: str
    vram_gib: float
    gpu_memory_utilization: float
    usable_vram_gib: float
    weights_gib: float
    runtime_overhead_gib: float
    kv_pool_gib: float
    kv_bytes_per_token: int
    linear_state_mib_per_seq: float
    seq_tokens: int
    effective_kv_tokens_per_seq: int
    memory_mib_per_seq: float
    max_safe_concurrency: int
    prefix_savings_mib_at_max: float
    recommended_deterministic_seqs: int
    recommended_throughput_seqs: int
    warnings: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def plan_capacity(
    spec: ModelArchSpec,
    vram_gib: float = 24.0,
    gpu_memory_utilization: float = 0.90,
    prompt_tokens: int = 512,
    vision_tokens: int = 448,
    output_tokens: int = 256,
    weight_dtype: str | None = None,
    kv_dtype: str | None = None,
    lora_rank: int = 0,
    lora_slots: int = 1,
    shared_prefix_ratio: float = 0.0,
    cuda_graph_reserve_gib: float = 1.6,
    block_size: int = 16,
) -> CapacityPlan:
    """Estimate exact paged KV-cache footprint and safe max_num_seqs for single-GPU serving."""
    if vram_gib <= 0 or not 0.1 <= gpu_memory_utilization <= 0.99:
        raise ValueError('invalid_vram_or_utilization')
    if prompt_tokens < 0 or vision_tokens < 0 or output_tokens <= 0:
        raise ValueError('invalid_token_budget')
    if not 0.0 <= shared_prefix_ratio < 1.0:
        raise ValueError('invalid_shared_prefix_ratio')
    if block_size <= 0:
        raise ValueError('invalid_block_size')

    w_dtype = (weight_dtype or spec.default_weight_dtype).lower()
    k_dtype = (kv_dtype or spec.default_kv_dtype).lower()
    if w_dtype not in DTYPE_BYTES or k_dtype not in DTYPE_BYTES:
        raise ValueError('unsupported_dtype')

    usable_gib = vram_gib * gpu_memory_utilization
    weights_gib = (spec.params_billions * 1e9 * DTYPE_BYTES[w_dtype]) / (1024 ** 3)
    # LoRA adapters + vision encoder activation buffer + CUDA graph capture workspace
    lora_gib = (lora_rank * lora_slots * 0.008) if lora_rank > 0 else 0.0
    vision_act_gib = 0.45 if (vision_tokens > 0 and spec.vision_encoder_params_b > 0) else 0.0
    runtime_overhead_gib = cuda_graph_reserve_gib + lora_gib + vision_act_gib
    kv_pool_gib = max(0.0, usable_gib - weights_gib - runtime_overhead_gib)

    # K and V tensors across full-attention layers only
    kv_bytes_per_token = int(
        2 * spec.num_full_attn_layers * spec.num_kv_heads * spec.head_dim * DTYPE_BYTES[k_dtype]
    )
    linear_state_bytes = spec.num_linear_attn_layers * spec.linear_state_bytes_per_layer
    linear_state_mib = linear_state_bytes / (1024 ** 2)

    seq_tokens = prompt_tokens + vision_tokens + output_tokens
    shared_prompt = int((prompt_tokens + vision_tokens) * shared_prefix_ratio)
    unique_tokens = max(1, seq_tokens - shared_prompt)
    # Account for PagedAttention block rounding fragmentation
    paged_tokens = int(math.ceil(unique_tokens / block_size) * block_size)
    full_paged_tokens = int(math.ceil(seq_tokens / block_size) * block_size)

    kv_mib_per_seq = (paged_tokens * kv_bytes_per_token) / (1024 ** 2)
    mem_mib_per_seq = kv_mib_per_seq + linear_state_mib
    kv_pool_mib = kv_pool_gib * 1024.0
    max_conc = int(kv_pool_mib // mem_mib_per_seq) if mem_mib_per_seq > 0 else 0

    unshared_mib = (full_paged_tokens * kv_bytes_per_token) / (1024 ** 2)
    prefix_savings_mib = max(0.0, (unshared_mib - kv_mib_per_seq) * max(0, max_conc - 1))

    warnings: list[str] = []
    if kv_pool_gib <= 0.5:
        warnings.append('insufficient_kv_headroom_consider_quantization_or_shorter_context')
    if shared_prefix_ratio > 0 and lora_rank > 0 and vision_tokens > 0:
        warnings.append(
            'multimodal_lora_prefix_cache_drift_risk_use_deterministic_mode_for_audits'
        )
    if max_conc < 1:
        warnings.append('zero_safe_concurrency_reduce_context_or_weight_precision')

    rec_det = 1 if max_conc >= 1 else 0
    rec_thr = min(max_conc, 16) if max_conc >= 1 else 0
    return CapacityPlan(
        model_name=spec.name,
        vram_gib=round(vram_gib, 2),
        gpu_memory_utilization=round(gpu_memory_utilization, 3),
        usable_vram_gib=round(usable_gib, 3),
        weights_gib=round(weights_gib, 3),
        runtime_overhead_gib=round(runtime_overhead_gib, 3),
        kv_pool_gib=round(kv_pool_gib, 3),
        kv_bytes_per_token=kv_bytes_per_token,
        linear_state_mib_per_seq=round(linear_state_mib, 3),
        seq_tokens=seq_tokens,
        effective_kv_tokens_per_seq=paged_tokens,
        memory_mib_per_seq=round(mem_mib_per_seq, 3),
        max_safe_concurrency=max_conc,
        prefix_savings_mib_at_max=round(prefix_savings_mib, 2),
        recommended_deterministic_seqs=rec_det,
        recommended_throughput_seqs=rec_thr,
        warnings=tuple(warnings),
    )
