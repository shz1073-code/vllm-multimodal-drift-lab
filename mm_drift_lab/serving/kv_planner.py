"""Analytical KV-cache, hybrid-attention, MLA, MoE, and concurrency planner for LLM/VLM serving."""
from __future__ import annotations

from dataclasses import asdict, dataclass, replace
import math
from typing import Any, Iterable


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
    hidden_size: int = 0
    kv_lora_rank: int = 0
    qk_rope_head_dim: int = 0
    num_local_experts: int = 0
    num_experts_per_tok: int = 0
    arch_family: str = 'gqa'
    num_sliding_layers: int = 0
    sliding_window: int = 0


ModelSpec = ModelArchSpec


PRESETS: dict[str, ModelArchSpec] = {
    # Qwen3.5-4B: 32 layers (24 Gated-DeltaNet FP32 state + Conv1D + 8 full GQA) + 0.33B vision
    'qwen35-4b': ModelArchSpec(
        name='Qwen3.5-4B (Hybrid 24-Linear + 8-Full + Vision)',
        params_billions=4.54,
        num_full_attn_layers=8,
        num_kv_heads=4,
        head_dim=256,
        num_linear_attn_layers=24,
        # FP32 recurrent state (4 * 16 * 128 * 128) + BF16 Conv1D state (2 * 4 * 3 * 16 * 128)
        linear_state_bytes_per_layer=4 * 16 * 128 * 128 + 2 * 4 * (3 * 16 * 128),
        vision_encoder_params_b=0.333514240,
        hidden_size=2560,
        arch_family='vlm_hybrid',
    ),
    'qwen25-vl-7b': ModelArchSpec(
        name='Qwen2.5-VL-7B (28 Full GQA + Vision)',
        params_billions=8.29,
        num_full_attn_layers=28,
        num_kv_heads=4,
        head_dim=128,
        vision_encoder_params_b=0.67,
        hidden_size=3584,
        arch_family='vlm_gqa',
    ),
    'qwen35-27b': ModelArchSpec(
        'Qwen3.5-27B', 27., 16, 4, 256, 48,
        4 * 48 * 128**2 + 8 * 80 * 128, .44, hidden_size=5120, arch_family='vlm_hybrid',
    ),
    'llava-onevision-7b': ModelArchSpec(
        'LLaVA-OneVision-7B', 8.03, 28, 4, 128, vision_encoder_params_b=.415,
        hidden_size=3584, arch_family='vlm_gqa',
    ),
    'deepseek-v3-mla': ModelArchSpec(
        'DeepSeek-V3', 671., 61, 128, 192, hidden_size=7168,
        kv_lora_rank=512, qk_rope_head_dim=64, num_local_experts=256,
        num_experts_per_tok=8, arch_family='mla_moe',
    ),
    'gemma3-12b': ModelArchSpec(
        'Gemma-3-12B', 12.2, 8, 8, 256, vision_encoder_params_b=.42,
        hidden_size=3840, arch_family='vlm_gqa_sliding',
        num_sliding_layers=40, sliding_window=1024,
    ),
    'llama33-70b': ModelArchSpec(
        'Llama-3.3-70B', 70.6, 80, 8, 128, hidden_size=8192,
    ),
    'nemotron-h-8b': ModelArchSpec(
        'Nemotron-H-8B', 8.4, 4, 8, 128, 24,
        4 * 8192 * 128 + 8 * (8192 + 2 * 8 * 128),
        hidden_size=4096, arch_family='hybrid_linear',
    ),
    'llama31-8b': ModelArchSpec(
        name='Llama-3.1-8B (32 Full GQA)',
        params_billions=8.03,
        num_full_attn_layers=32,
        num_kv_heads=8,
        head_dim=128,
        hidden_size=4096,
        arch_family='gqa',
    ),
    'qwen25-32b': ModelArchSpec(
        name='Qwen2.5-32B (64 Full GQA)',
        params_billions=32.5,
        num_full_attn_layers=64,
        num_kv_heads=8,
        head_dim=128,
        hidden_size=5120,
        arch_family='gqa',
    ),
}


MATRIX_MODELS = (
    'qwen35-4b', 'qwen25-vl-7b', 'llava-onevision-7b', 'deepseek-v3-mla',
    'gemma3-12b', 'llama33-70b', 'nemotron-h-8b',
)
# Keep v0.9 capacity reproducible. The published HF config has 32 value heads.
PRESETS['qwen35-4b-hf'] = replace(
    PRESETS['qwen35-4b'], linear_state_bytes_per_layer=4 * 32 * 128**2 + 8 * 64 * 128,
)


def _hf_dtype_str(raw: Any) -> str:
    s = str(raw or 'bfloat16').lower()
    if 'float32' in s or s == 'fp32':
        return 'fp32'
    if 'bfloat16' in s:
        return 'bf16'
    if 'float16' in s or s == 'fp16':
        return 'fp16'
    if 'float8' in s or 'fp8' in s:
        return 'fp8'
    if 'int8' in s:
        return 'int8'
    if 'int4' in s or 'awq' in s or 'gptq' in s:
        return 'int4'
    return 'bf16'


def _estimate_vision_params_b(vision_cfg: dict[str, Any]) -> float:
    depth = int(vision_cfg.get('depth') or vision_cfg.get('num_hidden_layers') or 0)
    hidden = int(vision_cfg.get('hidden_size') or vision_cfg.get('embed_dim') or 0)
    if depth <= 0 or hidden <= 0:
        return 0.0
    inter = int(vision_cfg.get('intermediate_size') or (hidden * 4))
    if 'siglip' in str(vision_cfg.get('model_type', '')):
        return depth * (4 * hidden**2 + 2 * hidden * inter) / 1e9
    per_layer = (4 * hidden * hidden) + (3 * hidden * inter)
    return (depth * per_layer) / 1e9


def _parse_layer_split(text_cfg: dict[str, Any], num_layers: int) -> tuple[int, int]:
    linear_tokens = ('linear', 'mamba', 'ssm', 'deltanet', 'recurrent', 'rwkv', 'gla')
    layer_types = text_cfg.get('layer_types')
    if isinstance(layer_types, list) and len(layer_types) == num_layers:
        n_lin = sum(
            1 for lt in layer_types if any(tok in str(lt).lower() for tok in linear_tokens)
        )
        n_full = num_layers - n_lin
        return n_full, n_lin

    pattern = text_cfg.get('hybrid_override_pattern')
    if isinstance(pattern, str) and pattern:
        if len(pattern) != num_layers or not set(pattern) <= set('*MLR-E'):
            raise ValueError('invalid hybrid layer pattern')
        n_full = pattern.count('*')
        n_lin = sum(1 for ch in pattern if ch in ('M', 'L', 'R'))
        n_other = sum(1 for ch in pattern if ch in ('-', 'E'))
        if n_full + n_lin + n_other == num_layers and (n_full + n_lin) > 0:
            return n_full, n_lin

    full_interval = text_cfg.get('full_attention_interval')
    if isinstance(full_interval, int) and full_interval >= 2:
        n_full = num_layers // full_interval
        return n_full, num_layers - n_full

    attn_period = text_cfg.get('attn_layer_period')
    if isinstance(attn_period, int) and attn_period >= 2:
        offset = int(text_cfg.get('attn_layer_offset', 0))
        n_full = sum(1 for i in range(num_layers) if (i - offset) % attn_period == 0)
        return n_full, num_layers - n_full

    return num_layers, 0


def _compute_linear_state_bytes(text_cfg: dict[str, Any], hidden_size: int) -> int:
    # Qwen3.5 / Gated-DeltaNet style linear attention (FP32 recurrent state + BF16 Conv1D state)
    k_heads = int(text_cfg.get('linear_num_key_heads') or 0)
    k_dim = int(text_cfg.get('linear_key_head_dim') or 0)
    v_heads = int(text_cfg.get('linear_num_value_heads') or k_heads)
    v_dim = int(text_cfg.get('linear_value_head_dim') or k_dim)
    if k_heads > 0 and k_dim > 0 and v_dim > 0:
        state_heads = max(k_heads, v_heads)
        recur_bytes = 4 * state_heads * k_dim * v_dim
        conv_k = int(text_cfg.get('linear_conv_kernel_dim') or 4)
        conv_channels = (2 * k_heads * k_dim) + (v_heads * v_dim)
        conv_bytes = 2 * conv_k * conv_channels
        return int(recur_bytes + conv_bytes)

    # Mamba / Jamba style SSM state (FP32 recurrent state + BF16 Conv1D state)
    d_state = int(text_cfg.get('mamba_d_state') or text_cfg.get('ssm_state_size') or 0)
    if d_state > 0:
        expand = int(text_cfg.get('mamba_expand') or text_cfg.get('expand') or 2)
        heads = int(text_cfg.get('mamba_num_heads', 0))
        groups = int(text_cfg.get('mamba_n_groups') or text_cfg.get('n_groups') or 0)
        width = heads * int(text_cfg.get('mamba_head_dim') or 64)
        d_inner = int(text_cfg.get('mamba_d_inner') or width or (hidden_size * expand))
        d_conv = int(text_cfg.get('mamba_d_conv') or text_cfg.get('conv_kernel') or 4)
        return int(4 * d_inner * d_state + 2 * d_conv * (d_inner + 2 * groups * d_state))

    # Conservative fallback for unspecified hybrid linear layers
    return int(4 * hidden_size * 128 + 2 * 4 * hidden_size)


def spec_from_hf_config(
    config: dict[str, Any],
    *,
    name: str | None = None,
    params_billions: float | None = None,
) -> ModelArchSpec:
    """Auto-parse any Hugging Face config.json (GQA, hybrid linear, DeepSeek MLA, MoE, VLM)."""
    if not isinstance(config, dict) or not config:
        raise ValueError('invalid_hf_config')

    text_cfg = config.get('text_config') if isinstance(config.get('text_config'), dict) else config
    vision_cfg = (
        config.get('vision_config') if isinstance(config.get('vision_config'), dict) else None
    )

    num_layers = int(text_cfg.get('num_hidden_layers') or text_cfg.get('n_layer') or 0)
    hidden_size = int(text_cfg.get('hidden_size') or text_cfg.get('n_embd') or 0)
    num_heads = int(text_cfg.get('num_attention_heads') or text_cfg.get('n_head') or 0)
    if num_layers <= 0 or hidden_size <= 0 or num_heads <= 0:
        raise ValueError('invalid_hf_config_missing_core_dims')

    for field in ('num_key_value_heads', 'head_dim', 'attention_head_dim', 'vocab_size',
                  'linear_num_value_heads', 'linear_num_key_heads', 'linear_conv_kernel_dim',
                  'linear_key_head_dim', 'linear_value_head_dim', 'mamba_num_heads',
                  'mamba_head_dim', 'ssm_state_size', 'mamba_d_state'):
        if text_cfg.get(field) is not None and int(text_cfg[field]) <= 0:
            raise ValueError(f'invalid positive dimension: {field}')
    num_kv_heads = int(text_cfg.get('num_key_value_heads') or num_heads)
    head_dim = int(text_cfg.get('head_dim') or text_cfg.get('attention_head_dim')
                   or max(1, hidden_size // num_heads))
    vocab_size = int(text_cfg.get('vocab_size') or 32000)

    num_full, num_linear = _parse_layer_split(text_cfg, num_layers)
    family = config.get('model_type', '')
    if family == 'gemma3' and vision_cfg is not None:
        vision_cfg = {'model_type': 'siglip_vision_model', 'hidden_size': 1152,
                      'num_hidden_layers': 27, 'intermediate_size': 4304, **vision_cfg}
    types = text_cfg.get('layer_types')
    window = int(text_cfg.get('sliding_window', 1024 if family == 'gemma3' else 0) or 0)
    if window < 0:
        raise ValueError('negative sliding window')
    sliding = 0
    if text_cfg.get('use_sliding_window') is not False:
        if window and types and len(types) == num_layers:
            sliding = types.count('sliding_attention')
        elif window:
            period = int(text_cfg.get('sliding_window_pattern') or (6 if family == 'gemma3' else 0))
            if period > 0:
                sliding = num_layers - num_layers // period
            elif text_cfg.get('use_sliding_window'):
                sliding = min(num_full, int(text_cfg.get('max_window_layers', num_full)))
    if not 0 <= sliding <= num_full:
        raise ValueError('invalid sliding layer count')
    num_full -= sliding
    linear_bytes = _compute_linear_state_bytes(text_cfg, hidden_size) if num_linear > 0 else 0

    kv_lora_rank = int(text_cfg.get('kv_lora_rank') or 0)
    qk_rope_head_dim = int(text_cfg.get('qk_rope_head_dim') or (64 if kv_lora_rank > 0 else 0))

    if min(kv_lora_rank, qk_rope_head_dim) < 0:
        raise ValueError('negative MLA dimension')
    if kv_lora_rank:
        head_dim = int(text_cfg.get('qk_nope_head_dim') or 128) + qk_rope_head_dim
    num_experts = int(
        text_cfg.get('num_local_experts')
        or text_cfg.get('n_routed_experts')
        or text_cfg.get('num_experts')
        or 0
    )
    experts_per_tok = int(
        text_cfg.get('num_experts_per_tok')
        or text_cfg.get('num_selected_experts')
        or 0
    )

    vision_params_b = _estimate_vision_params_b(vision_cfg) if vision_cfg is not None else 0.0

    if vision_cfg and family in ('llava_onevision', 'gemma3'):
        vision_width = int(vision_cfg.get('hidden_size', 1152))
        vision_params_b += vision_width * hidden_size / 1e9
        if family == 'llava_onevision':
            vision_params_b += hidden_size**2 / 1e9
    if vision_cfg and family == 'qwen2_5_vl':
        width = int(vision_cfg.get('hidden_size', 0)) * vision_cfg.get('spatial_merge_size', 2)**2
        vision_params_b += width * (width + hidden_size) / 1e9
    if vision_cfg and family == 'qwen3_5':
        h = int(vision_cfg.get('hidden_size', 0))
        if h == 1024 and vision_cfg.get('depth') == 24 and hidden_size == 2560:
            vision_params_b = .333514240
        elif h == 1152 and vision_cfg.get('depth') == 27 and hidden_size == 5120:
            vision_params_b = .44
    if params_billions is not None and (
        not math.isfinite(params_billions) or params_billions <= 0
    ):
        raise ValueError('invalid parameter count')
    if params_billions is not None:
        est_params_b = float(params_billions)
    else:
        tie_emb = bool(text_cfg.get('tie_word_embeddings',
                                    config.get('tie_word_embeddings', family == 'gemma3')))
        emb_params = vocab_size * hidden_size * (1 if tie_emb else 2)
        if kv_lora_rank > 0:
            q_lora = int(text_cfg.get('q_lora_rank') or hidden_size)
            qk_nope = int(text_cfg.get('qk_nope_head_dim') or 128)
            v_head = int(text_cfg.get('v_head_dim') or 128)
            attn_per_layer = (
                hidden_size * (q_lora + kv_lora_rank + qk_rope_head_dim)
                + q_lora * num_heads * (qk_nope + qk_rope_head_dim)
                + kv_lora_rank * num_heads * (qk_nope + v_head)
                + num_heads * v_head * hidden_size
            )
        else:
            q_dim = num_heads * head_dim
            kv_dim = num_kv_heads * head_dim
            attn_per_layer = hidden_size * (q_dim + 2 * kv_dim + q_dim)

        inter = int(text_cfg.get('intermediate_size') or (hidden_size * 4))
        moe_inter = int(text_cfg.get('moe_intermediate_size') or inter)
        if num_experts > 1:
            n_shared = int(text_cfg.get('n_shared_experts') or 0)
            dense_prefix = int(text_cfg.get('first_k_dense_replace') or 0)
            moe_layers = max(0, num_layers - dense_prefix)
            ffn_total = (
                dense_prefix * (3 * hidden_size * inter)
                + moe_layers * ((num_experts + n_shared) * 3 * hidden_size * moe_inter)
            )
        else:
            ffn_total = num_layers * (3 * hidden_size * inter)

        lin_per_layer = 4 * hidden_size * hidden_size
        if family == 'qwen3_5' and text_cfg.get('linear_num_key_heads'):
            # Gated-DeltaNet Q/K/V, output gate, decay/update gates and output projection.
            k_width = text_cfg['linear_num_key_heads'] * text_cfg.get('linear_key_head_dim', 128)
            v_heads = text_cfg.get('linear_num_value_heads', text_cfg['linear_num_key_heads'])
            v_width = v_heads * text_cfg.get('linear_value_head_dim', 128)
            lin_per_layer = hidden_size * (2 * k_width + 3 * v_width + 2 * v_heads)
            lin_per_layer += text_cfg.get('linear_conv_kernel_dim', 4) * (2 * k_width + v_width)
            if text_cfg.get('attn_output_gate', True):
                attn_per_layer += hidden_size * num_heads * head_dim
        pattern = text_cfg.get('hybrid_override_pattern')
        if pattern and family == 'nemotron_h':
            inner = int(text_cfg.get('mamba_num_heads', 128)) * text_cfg.get('mamba_head_dim', 64)
            groups = text_cfg.get('n_groups', text_cfg.get('mamba_n_groups', 8))
            width = 2 * groups * text_cfg.get('ssm_state_size', 128)
            lin_per_layer = hidden_size * (3 * inner + width)
            ffn_total = pattern.count('-') * 2 * hidden_size * inter
            if 'E' in pattern and num_experts < 1:
                raise ValueError('missing expert count for hybrid MoE')
            if 'E' in pattern:
                ffn_total += pattern.count('E') * 3 * hidden_size * moe_inter * num_experts
        total_text = (emb_params + (num_full + sliding) * attn_per_layer
                      + num_linear * lin_per_layer + ffn_total)
        est_params_b = (total_text / 1e9) + vision_params_b

    tags: list[str] = []
    if vision_cfg is not None:
        tags.append('vlm')
    if kv_lora_rank > 0:
        tags.append('mla')
    elif num_linear > 0:
        tags.append('hybrid_linear')
    else:
        tags.append('gqa')
    if sliding:
        tags.append('sliding')
    if num_experts > 1:
        tags.append('moe')
    arch_family = '_'.join(tags)

    archs = config.get('architectures')
    inferred_name = (
        name
        or (str(archs[0]) if isinstance(archs, list) and archs else None)
        or str(config.get('model_type') or text_cfg.get('model_type') or 'hf-model')
    )
    weight_dtype = _hf_dtype_str(
        text_cfg.get('torch_dtype') or config.get('torch_dtype')
        or text_cfg.get('dtype') or config.get('dtype')
    )

    return ModelArchSpec(
        name=inferred_name,
        params_billions=round(est_params_b, 3),
        num_full_attn_layers=num_full,
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
        num_linear_attn_layers=num_linear,
        linear_state_bytes_per_layer=linear_bytes,
        vision_encoder_params_b=vision_params_b,
        default_weight_dtype=weight_dtype,
        default_kv_dtype='bf16' if weight_dtype in ('int4', 'int8') else weight_dtype,
        hidden_size=hidden_size,
        kv_lora_rank=kv_lora_rank,
        qk_rope_head_dim=qk_rope_head_dim,
        num_local_experts=num_experts,
        num_experts_per_tok=experts_per_tok,
        arch_family=arch_family,
        num_sliding_layers=sliding,
        sliding_window=window if sliding else 0,
    )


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
    shared_prefix_mib: float = 0.0
    lora_overhead_gib: float = 0.0
    arch_family: str = 'gqa'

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
    weight_delta_bytes: float = 0.0,
) -> CapacityPlan:
    """Estimate exact paged KV-cache footprint and safe max_num_seqs for single-GPU serving."""
    if min(spec.num_full_attn_layers, spec.num_sliding_layers, spec.num_linear_attn_layers,
           spec.linear_state_bytes_per_layer, spec.sliding_window, spec.kv_lora_rank,
           spec.qk_rope_head_dim, spec.num_kv_heads, spec.head_dim) < 0:
        raise ValueError('negative architecture dimension')
    if not math.isfinite(vram_gib) or vram_gib <= 0 or not 0.1 <= gpu_memory_utilization <= 0.99:
        raise ValueError('invalid_vram_or_utilization')
    if prompt_tokens < 0 or vision_tokens < 0 or output_tokens <= 0:
        raise ValueError('invalid_token_budget')
    if not math.isfinite(shared_prefix_ratio) or not 0.0 <= shared_prefix_ratio <= 1.0:
        raise ValueError('invalid_shared_prefix_ratio')
    if block_size <= 0:
        raise ValueError('invalid_block_size')
    if lora_rank < 0:
        raise ValueError('invalid_lora_rank')
    if lora_slots < 1:
        raise ValueError('invalid_lora_slots')
    if not math.isfinite(cuda_graph_reserve_gib) or cuda_graph_reserve_gib < 0.0:
        raise ValueError('invalid_cuda_graph_reserve_gib')

    w_dtype = (weight_dtype or spec.default_weight_dtype).lower()
    k_dtype = (kv_dtype or spec.default_kv_dtype).lower()
    if w_dtype not in DTYPE_BYTES or k_dtype not in DTYPE_BYTES:
        raise ValueError('unsupported_dtype')

    usable_gib = vram_gib * gpu_memory_utilization
    weight_bytes = spec.params_billions * 1e9 * DTYPE_BYTES[w_dtype] + weight_delta_bytes
    if not math.isfinite(weight_bytes) or weight_bytes < 0:
        raise ValueError('invalid_weight_bytes')
    weights_gib = weight_bytes / (1024 ** 3)

    # Scale LoRA adapter memory with layer count, hidden size, rank, and slot count
    attention = spec.num_full_attn_layers + spec.num_sliding_layers
    total_layers = max(1, attention + spec.num_linear_attn_layers)
    hidden = spec.hidden_size if spec.hidden_size > 0 else max(
        1024, spec.num_kv_heads * spec.head_dim * 2,
    )
    if lora_rank > 0:
        # 7 adapted linear projections/layer * 2 (A+B) * hidden * rank * 2B (BF16) * 1.25 padding
        lora_bytes = total_layers * 14 * hidden * lora_rank * lora_slots * 2 * 1.25
        lora_gib = lora_bytes / (1024 ** 3)
    else:
        lora_gib = 0.0

    vision_act_gib = 0.45 if (vision_tokens > 0 and spec.vision_encoder_params_b > 0) else 0.0
    runtime_overhead_gib = cuda_graph_reserve_gib + lora_gib + vision_act_gib
    kv_pool_gib = max(0.0, usable_gib - weights_gib - runtime_overhead_gib)

    # Exact KV bytes/token: DeepSeek MLA latent cache vs standard GQA K+V tensors
    if spec.kv_lora_rank > 0:
        kv_bytes_per_token = int(
            attention
            * (spec.kv_lora_rank + spec.qk_rope_head_dim)
            * DTYPE_BYTES[k_dtype]
        )
    else:
        kv_bytes_per_token = int(
            2 * attention * spec.num_kv_heads * spec.head_dim * DTYPE_BYTES[k_dtype]
        )
    linear_state_bytes = spec.num_linear_attn_layers * spec.linear_state_bytes_per_layer
    linear_state_mib = linear_state_bytes / (1024 ** 2)

    seq_tokens = prompt_tokens + vision_tokens + output_tokens
    shared_prompt = int((prompt_tokens + vision_tokens) * shared_prefix_ratio)
    unique_tokens = max(1, seq_tokens - shared_prompt)

    # Account for PagedAttention block rounding AND reserve 1 shared prefix copy before dividing!
    shared_paged_tokens = (
        int(math.ceil(shared_prompt / block_size) * block_size) if shared_prompt > 0 else 0
    )
    paged_tokens = int(math.ceil(unique_tokens / block_size) * block_size)
    full_paged_tokens = int(math.ceil(seq_tokens / block_size) * block_size)

    shared_paged_mib = (shared_paged_tokens * kv_bytes_per_token) / (1024 ** 2)
    kv_mib_per_seq = (paged_tokens * kv_bytes_per_token) / (1024 ** 2)
    # Full-sequence upper bound for shared prefix layouts. For private sequences
    # use the block-rounded local cache under an evicting sliding-window engine.
    if spec.num_sliding_layers and spec.sliding_window and not shared_prompt:
        window_pages = math.ceil(spec.sliding_window / block_size)
        saved = max(0, paged_tokens - block_size * window_pages)
        local_bytes = kv_bytes_per_token * spec.num_sliding_layers / attention
        kv_mib_per_seq -= saved * local_bytes / 2**20
    mem_mib_per_seq = kv_mib_per_seq + linear_state_mib
    kv_pool_mib = kv_pool_gib * 1024.0
    remaining_kv_pool_mib = kv_pool_mib - shared_paged_mib

    if remaining_kv_pool_mib < 0.0 or mem_mib_per_seq <= 0.0:
        max_conc = 0
    else:
        max_conc = int(remaining_kv_pool_mib // mem_mib_per_seq)

    unshared_mib = (full_paged_tokens * kv_bytes_per_token) / (1024 ** 2)
    if max_conc >= 1 and shared_paged_mib > 0.0:
        prefix_savings_mib = max(
            0.0, (max_conc * unshared_mib) - (shared_paged_mib + max_conc * kv_mib_per_seq),
        )
    else:
        prefix_savings_mib = 0.0

    warnings: list[str] = []
    if spec.num_sliding_layers:
        capped = spec.sliding_window and not shared_prompt
        warnings.append('assumes_sliding_window_eviction' if capped
                        else 'sliding_full_context_upper_bound')
    if kv_pool_gib <= 0.5:
        warnings.append('insufficient_kv_headroom_consider_quantization_or_shorter_context')
    if shared_paged_mib > kv_pool_mib and shared_paged_mib > 0.0:
        warnings.append('shared_prefix_exceeds_kv_pool_oom_risk')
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
        shared_prefix_mib=round(shared_paged_mib, 3),
        lora_overhead_gib=round(lora_gib, 4),
        arch_family=spec.arch_family,
    )


def compare_model_matrix(
    presets_or_specs: Iterable[str | ModelArchSpec] = MATRIX_MODELS, *,
    vram_gib: float, seq_tokens: int, kv_dtype: str = 'bf16', weight_dtype: str = 'bf16',
    fp32_vision: bool = False,
) -> list[dict[str, Any]]:
    """Plan total sequence tokens on one device. All experts remain resident.

    KV bytes/token denotes the pre-window slope. Vision parameter counts and model
    totals are estimates. The matrix uses HF dimensions for the Qwen 4B string key.
    """
    if type(seq_tokens) is not int or seq_tokens < 1 or weight_dtype not in DTYPE_BYTES:
        raise ValueError('invalid matrix budget or dtype')
    rows = []
    for item in presets_or_specs:
        if isinstance(item, str):
            key = 'qwen35-4b-hf' if item == 'qwen35-4b' else item
            if key not in PRESETS:
                raise ValueError(f'unknown model {item}')
            spec = PRESETS[key]
        else:
            spec = item
            key = spec.name
        delta = round(spec.vision_encoder_params_b * 1e9) * (4 - DTYPE_BYTES[weight_dtype])
        vision = int(spec.vision_encoder_params_b > 0 and seq_tokens > 1)
        plan = plan_capacity(
            spec, vram_gib=vram_gib, prompt_tokens=seq_tokens - vision - 1,
            vision_tokens=vision, output_tokens=1, kv_dtype=kv_dtype, weight_dtype=weight_dtype,
            weight_delta_bytes=delta if fp32_vision else 0,
        )
        state = plan.linear_state_mib_per_seq
        if plan.kv_pool_gib <= 0:
            limit = 'resident_moe_weights' if spec.num_local_experts else 'weights_and_reserve'
        elif state * 2 >= plan.memory_mib_per_seq:
            limit = 'recurrent_state'
        else:
            limit = 'mla_latent_kv' if spec.kv_lora_rank else 'attention_kv'
        rows.append({
            **plan.to_dict(), 'model': item if isinstance(item, str) else spec.name,
            'source': key, 'fp32_vision': fp32_vision, 'fp32_vision_delta_mib': delta / 2**20,
            'bottleneck': limit, 'num_sliding_layers': spec.num_sliding_layers,
            'sliding_window': spec.sliding_window, 'resident_experts': spec.num_local_experts,
            'experts_per_token': spec.num_experts_per_tok,
            'full_context_kv_mib': (
                plan.effective_kv_tokens_per_seq * plan.kv_bytes_per_token / 2**20
            ),
        })
    return rows
