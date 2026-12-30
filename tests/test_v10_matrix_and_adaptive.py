"""Offline HF config excerpts and independent margin routing checks."""
from __future__ import annotations

import json
import math
import subprocess
import sys

import numpy as np
import pytest

import mm_drift_lab as lab
from mm_drift_lab.serving.adaptive_precision import _upper

QWEN2 = dict(num_hidden_layers=28, hidden_size=3584, num_attention_heads=28,
             num_key_value_heads=4, intermediate_size=18944, vocab_size=152064)
SIGLIP = dict(model_type='siglip_vision_model', hidden_size=1152,
              intermediate_size=4304, num_hidden_layers=26)
CONFIGS = {
    'qwen35-4b': dict(
        model_type='qwen3_5', text_config=dict(
            num_hidden_layers=32, hidden_size=2560, head_dim=256, num_attention_heads=16,
            num_key_value_heads=4, linear_num_key_heads=16, linear_num_value_heads=32,
            linear_key_head_dim=128, linear_value_head_dim=128, linear_conv_kernel_dim=4,
            layer_types=['linear_attention'] * 3 + ['full_attention'],
            full_attention_interval=4, vocab_size=248320, intermediate_size=9216,
            tie_word_embeddings=True,
        ), vision_config=dict(hidden_size=1024, depth=24, intermediate_size=4096),
    ),
    'qwen25-vl-7b': dict(
        **QWEN2, model_type='qwen2_5_vl', sliding_window=32768, use_sliding_window=False,
        vision_config=dict(depth=32, hidden_size=1280, intermediate_size=3420),
    ),
    'llava-onevision-7b': dict(model_type='llava_onevision', text_config=QWEN2,
                              vision_config=SIGLIP),
    'deepseek-v3-mla': dict(
        model_type='deepseek_v3', num_hidden_layers=61, hidden_size=7168,
        num_attention_heads=128, kv_lora_rank=512, qk_rope_head_dim=64, q_lora_rank=1536,
        n_routed_experts=256, n_shared_experts=1, num_experts_per_tok=8,
        first_k_dense_replace=3, intermediate_size=18432, moe_intermediate_size=2048,
        vocab_size=129280,
    ),
    'gemma3-12b': dict(
        model_type='gemma3', text_config=dict(
            num_hidden_layers=48, hidden_size=3840, num_attention_heads=16,
            num_key_value_heads=8, head_dim=256, sliding_window=1024, sliding_window_pattern=6,
            intermediate_size=15360, vocab_size=262208,
        ), vision_config=dict(SIGLIP, num_hidden_layers=27),
    ),
    'llama33-70b': dict(
        model_type='llama', num_hidden_layers=80, hidden_size=8192, num_attention_heads=64,
        num_key_value_heads=8, head_dim=128, intermediate_size=28672, vocab_size=128256,
    ),
    'nemotron-h-8b': dict(
        model_type='nemotron_h', num_hidden_layers=52, hidden_size=4096, attention_head_dim=128,
        num_attention_heads=32, num_key_value_heads=8, ssm_state_size=128, n_groups=8,
        mamba_head_dim=64, mamba_num_heads=128, conv_kernel=4, vocab_size=131072,
        intermediate_size=21504,
        hybrid_override_pattern='M-M-M-M*-M-M-M-M-M*-M-M-M-M-M*-M-M-M-M-M*-M-M-M-M-M-',
    ),
}
CONFIGS['qwen35-4b']['text_config']['layer_types'] *= 8


@pytest.mark.parametrize('key', CONFIGS)
def test_realistic_hf_configs(key: str) -> None:
    spec = lab.spec_from_hf_config(json.loads(json.dumps(CONFIGS[key])))
    preset, parsed = lab.compare_model_matrix([key, spec], vram_gib=80, seq_tokens=4096)
    for field in ('kv_bytes_per_token', 'linear_state_mib_per_seq', 'memory_mib_per_seq',
                  'resident_experts', 'num_sliding_layers'):
        assert preset[field] == parsed[field]
    assert parsed['weights_gib'] == pytest.approx(preset['weights_gib'], rel=.1)
    assert parsed['fp32_vision_delta_mib'] == pytest.approx(preset['fp32_vision_delta_mib'],
                                                           rel=.05)


def test_matrix_and_budget() -> None:
    base = lab.compare_model_matrix(vram_gib=80, seq_tokens=4096)
    guarded = lab.compare_model_matrix(vram_gib=80, seq_tokens=4096, fp32_vision=True)
    assert [r['model'] for r in base] == list(CONFIGS)
    assert base[0]['linear_state_mib_per_seq'] == 49.5
    assert base[0]['fp32_vision_delta_mib'] == 636.1279296875
    assert base[3]['kv_bytes_per_token'] == 70272
    assert base[3]['max_safe_concurrency'] == base[5]['max_safe_concurrency'] == 0
    assert base[3]['bottleneck'] == 'resident_moe_weights'
    assert base[4]['memory_mib_per_seq'] == 576
    assert base[4]['full_context_kv_mib'] == 1536
    assert base[6]['linear_state_mib_per_seq'] == 97.875
    assert lab.PRESETS['qwen35-27b'].num_linear_attn_layers == 48
    for a, b in zip(base, guarded):
        assert b['max_safe_concurrency'] <= a['max_safe_concurrency']
        assert b['weights_gib'] - a['weights_gib'] == pytest.approx(
            a['fp32_vision_delta_mib'] / 1024, abs=.001,
        )
    with pytest.raises(ValueError):
        lab.compare_model_matrix(['missing'], vram_gib=80, seq_tokens=4096)


def test_explicit_sliding_and_shared_upper_bound() -> None:
    local = ['sliding_attention'] * 5 + ['full_attention']
    cfg = dict(CONFIGS['gemma3-12b']['text_config'], layer_types=local * 8)
    spec = lab.spec_from_hf_config(cfg)
    assert (spec.num_sliding_layers, spec.num_full_attn_layers) == (40, 8)
    plan = lab.plan_capacity(spec, prompt_tokens=4096, shared_prefix_ratio=.5)
    assert 'sliding_full_context_upper_bound' in plan.warnings
    row = lab.compare_model_matrix([spec], vram_gib=80, seq_tokens=513)[0]
    assert row['memory_mib_per_seq'] == 528 * 48 * 8 * 256 * 4 / 2**20


def test_crossover_ties_and_held_out() -> None:
    m = np.array([0., .1, .1, .4, .7])
    f = np.array([1, 1, 0, 0, 0])
    p = lab.calibrate_margin_threshold(m, f, fast_sec_per_item=1, safe_sec_per_item=5,
                                       static_sec_per_item=4)
    assert p.esc_crossover == .6 and p.threshold == .1
    assert p.recommended_mode == 'static_fp32_vision_guard'
    router = lab.MarginAdaptivePrecisionRouter(p)
    assert router.route(m).tolist() == [True, True, True, False, False]
    test = router.evaluate(np.array([[5, 1], [1, 1]]), np.array([[0, 1], [0, 1]]))
    assert test.residual_flips == 1 and test.escalations == 1
    assert test.effective_throughput == pytest.approx(1 / 3.5)
    assert test.speedup_vs_static == pytest.approx(4 / 3.5)
    assert test.recommended_mode == p.recommended_mode
    for budget, mode in ((.2, 'two_tier_margin_routed'), (.4, 'fast_bf16')):
        p = lab.calibrate_margin_threshold(m, f, fast_sec_per_item=1, safe_sec_per_item=5,
                                           static_sec_per_item=4, max_flip_rate=budget)
        assert p.recommended_mode == mode


def test_finite_sample_ucb_and_zero_impossibility() -> None:
    assert _upper(64, 0, .05) == pytest.approx(1 - .05 ** (1 / 64))
    m = np.arange(100)
    f = m < 12
    args = dict(fast_sec_per_item=.1, safe_sec_per_item=.2, alpha_conformal=.05)
    p = lab.calibrate_margin_threshold(m, f, **args)
    assert p.ucb_threshold is None and p.empirical_threshold == 11
    assert lab.MarginAdaptivePrecisionRouter(p).route(np.array([1e9])).all()
    p = lab.calibrate_margin_threshold(m, f, max_flip_rate=.1, **args)
    k = p.ucb_error_budget
    cdf = sum(math.comb(100, i) * .1**i * .9**(100 - i) for i in range(k + 1))
    assert cdf <= .05 and cdf + math.comb(100, k + 1) * .1**(k + 1) * .9**(99 - k) > .05
    assert p.ucb_flip_rate <= .1 and p.calibration_residual_flips == k
    assert p.threshold == 11 - k
    assert p.empirical_threshold < p.threshold


@pytest.mark.parametrize('m,f', [([], []), ([1], [2]), ([np.inf], [1]), ([1], [0, 1]),
                                 ([[1]], [[1]]), ([-1], [0])])
def test_invalid_pairs(m: list, f: list) -> None:
    with pytest.raises(ValueError):
        lab.calibrate_margin_threshold(np.array(m), np.array(f), fast_sec_per_item=1,
                                       safe_sec_per_item=2)


def test_demo_clis() -> None:
    cmd = [sys.executable, '-m', 'mm_drift_lab']
    assert len(json.loads(subprocess.check_output(cmd + ['matrix-plan']))['rows']) == 7
    demo = json.loads(subprocess.check_output(cmd + ['adaptive-precision-demo']))
    assert demo['all_fast_flips'] == 4 and demo['held_out']['residual_flips'] == 2
    assert demo['calibration']['esc_crossover'] == pytest.approx(.25490133036)


def test_reject_impossible_cache_dimensions() -> None:
    for key in ('num_key_value_heads', 'head_dim', 'kv_lora_rank'):
        with pytest.raises(ValueError):
            lab.spec_from_hf_config({**QWEN2, key: -1})


def test_empirical_rate_at_decimal_boundary() -> None:
    m = np.arange(100)
    p = lab.calibrate_margin_threshold(m, m < 29, max_flip_rate=.29,
                                       fast_sec_per_item=1, safe_sec_per_item=2)
    assert p.recommended_mode == 'fast_bf16'
    assert p.calibration_residual_flips == 29
