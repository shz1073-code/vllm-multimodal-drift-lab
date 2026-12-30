"""Tests for v0.8 evergreen serving mechanisms in vllm-multimodal-drift-lab."""
from __future__ import annotations

import asyncio
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

from mm_drift_lab.serving.causal_dissector import (
    STANDARD_FACTORS,
    CausalDriftDissector,
    SyntheticHybridBackend,
    analyze_receipts,
    logit_kl,
    rel_l2,
)
from mm_drift_lab.serving.drift_attribution import (
    compare_load,
    compare_structured_outputs,
    rtx4090_reference_matrix,
)
from mm_drift_lab.serving.kv_planner import PRESETS, plan_capacity, spec_from_hf_config
from mm_drift_lab.serving.sse_bench import (
    MockSSEServer,
    _validate_url,
    run_sse_benchmark,
)
from mm_drift_lab.serving.stability_router import (
    ServingPolicyProfile,
    StabilityConstraint,
    StabilityRouter,
    default_rtx4090_policy_profiles,
    pareto_frontier,
)


def test_spec_from_hf_config_gqa_hybrid_mla_and_moe() -> None:
    # 1. Standard GQA (Llama-3 style)
    gqa_cfg = {
        'architectures': ['LlamaForCausalLM'],
        'num_hidden_layers': 32,
        'hidden_size': 4096,
        'intermediate_size': 14336,
        'num_attention_heads': 32,
        'num_key_value_heads': 8,
        'vocab_size': 128256,
        'torch_dtype': 'bfloat16',
    }
    gqa = spec_from_hf_config(gqa_cfg)
    assert gqa.num_full_attn_layers == 32 and gqa.num_linear_attn_layers == 0
    assert gqa.num_kv_heads == 8 and gqa.head_dim == 128 and gqa.arch_family == 'gqa'
    assert 7.0 < gqa.params_billions < 9.5

    # 2. Qwen3.5 Hybrid VLM (24 linear + 8 full + vision tower)
    layer_types = ['linear_attention', 'linear_attention', 'linear_attention', 'full_attention'] * 8
    qwen_cfg = {
        'architectures': ['Qwen3_5ForConditionalGeneration'],
        'text_config': {
            'num_hidden_layers': 32,
            'hidden_size': 2560,
            'intermediate_size': 9216,
            'num_attention_heads': 16,
            'num_key_value_heads': 4,
            'head_dim': 256,
            'layer_types': layer_types,
            'linear_num_key_heads': 16,
            'linear_key_head_dim': 128,
            'linear_num_value_heads': 16,
            'linear_value_head_dim': 128,
            'linear_conv_kernel_dim': 4,
            'vocab_size': 151936,
            'torch_dtype': 'bfloat16',
        },
        'vision_config': {'depth': 24, 'hidden_size': 1152, 'intermediate_size': 4304},
    }
    hyb = spec_from_hf_config(qwen_cfg)
    assert hyb.num_full_attn_layers == 8 and hyb.num_linear_attn_layers == 24
    assert hyb.linear_state_bytes_per_layer == 4 * 16 * 128 * 128 + 2 * 4 * (3 * 16 * 128)
    assert hyb.vision_encoder_params_b > 0.2 and hyb.arch_family == 'vlm_hybrid_linear'

    # 3. DeepSeek MLA (kv_lora_rank compresses KV cache dramatically)
    mla_cfg = {
        'architectures': ['DeepseekV3ForCausalLM'],
        'num_hidden_layers': 61,
        'hidden_size': 7168,
        'intermediate_size': 18432,
        'moe_intermediate_size': 2048,
        'num_attention_heads': 128,
        'num_key_value_heads': 128,
        'kv_lora_rank': 512,
        'qk_rope_head_dim': 64,
        'qk_nope_head_dim': 128,
        'v_head_dim': 128,
        'n_routed_experts': 256,
        'n_shared_experts': 1,
        'num_experts_per_tok': 8,
        'first_k_dense_replace': 3,
        'vocab_size': 129280,
        'torch_dtype': 'bfloat16',
    }
    mla = spec_from_hf_config(mla_cfg)
    assert mla.kv_lora_rank == 512 and mla.num_local_experts == 256
    assert mla.arch_family == 'mla_moe'
    mla_plan = plan_capacity(mla, vram_gib=800.0, weight_dtype='fp8', kv_dtype='bf16')
    # MLA KV per token = 61 * (512 + 64) * 2 = 70,272 bytes (far smaller than 128-head GQA!)
    assert mla_plan.kv_bytes_per_token == 61 * (512 + 64) * 2

    # 4. Sparse MoE (Mixtral-8x7B style)
    moe_cfg = {
        'architectures': ['MixtralForCausalLM'],
        'num_hidden_layers': 32,
        'hidden_size': 4096,
        'intermediate_size': 14336,
        'num_attention_heads': 32,
        'num_key_value_heads': 8,
        'num_local_experts': 8,
        'num_experts_per_tok': 2,
        'vocab_size': 32000,
    }
    moe = spec_from_hf_config(moe_cfg)
    assert moe.num_local_experts == 8 and moe.num_experts_per_tok == 2
    assert moe.arch_family == 'gqa_moe' and moe.params_billions > 40.0


def test_kv_planner_shared_prefix_oom_fix_fp32_state_and_lora_scaling() -> None:
    # Shared-prefix OOM prevention: if 1 shared prefix exceeds kv_pool, max_safe_concurrency == 0
    # Llama-3.1-8B BF16 weights ~14.96 GiB + 1.6 GiB overhead => ~5.0 GiB KV pool on 24 GiB GPU.
    # At 128k prompt tokens, 1 shared copy at 0.99 ratio needs ~16 GiB > 5 GiB => MUST be 0!
    oom_plan = plan_capacity(
        PRESETS['llama31-8b'], vram_gib=24.0, prompt_tokens=128_000, vision_tokens=0,
        output_tokens=64, shared_prefix_ratio=0.99,
    )
    assert oom_plan.max_safe_concurrency == 0
    assert 'shared_prefix_exceeds_kv_pool_oom_risk' in oom_plan.warnings

    # shared_prefix_ratio == 1.0 is valid and reserves 1 full prompt+vision copy cleanly
    full_share = plan_capacity(
        PRESETS['qwen35-4b'], vram_gib=24.0, prompt_tokens=512, vision_tokens=448,
        output_tokens=256, shared_prefix_ratio=1.0,
    )
    assert full_share.shared_prefix_mib > 0.0 and full_share.max_safe_concurrency >= 1
    assert full_share.effective_kv_tokens_per_seq == 256

    # Qwen3.5-4B linear state is FP32 (24 * (1 MiB + Conv1D) > 24 MiB)
    assert PRESETS['qwen35-4b'].linear_state_bytes_per_layer == (
        4 * 16 * 128 * 128 + 2 * 4 * (3 * 16 * 128)
    )
    assert full_share.linear_state_mib_per_seq > 24.0

    # LoRA overhead scales with layer count & hidden size
    small_lora = plan_capacity(PRESETS['qwen35-4b'], vram_gib=48.0, lora_rank=16, lora_slots=2)
    big_lora = plan_capacity(PRESETS['qwen25-32b'], vram_gib=80.0, lora_rank=16, lora_slots=2)
    assert big_lora.lora_overhead_gib > small_lora.lora_overhead_gib * 3.0

    # Strict validation guards
    with pytest.raises(ValueError, match='invalid_lora_rank'):
        plan_capacity(PRESETS['qwen35-4b'], lora_rank=-1)
    with pytest.raises(ValueError, match='invalid_lora_slots'):
        plan_capacity(PRESETS['qwen35-4b'], lora_slots=0)
    with pytest.raises(ValueError, match='invalid_cuda_graph_reserve_gib'):
        plan_capacity(PRESETS['qwen35-4b'], cuda_graph_reserve_gib=-0.5)


def test_sse_bench_chunked_reasoning_usage_poisson_and_multimodal() -> None:
    # URL scheme validation and default Host port omission
    with pytest.raises(ValueError, match='invalid_url_scheme_or_host'):
        _validate_url('ftp://127.0.0.1:8000/v1/chat/completions')
    _, _, port80, _, host_hdr = _validate_url('http://api.example.com/v1/chat/completions')
    assert port80 == 80 and host_hdr == 'api.example.com'

    async def _run_chunked_and_poisson() -> tuple[dict[str, object], dict[str, object], object]:
        async with MockSSEServer(
            prefill_ms=8.0, decode_ms=2.0, tokens_per_req=4,
            chunked=True, reasoning_tokens=2, tool_call_events=1,
            include_usage=True, tokens_per_event=3,
        ) as srv:
            url = f'http://127.0.0.1:{srv.port}/v1/chat/completions'
            res_chunked = await run_sse_benchmark(
                url, 'qwen35-4b', ['p0', 'p1', 'p2'], concurrency=2, max_tokens=32,
                ttft_sla_ms=500.0, tpot_sla_ms=100.0,
                image_b64='AAAA',
            )
            last_body = srv.last_request_body
            res_poisson = await run_sse_benchmark(
                url, 'qwen35-4b', ['q0', 'q1', 'q2', 'q3'], concurrency=2, max_tokens=32,
                ttft_sla_ms=500.0, tpot_sla_ms=100.0, qps=120.0, seed=7,
            )
            return res_chunked, res_poisson, last_body

    res_c, res_p, last_body = asyncio.run(_run_chunked_and_poisson())
    assert res_c['requests_ok'] == 3 and res_c['requests_failed'] == 0
    # 2 reasoning + 1 tool_call + 4 content = 7 SSE events/req => 21 events total
    assert res_c['sse_events_total'] == 21
    # Authoritative usage.completion_tokens = 7 * 3 = 21 tokens/req => 63 total
    assert res_c['output_tokens_total'] == 63
    assert 'p99' in res_c['tpot_ms'] and 'time_per_event_ms' in res_c
    # Since 3 tokens arrive per SSE event, TPOT must be strictly smaller than time_per_event
    assert res_c['tpot_ms']['p50'] < res_c['time_per_event_ms']['p50']

    # Verify multimodal image_url payload and stream_options.include_usage were sent
    assert isinstance(last_body, dict)
    assert last_body['stream_options'] == {'include_usage': True}
    msg_content = last_body['messages'][0]['content']
    assert isinstance(msg_content, list) and msg_content[1]['type'] == 'image_url'

    # Open-loop Poisson arrival mode
    assert res_p['arrival_mode'] == 'open_loop_poisson'
    assert res_p['target_qps'] == 120.0 and res_p['requests_ok'] == 4


def test_drift_attribution_reconciled_matrix_guard_and_generic_json() -> None:
    mat = rtx4090_reference_matrix()
    assert mat['sample_design']['unique_request_ids'] == 4
    assert mat['sample_design']['repeats_per_request'] == 4
    assert mat['sample_design']['total_requests_per_cell'] == 16
    cells = mat['cells']
    assert cells['cell1_seq1_prefix_off']['throughput_req_per_min'] == pytest.approx(40.83)
    assert cells['cell2_seq4_prefix_off']['throughput_req_per_min'] == pytest.approx(93.91)
    assert cells['cell2_seq4_prefix_off']['exact_text'] == pytest.approx(0.3125)
    assert cells['cell3_seq1_prefix_on']['throughput_req_per_min'] == pytest.approx(46.73)
    assert cells['cell4_seq4_prefix_on']['throughput_req_per_min'] == pytest.approx(127.42)
    assert cells['cell4_seq4_prefix_on']['exact_text'] == pytest.approx(0.4375)

    # Guard against non-dict right.get(entity) (must not raise AttributeError)
    ref = {'rows': [{'request_id': 'r1', 'repeat': 0, 'adapter_id': 'a1', 'text': 'x',
                     'structured': {'catheter': {'motion': 'static'}}}]}
    cand_bad = {'rows': [{'request_id': 'r1', 'repeat': 0, 'adapter_id': 'a1', 'text': 'y',
                          'structured': {'catheter': None}}]}
    out = compare_load(ref, cand_bad)
    assert out['slot_match'] == 0.0 and out['slot_denominator'] == 1

    # Generic nested JSON comparison (finance/tool-call schema, zero medical keys)
    left = {'order': {'id': 7, 'status': 'filled'}, 'fills': [{'qty': 10, 'px': 100.5}]}
    right = {'order': {'id': 7, 'status': 'cancelled'}, 'fills': [{'qty': 10, 'px': 100.5}]}
    cmp = compare_structured_outputs(left, right, slot_paths=['order.status', 'fills[0].qty'])
    assert cmp['slot_matched'] == 1 and cmp['slot_total'] == 2
    assert cmp['leaf_matched'] == 3 and cmp['leaf_total'] == 4
    assert cmp['mismatched_paths'][0]['path'] == 'order.status'


def test_causal_dissector_capabilities_receipts_and_stability_router(tmp_path: Path) -> None:
    # Verify exact metric edge cases
    assert rel_l2(np.array([3.0, 4.0]), np.array([3.0, 4.0])) == 0.0
    assert logit_kl(np.array([1.0, 2.0, 3.0]), np.array([1.0, 2.0, 3.0])) == pytest.approx(0.0)

    sample_ids = [f's{i}' for i in range(10)]
    # Full activation capability identifies V2_vision_batch as dominant and verifies FP32 closure
    rep = CausalDriftDissector(SyntheticHybridBackend(seed=11, capability='activations')).run(
        sample_ids,
    )
    assert set(STANDARD_FACTORS).issubset(set(rep.factors))
    assert rep.dominant_factor == 'V2_vision_batch'
    assert rep.factors['R1_parity'].median_rel_l2 == pytest.approx(0.0)
    assert rep.factors['P_precision'].median_rel_l2 is not None
    assert rep.factors['P_precision'].median_rel_l2 < 1e-3
    loc = rep.factors['L_local_injection'].layer_family_local_rel_l2
    assert loc['full_attention'] > loc['linear_attention'] > loc['mlp']

    # Blackbox capability degrades cleanly with None for activation/logit fields
    rep_bb = CausalDriftDissector(SyntheticHybridBackend(seed=11, capability='blackbox')).run(
        sample_ids,
    )
    assert rep_bb.factors['F1_batch'].median_rel_l2 is None
    assert rep_bb.factors['F1_batch'].median_logit_kl is None

    # Save receipt and analyze
    receipt_path = tmp_path / 'receipt.json'
    rep.save_receipt(receipt_path)
    analysis = analyze_receipts([receipt_path])
    assert analysis['parity_control_passed'] is True
    assert analysis['dominant_factor'] == 'V2_vision_batch'
    assert analysis['precision_closure_verified'] is True

    # StabilityRouter selection, unverified rejection, Pareto frontier, and ABSTAIN
    profiles = default_rtx4090_policy_profiles() + [
        ServingPolicyProfile(
            policy_id='unverified_turbo', deployment_scope='worker',
            goodput_lcb=500.0, drift_ucb=0.01, ttft_p95_ms=20.0, tpot_p95_ms=5.0,
            peak_vram_gib=8.0, verified=False,
        ),
    ]
    router = StabilityRouter()
    # Strict drift bound 0.20 selects deterministic worker and rejects unverified_turbo
    dec = router.select(profiles, StabilityConstraint(max_drift=0.20, max_vram_gib=16.0))
    assert dec.status == 'SELECTED'
    assert dec.selected_policy_id == 'worker_deterministic_seq1_prefix_off'
    unv_audit = next(a for a in dec.audits if a.policy_id == 'unverified_turbo')
    assert unv_audit.feasible is False and 'profile_unverified' in unv_audit.violations

    # Pareto frontier excludes dominated Cell 3 (prefix-only)
    front_ids = [p.policy_id for p in pareto_frontier(profiles, verified_only=True)]
    assert 'worker_prefix_seq1_prefix_on' not in front_ids
    assert 'worker_deterministic_seq1_prefix_off' in front_ids
    assert 'worker_throughput_seq4_prefix_on' in front_ids

    # Impossible constraint triggers clean ABSTAIN with exact violation reasons
    abstain = router.select(profiles, StabilityConstraint(max_drift=0.01, max_vram_gib=10.0))
    assert abstain.status == 'ABSTAIN'
    assert abstain.selected_policy_id is None
    assert all(not a.feasible and len(a.violations) >= 1 for a in abstain.audits)


def test_cli_new_flags_and_subcommands(tmp_path: Path) -> None:
    # --vram-gb alias + --hf-config on kv-plan
    hf_path = tmp_path / 'config.json'
    hf_path.write_text(json.dumps({
        'architectures': ['LlamaForCausalLM'],
        'num_hidden_layers': 16, 'hidden_size': 2048,
        'num_attention_heads': 16, 'num_key_value_heads': 4, 'vocab_size': 32000,
    }), encoding='utf-8')
    kv_out = subprocess.check_output(
        [sys.executable, '-m', 'mm_drift_lab.cli', 'kv-plan',
         '--vram-gb', '24', '--hf-config', str(hf_path)],
        text=True,
    )
    kv_data = json.loads(kv_out)
    assert kv_data['vram_gib'] == 24.0 and kv_data['max_safe_concurrency'] > 0

    # dissect-demo + analyze-receipts
    rec_path = tmp_path / 'cli_receipt.json'
    dis_out = subprocess.check_output(
        [sys.executable, '-m', 'mm_drift_lab.cli', 'dissect-demo',
         '--samples', '6', '--output', str(rec_path)],
        text=True,
    )
    assert json.loads(dis_out)['dominant_factor'] == 'V2_vision_batch'
    ana_out = subprocess.check_output(
        [sys.executable, '-m', 'mm_drift_lab.cli', 'analyze-receipts', str(rec_path)],
        text=True,
    )
    assert json.loads(ana_out)['precision_closure_verified'] is True

    # route-plan SELECTED and ABSTAIN
    rp_sel = json.loads(subprocess.check_output(
        [sys.executable, '-m', 'mm_drift_lab.cli', 'route-plan', '--max-drift', '0.20'],
        text=True,
    ))
    assert rp_sel['status'] == 'SELECTED'
    rp_abs = json.loads(subprocess.check_output(
        [sys.executable, '-m', 'mm_drift_lab.cli', 'route-plan', '--max-drift', '0.01'],
        text=True,
    ))
    assert rp_abs['status'] == 'ABSTAIN'


def test_round15_p0_p1_regressions(tmp_path: Path) -> None:
    from mm_drift_lab.serving.vllm_worker import prepare_messages

    # P0-3: SyntheticHybridBackend blackbox precision closure must verify True with 0 schema diff
    bb_backend = SyntheticHybridBackend(capability='blackbox', seed=2026)
    bb_receipt = CausalDriftDissector(bb_backend).run(
        [f's-{i}' for i in range(10)],
        factors=('R1_parity', 'F1_batch', 'V2_vision_batch', 'P_precision'),
    )
    assert bb_receipt.factors['P_precision'].schema_disagreement_rate == 0.0
    assert bb_receipt.factors['P_precision'].exact_text_rate == 1.0
    assert analyze_receipts([bb_receipt.to_dict()])['precision_closure_verified'] is True

    # P1-8: sliding_attention is NOT linear state; Nemotron-H '-'/'E' patterns parse cleanly
    gemma_spec = spec_from_hf_config({
        'architectures': ['Gemma2ForCausalLM'],
        'num_hidden_layers': 28, 'hidden_size': 3072,
        'num_attention_heads': 16, 'num_key_value_heads': 8, 'head_dim': 256,
        'layer_types': ['sliding_attention', 'full_attention'] * 14,
    })
    assert gemma_spec.num_linear_attn_layers == 0 and gemma_spec.num_full_attn_layers == 28

    nemo_spec = spec_from_hf_config({
        'architectures': ['NemotronHForCausalLM'],
        'num_hidden_layers': 10, 'hidden_size': 4096,
        'num_attention_heads': 32, 'num_key_value_heads': 8,
        'hybrid_override_pattern': 'M-M-M*M-E-',
    })
    assert nemo_spec.num_full_attn_layers == 1 and nemo_spec.num_linear_attn_layers == 4

    # P1-6: non-dict content part raises ValueError (HTTP 400), never AttributeError (HTTP 500)
    with pytest.raises(ValueError, match='invalid_content_part'):
        prepare_messages([{'role': 'user', 'content': ['not-a-dict']}], tmp_path)
