"""Unit tests for hybrid KV-cache capacity planner and async SSE goodput benchmarker."""
from __future__ import annotations

import asyncio
import json
import subprocess
import sys

import pytest

from mm_drift_lab.serving.kv_planner import PRESETS, plan_capacity
from mm_drift_lab.serving.sse_bench import (
    MockSSEServer,
    RequestTrace,
    run_offline_bench_demo,
    run_sse_benchmark,
    summarize_traces,
)


def test_kv_planner_hybrid_vs_full_attention() -> None:
    qwen35 = plan_capacity(
        PRESETS['qwen35-4b'], vram_gib=24.0, prompt_tokens=512, vision_tokens=448,
        output_tokens=256, lora_rank=4, shared_prefix_ratio=0.5,
    )
    assert qwen35.kv_pool_gib > 8.0
    assert qwen35.linear_state_mib_per_seq > 0.0
    assert qwen35.max_safe_concurrency >= 8
    assert 'multimodal_lora_prefix_cache_drift_risk_use_deterministic_mode_for_audits' in (
        qwen35.warnings
    )

    # Full-attention 32B in BF16 does not fit on 24 GiB, INT4 fits cleanly
    bf16_32b = plan_capacity(PRESETS['qwen25-32b'], vram_gib=24.0, weight_dtype='bf16')
    int4_32b = plan_capacity(PRESETS['qwen25-32b'], vram_gib=24.0, weight_dtype='int4')
    assert bf16_32b.max_safe_concurrency == 0
    assert int4_32b.max_safe_concurrency >= 1

    # FP8 KV cache roughly halves kv_bytes_per_token vs BF16
    fp8_kv = plan_capacity(PRESETS['llama31-8b'], vram_gib=24.0, kv_dtype='fp8')
    bf16_kv = plan_capacity(PRESETS['llama31-8b'], vram_gib=24.0, kv_dtype='bf16')
    assert fp8_kv.kv_bytes_per_token * 2 == bf16_kv.kv_bytes_per_token
    assert fp8_kv.max_safe_concurrency > bf16_kv.max_safe_concurrency

    with pytest.raises(ValueError, match='unsupported_dtype'):
        plan_capacity(PRESETS['qwen35-4b'], kv_dtype='int3')


def test_sse_benchmark_real_local_socket_and_sla_goodput() -> None:
    async def _run() -> dict[str, object]:
        async with MockSSEServer(prefill_ms=10.0, decode_ms=2.0, tokens_per_req=8) as srv:
            url = f'http://127.0.0.1:{srv.port}/v1/chat/completions'
            return await run_sse_benchmark(
                url, 'test-model', [f'p{i}' for i in range(6)],
                concurrency=3, max_tokens=8, ttft_sla_ms=500.0, tpot_sla_ms=100.0,
            )

    res = asyncio.run(_run())
    assert res['requests_total'] == 6
    assert res['requests_ok'] == 6
    assert res['requests_failed'] == 0
    assert res['output_tokens_total'] == 48
    assert res['ttft_ms']['p50'] > 0.0
    assert res['tpot_ms']['p50'] > 0.0
    assert res['sla']['goodput_pass_rate'] == 1.0

    # Verify SLA filtering when TTFT exceeds budget
    traces = [
        RequestTrace(0, True, 200, 40.0, 120.0, 10.0, 9, (10.0,) * 8),
        RequestTrace(1, True, 200, 320.0, 400.0, 10.0, 9, (10.0,) * 8),
        RequestTrace(2, False, 500, 0.0, 15.0, 0.0, 0, (), 'boom'),
    ]
    summary = summarize_traces(traces, wall_seconds=1.0, ttft_sla_ms=100.0, tpot_sla_ms=20.0)
    assert summary['requests_ok'] == 2 and summary['requests_failed'] == 1
    assert summary['sla']['goodput_pass_rate'] == pytest.approx(1 / 3, abs=1e-3)


def test_cli_kv_plan_and_bench_demo() -> None:
    kv_out = subprocess.check_output(
        [sys.executable, '-m', 'mm_drift_lab.cli', 'kv-plan', '--preset', 'qwen35-4b'],
        text=True,
    )
    kv_data = json.loads(kv_out)
    assert kv_data['kv_bytes_per_token'] == 32768
    assert kv_data['max_safe_concurrency'] > 0

    bench_data = run_offline_bench_demo(concurrency=2, num_requests=4)
    assert bench_data['requests_ok'] == 4 and bench_data['output_tokens_total'] == 40
