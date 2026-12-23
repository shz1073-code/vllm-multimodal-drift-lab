"""CLI for split_k audits, KV-cache capacity planning, and async SSE goodput benchmarking."""
from __future__ import annotations

import argparse
import asyncio
import json
from pathlib import Path
import numpy as np

from mm_drift_lab.serving.audit_vllm_lora import validate_tuned_shrink_json
from mm_drift_lab.serving.drift_attribution import rtx4090_reference_matrix
from mm_drift_lab.serving.kv_planner import PRESETS, plan_capacity
from mm_drift_lab.serving.sse_bench import run_offline_bench_demo, run_sse_benchmark
from mm_drift_lab.vision.observability_gate import ObservabilityGate


def run_demo() -> dict[str, object]:
    root = Path(__file__).resolve().parents[1]
    shrink_path = root / 'configs/vllm_lora_splitk1_4090/NVIDIA_GeForce_RTX_4090_SHRINK.json'
    shrink_audit = validate_tuned_shrink_json(shrink_path)
    gate = ObservabilityGate()
    frozen_clip = [np.full((32, 32), 100, dtype=np.uint8) for _ in range(16)]
    moving_clip = [np.full((32, 32), 60 + i * 6, dtype=np.uint8) for i in range(16)]
    kv_plan = plan_capacity(PRESETS['qwen35-4b'], vram_gib=24.0, lora_rank=4).to_dict()
    return {
        'split_k_config_audit': shrink_audit,
        'rtx4090_2x2_drift': rtx4090_reference_matrix(),
        'kv_capacity_plan_qwen35_4b': kv_plan,
        'observability_gate_demo': {
            'frozen_clip': gate.check(frozen_clip).to_dict(),
            'moving_clip': gate.check(moving_clip).to_dict(),
        },
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog='mm-drift-lab')
    sub = parser.add_subparsers(dest='cmd', required=True)
    sub.add_parser('demo', help='Run pure-CPU split_k audit, KV plan, 2x2 drift, and gate demo')

    audit_cmd = sub.add_parser(
        'audit-shrink', help='Verify a vLLM tuned SHRINK JSON uses split_k=1',
    )
    audit_cmd.add_argument('path', type=Path)

    kv_cmd = sub.add_parser(
        'kv-plan', help='Calculate paged KV-cache + hybrid linear-attention capacity plan',
    )
    kv_cmd.add_argument('--preset', choices=sorted(PRESETS), default='qwen35-4b')
    kv_cmd.add_argument('--vram-gib', type=float, default=24.0)
    kv_cmd.add_argument('--utilization', type=float, default=0.90)
    kv_cmd.add_argument('--prompt-tokens', type=int, default=512)
    kv_cmd.add_argument('--vision-tokens', type=int, default=448)
    kv_cmd.add_argument('--output-tokens', type=int, default=256)
    kv_cmd.add_argument('--weight-dtype', default=None)
    kv_cmd.add_argument('--kv-dtype', default=None)
    kv_cmd.add_argument('--lora-rank', type=int, default=0)
    kv_cmd.add_argument('--shared-prefix-ratio', type=float, default=0.0)

    bd_cmd = sub.add_parser(
        'bench-demo', help='Run pure-CPU async SSE TTFT/TPOT/ITL/Goodput benchmark on mock server',
    )
    bd_cmd.add_argument('--concurrency', type=int, default=4)
    bd_cmd.add_argument('--requests', type=int, default=12)

    bench_cmd = sub.add_parser(
        'bench', help='Benchmark any OpenAI-compatible SSE /v1/chat/completions endpoint',
    )
    bench_cmd.add_argument('--url', required=True)
    bench_cmd.add_argument('--model', required=True)
    bench_cmd.add_argument('--concurrency', type=int, default=4)
    bench_cmd.add_argument('--requests', type=int, default=16)
    bench_cmd.add_argument('--max-tokens', type=int, default=64)
    bench_cmd.add_argument('--ttft-sla-ms', type=float, default=250.0)
    bench_cmd.add_argument('--tpot-sla-ms', type=float, default=50.0)
    bench_cmd.add_argument('--prompt', default='Summarize this sequence concisely.')

    args = parser.parse_args(argv)
    if args.cmd == 'demo':
        print(json.dumps(run_demo(), indent=2, ensure_ascii=False))
        return
    if args.cmd == 'audit-shrink':
        report = validate_tuned_shrink_json(args.path)
        print(json.dumps(report, indent=2, ensure_ascii=False))
        if not report['all_split_k_one']:
            raise SystemExit(1)
        return
    if args.cmd == 'kv-plan':
        plan = plan_capacity(
            PRESETS[args.preset],
            vram_gib=args.vram_gib,
            gpu_memory_utilization=args.utilization,
            prompt_tokens=args.prompt_tokens,
            vision_tokens=args.vision_tokens,
            output_tokens=args.output_tokens,
            weight_dtype=args.weight_dtype,
            kv_dtype=args.kv_dtype,
            lora_rank=args.lora_rank,
            shared_prefix_ratio=args.shared_prefix_ratio,
        )
        print(json.dumps(plan.to_dict(), indent=2, ensure_ascii=False))
        return
    if args.cmd == 'bench-demo':
        res = run_offline_bench_demo(concurrency=args.concurrency, num_requests=args.requests)
        print(json.dumps(res, indent=2, ensure_ascii=False))
        return
    prompts = [f'{args.prompt} (#{i})' for i in range(args.requests)]
    res = asyncio.run(run_sse_benchmark(
        args.url, args.model, prompts, concurrency=args.concurrency,
        max_tokens=args.max_tokens, ttft_sla_ms=args.ttft_sla_ms, tpot_sla_ms=args.tpot_sla_ms,
    ))
    res.pop('traces', None)
    print(json.dumps(res, indent=2, ensure_ascii=False))


if __name__ == '__main__':
    main()
