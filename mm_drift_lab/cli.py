"""CLI for split_k audits, KV planning, SSE benching, causal dissection, and stability routing."""
from __future__ import annotations

import argparse
import asyncio
from importlib import resources
import json
from pathlib import Path

from mm_drift_lab.serving.adaptive_precision import adaptive_precision_demo
from mm_drift_lab.serving.kv_planner import compare_model_matrix
from mm_drift_lab.serving.audit_vllm_lora import validate_tuned_shrink_json
from mm_drift_lab.serving.causal_dissector import (
    CAPABILITY_LEVELS,
    CausalDriftDissector,
    SyntheticHybridBackend,
    analyze_receipts,
)
from mm_drift_lab.serving.drift_attribution import rtx4090_reference_matrix
from mm_drift_lab.serving.kv_planner import PRESETS, plan_capacity, spec_from_hf_config
from mm_drift_lab.serving.selective_precision import estimate_selective_precision_cost
from mm_drift_lab.serving.sse_bench import run_offline_bench_demo, run_sse_benchmark
from mm_drift_lab.serving.stability_router import (
    ServingPolicyProfile,
    StabilityConstraint,
    StabilityRouter,
    default_rtx4090_policy_profiles,
)

_SHRINK_REL_PATH = 'configs/vllm_lora_splitk1_4090/NVIDIA_GeForce_RTX_4090_SHRINK.json'


def audit_packaged_shrink_json() -> dict[str, object]:
    """Load bundled RTX 4090 tuned Triton SHRINK JSON via importlib.resources."""
    res = resources.files('mm_drift_lab').joinpath(_SHRINK_REL_PATH)
    if res.is_file():
        with resources.as_file(res) as path:
            return validate_tuned_shrink_json(path)
    fallback = Path(__file__).resolve().parent / _SHRINK_REL_PATH
    return validate_tuned_shrink_json(fallback)


def run_demo() -> dict[str, object]:
    """Run pure-CPU serving stability demo (split_k audit, 2x2 matrix, KV plan, router)."""
    shrink_audit = audit_packaged_shrink_json()
    kv_plan = plan_capacity(PRESETS['qwen35-4b'], vram_gib=24.0, lora_rank=4).to_dict()
    route_decision = StabilityRouter().select(
        default_rtx4090_policy_profiles(),
        StabilityConstraint(max_drift=0.20, max_vram_gib=16.0),
    ).to_dict()
    return {
        'split_k_config_audit': shrink_audit,
        'rtx4090_2x2_drift': rtx4090_reference_matrix(),
        'kv_capacity_plan_qwen35_4b': kv_plan,
        'stability_router_demo': route_decision,
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog='mm-drift-lab')
    sub = parser.add_subparsers(dest='cmd', required=True)
    sub.add_parser('demo', help='Run pure-CPU split_k audit, KV plan, 2x2 drift, and router demo')

    audit_cmd = sub.add_parser(
        'audit-shrink', help='Verify a vLLM tuned SHRINK JSON uses split_k=1',
    )
    audit_cmd.add_argument(
        'path',
        nargs='?',
        type=Path,
        default=None,
        help='Path to SHRINK JSON (defaults to bundled RTX 4090 split_k=1 config)',
    )

    sub.add_parser('adaptive-precision-demo', help='Replay V9 margin routing and cost crossover')
    matrix = sub.add_parser('matrix-plan', help='Compare seven HF model families')
    matrix.add_argument('--vram-gb', '--vram-gib', type=float, default=80.)
    matrix.add_argument('--seq-tokens', type=int, default=4096)
    matrix.add_argument('--kv-dtype', default='bf16')
    matrix.add_argument('--weight-dtype', default='bf16')
    matrix.add_argument('--fp32-vision', action='store_true')
    precision = sub.add_parser('precision-plan', help='Estimate FP32 vision and KV headroom')
    source = precision.add_mutually_exclusive_group()
    source.add_argument('--model', choices=sorted(PRESETS), default='qwen35-4b')
    source.add_argument('--hf-config', type=Path)
    precision.add_argument('--vram-gb', '--vram-gib', type=float, default=24.0)

    kv_cmd = sub.add_parser(
        'kv-plan', help='Calculate paged KV-cache + hybrid linear-attention capacity plan',
    )
    kv_cmd.add_argument(
        '--preset', '--model', dest='preset', choices=sorted(PRESETS), default='qwen35-4b',
    )
    kv_cmd.add_argument('--hf-config', type=Path, default=None)
    kv_cmd.add_argument('--vram-gib', '--vram-gb', dest='vram_gib', type=float, default=24.0)
    kv_cmd.add_argument('--utilization', type=float, default=0.90)
    kv_cmd.add_argument('--prompt-tokens', type=int, default=512)
    kv_cmd.add_argument('--vision-tokens', type=int, default=448)
    kv_cmd.add_argument('--output-tokens', type=int, default=256)
    kv_cmd.add_argument('--weight-dtype', default=None)
    kv_cmd.add_argument('--kv-dtype', default=None)
    kv_cmd.add_argument('--lora-rank', type=int, default=0)
    kv_cmd.add_argument('--lora-slots', type=int, default=1)
    kv_cmd.add_argument('--shared-prefix-ratio', type=float, default=0.0)
    kv_cmd.add_argument('--cuda-graph-reserve-gib', type=float, default=1.6)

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
    bench_cmd.add_argument('--api-key', default=None)
    bench_cmd.add_argument('--timeout', type=float, default=60.0)
    bench_cmd.add_argument('--qps', type=float, default=None)

    dis_cmd = sub.add_parser(
        'dissect-demo', help='Run offline CPU single-factor causal drift dissection demo',
    )
    dis_cmd.add_argument('--samples', type=int, default=12)
    dis_cmd.add_argument('--seed', type=int, default=20261229)
    dis_cmd.add_argument('--capability', choices=CAPABILITY_LEVELS, default='activations')
    dis_cmd.add_argument('--output', type=Path, default=None)

    route_cmd = sub.add_parser(
        'route-plan', help='Select confidence-bounded serving policy or abstain cleanly',
    )
    route_cmd.add_argument('--profiles', type=Path, default=None)
    route_cmd.add_argument('--max-drift', type=float, default=0.20)
    route_cmd.add_argument('--max-ttft-p95-ms', type=float, default=None)
    route_cmd.add_argument('--max-tpot-p95-ms', type=float, default=None)
    route_cmd.add_argument('--max-vram-gib', type=float, default=None)
    route_cmd.add_argument('--scope', choices=('any', 'request', 'worker'), default='any')
    route_cmd.add_argument('--fail-on-abstain', action='store_true')

    rec_cmd = sub.add_parser(
        'analyze-receipts',
        help='Aggregate causal dissection receipt JSONs (or run synthetic receipt demo if empty)',
    )
    rec_cmd.add_argument('paths', nargs='*', type=Path)

    args = parser.parse_args(argv)
    if args.cmd == 'demo':
        print(json.dumps(run_demo(), indent=2, ensure_ascii=False))
        return
    if args.cmd == 'audit-shrink':
        report = (
            audit_packaged_shrink_json()
            if args.path is None
            else validate_tuned_shrink_json(args.path)
        )
        print(json.dumps(report, indent=2, ensure_ascii=False))
        if not report['all_split_k_one']:
            raise SystemExit(1)
        return
    if args.cmd == 'adaptive-precision-demo':
        print(json.dumps(adaptive_precision_demo(), indent=2, allow_nan=False))
        return
    if args.cmd == 'matrix-plan':
        rows = compare_model_matrix(
            vram_gib=args.vram_gb, seq_tokens=args.seq_tokens, weight_dtype=args.weight_dtype,
            kv_dtype=args.kv_dtype, fp32_vision=args.fp32_vision,
        )
        print(json.dumps({'rows': rows}, indent=2, allow_nan=False))
        return
    if args.cmd == 'precision-plan':
        spec = (spec_from_hf_config(json.loads(args.hf_config.read_text(encoding='utf-8')))
                if args.hf_config else PRESETS[args.model])
        cost = estimate_selective_precision_cost(
            spec, base_dtype=spec.default_weight_dtype, vram_gib=args.vram_gb,
        )
        if cost['drift_reference'] is not None:
            cost['v8_reference'] = cost['drift_reference']
            cost['drift_reference'] = {
                'source': 'V9 RTX 4090 development run against FP32 batch one',
                'clips': 64, 'batch_limit': 4, 'bf16_flips': 4, 'fp32_flips': 0,
                'observed_flip_reduction_pp': 6.25,
                'bf16_clips_per_second': 13.6149, 'guarded_clips_per_second': 10.0198,
            }
        cost['count_source'] = 'HF config estimate' if args.hf_config else 'model preset'
        print(json.dumps(cost, indent=2, allow_nan=False))
        return
    if args.cmd == 'kv-plan':
        if args.hf_config is not None:
            raw_cfg = json.loads(args.hf_config.read_text(encoding='utf-8'))
            spec = spec_from_hf_config(raw_cfg)
        else:
            spec = PRESETS[args.preset]
        plan = plan_capacity(
            spec,
            vram_gib=args.vram_gib,
            gpu_memory_utilization=args.utilization,
            prompt_tokens=args.prompt_tokens,
            vision_tokens=args.vision_tokens,
            output_tokens=args.output_tokens,
            weight_dtype=args.weight_dtype,
            kv_dtype=args.kv_dtype,
            lora_rank=args.lora_rank,
            lora_slots=args.lora_slots,
            shared_prefix_ratio=args.shared_prefix_ratio,
            cuda_graph_reserve_gib=args.cuda_graph_reserve_gib,
        )
        print(json.dumps(plan.to_dict(), indent=2, ensure_ascii=False))
        return
    if args.cmd == 'bench-demo':
        res = run_offline_bench_demo(concurrency=args.concurrency, num_requests=args.requests)
        print(json.dumps(res, indent=2, ensure_ascii=False))
        return
    if args.cmd == 'dissect-demo':
        backend = SyntheticHybridBackend(seed=args.seed, capability=args.capability)
        sample_ids = [f'clip_{i:03d}' for i in range(max(1, args.samples))]
        report = CausalDriftDissector(backend).run(sample_ids)
        if args.output is not None:
            report.save_receipt(args.output)
        print(json.dumps(report.to_dict(), indent=2, ensure_ascii=False))
        return
    if args.cmd == 'route-plan':
        if args.profiles is not None:
            raw = json.loads(args.profiles.read_text(encoding='utf-8'))
            items = raw['profiles'] if isinstance(raw, dict) and 'profiles' in raw else raw
            profiles = [ServingPolicyProfile.from_dict(p) for p in items]
        else:
            profiles = default_rtx4090_policy_profiles()
        scopes = ('request', 'worker') if args.scope == 'any' else (args.scope,)
        constraint = StabilityConstraint(
            max_drift=args.max_drift,
            max_ttft_p95_ms=args.max_ttft_p95_ms,
            max_tpot_p95_ms=args.max_tpot_p95_ms,
            max_vram_gib=args.max_vram_gib,
            allowed_scopes=scopes,
        )
        decision = StabilityRouter().select(profiles, constraint)
        print(json.dumps(decision.to_dict(), indent=2, ensure_ascii=False))
        if args.fail_on_abstain and decision.status == 'ABSTAIN':
            raise SystemExit(1)
        return
    if args.cmd == 'analyze-receipts':
        if args.paths:
            analysis = analyze_receipts(args.paths)
        else:
            backend = SyntheticHybridBackend(seed=20261229, capability='activations')
            receipt = CausalDriftDissector(backend).run([f'clip_{i:03d}' for i in range(8)])
            analysis = analyze_receipts([receipt.to_dict()])
        print(json.dumps(analysis, indent=2, ensure_ascii=False))
        return

    prompts = [f'{args.prompt} (#{i})' for i in range(args.requests)]
    res = asyncio.run(run_sse_benchmark(
        args.url, args.model, prompts,
        concurrency=args.concurrency,
        max_tokens=args.max_tokens,
        ttft_sla_ms=args.ttft_sla_ms,
        tpot_sla_ms=args.tpot_sla_ms,
        api_key=args.api_key,
        timeout_s=args.timeout,
        qps=args.qps,
    ))
    res.pop('traces', None)
    print(json.dumps(res, indent=2, ensure_ascii=False))


if __name__ == '__main__':
    main()
