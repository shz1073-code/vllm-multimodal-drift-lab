# Changelog

## v0.7.0 (2026-12-27)
- Added V7-3 single-factor causal drift dissection & precision attribution on `Qwen3.5-4B` (Transformers 5.19.0 PyTorch fallback SDPA backend, `docs/v7_qwen_hybrid_drift_causal.md`, `assets/v7_qwen_hybrid_drift_causal.png`):
  - Separates `R1_parity` (`0.000%`), `F3a_cache_full` (`0.000%`), `F1_ident/distinct_b4` (`4.84%`), `F2_leftpad31` (`5.04%`), `F3b_split_cache` (`5.13%`), and **`V2_vision_only` (`10.44%`, `66.7%` Top-1)** across `N = 24` dev videos spanning 7 unseen rigs.
  - Falsifies Gated-DeltaNet chunk-vs-recurrent state drift (`1.17e-6..1.91e-6` state rel-L2 on identical inputs; `P6` sequential recurrence costs `9.15×` latency for minimal drift reduction) and shows `full_attention` injects `1.5×–1.9×` more local error per layer than `linear_attention` (`N = 1`, 32 layers).
  - Benchmarks reversible precision arms `P0..P7` (`N = 12`), FP32 vision encoder (`-391×` embedding drift, `100%` internal batch Top-1 consistency, `0.0221` KL vs BF16 single-sample reference), and full-model FP32 causal closure (`0.0005%–0.0034%`, `100%` Top-1, `N = 6`).

## v0.6.0 (2026-12-26)
- Added 32-layer Hugging Face Transformers BF16 SDPA reference drift profile of `Qwen3.5-4B` (`24 linear_attention` + `8 full_attention` layers, `assets/v6_p3_verifier_grad_and_qwen32l.png`): across 6 real video trajectories with identical active tokens, split prefix-cache decode yields `3.17%` final-layer relative L2 drift (`KL=0.00141`, Top-1 `6/6`) and mixed-padding `batch=4` (row 3) yields `8.88%` final-layer relative L2 drift (`KL=0.00664`, `Linf=1.294`, Top-1 `6/6`), clearly separated from vLLM runtime measurements.

## v0.5.0 (2026-12-23)
- **Hybrid KV-Cache & Linear-State Capacity Planner (`mm_drift_lab/serving/kv_planner.py`)**: analytical paged KV-cache, hybrid linear-attention recurrent state (`qwen35-4b`, `qwen25-vl-7b`, `llama31-8b`, `qwen25-32b`), LoRA, and vision activation planner (`kv-plan` CLI).
- **Zero-Dependency Async OpenAI SSE Benchmarker (`mm_drift_lab/serving/sse_bench.py`)**: pure-`asyncio` streaming load generator measuring P50/P95/P99 TTFT, TPOT, ITL, E2E latency, aggregate `tok/s`, and SLA Goodput, plus deterministic offline `MockSSEServer` (`bench` and `bench-demo` CLI).
- Added unit tests (`tests/test_serving_infra.py`) and CI smoke checks for `kv-plan` and `bench-demo`.

## v0.4.0 (2026-12-09)
- Added `mm_drift_lab/vision/rig_centering.py` (unsupervised per-video static-background centering) and verified Phase 3 benchmarks: unseen-rig Macro-F1 **44.81% -> 48.81%** (`p=1.41e-4`) and ActionFormer-lite long-video `mAP@0.3` **15.43% -> 24.09%**, `mAP@0.5` **4.77% -> 10.35% (2.17x)**, `mAP@0.7` **0.25% -> 1.63% (6.52x)**.

## v0.3.0 (2026-12-09)
- Added `mm_drift_lab/vision/rl_diagnostics.py` (Dr.GRPO variance-free advantage weighting,
  inverse-frequency class weights, and majority-class reward-hacking detector) plus verified
  5-arm GRPO/DPO curves (`assets/grpo_reward_hacking_curves.png`).
- Added `mm_drift_lab/vision/boundary_refiner.py` (multi-scale waterfall decoder + unsupervised
  feature-change snapping ablation module) and unit tests.

## v0.2.0 (2026-12-08)
- Initial public release: RTX 4090 `split_k=1` Triton SHRINK config & GPU buffer audit RPC,
  2x2 continuous-batching vs. prefix-caching drift attribution, and frozen-vision temporal Pareto.
