# Changelog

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
