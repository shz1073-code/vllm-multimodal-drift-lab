# Changelog

## 1.0.0 (2026-12-30)

- Released the stable 1.0 API for serving diagnostics, reversible precision guards and model capacity planning.
- Added a seven-family HF matrix with sliding KV, recurrent state and resident expert accounting.
- Added empirical and confidence-bounded margin routing, a packaged V9 replay and held-out RTX 4090 results.
- Preserved legacy planner capacity. Use `qwen35-4b-hf` for the 32-value-head configuration.

## 0.9.0 (2026-12-30)

- Added `inspect_vision_modules`, a reversible `fp32_vision_guard` for eager inference, and a CPU-only precision planner.
- Updated Qwen3.5-4B vision weight accounting and the Hugging Face BF16 config parser.
- Documented the 64-clip RTX 4090 guard measurement, including throughput and peak allocation costs.

## v0.8.0 (2026-12-29)
- **Focused Serving Package & Clean Packaging**:
  - Removed misplaced fluoroscopy vision modules (`mm_drift_lab/vision/`) and off-topic vision PNG assets so the package stays 100% focused on multimodal LLM serving stability.
  - Moved RTX 4090 `split_k=1` Triton SHRINK JSON into `mm_drift_lab/configs/vllm_lora_splitk1_4090/` with `[tool.setuptools.package-data]` and `importlib.resources` resolution for out-of-tree `.whl` installs.
  - Added PEP 561 `mm_drift_lab/py.typed`, `mm_drift_lab/__main__.py`, and unified top-level exports in `mm_drift_lab/__init__.py`.
- **Evergreen Serving Stability Mechanisms**:
  - Added `mm_drift_lab/serving/causal_dissector.py` (`ProbeBackend`, `CausalDriftDissector`, `SyntheticHybridBackend`, `analyze_receipts`) and CLI commands `dissect-demo` and `analyze-receipts`.
  - Added `mm_drift_lab/serving/stability_router.py` (`StabilityRouter`, `ServingPolicyProfile`, `StabilityConstraint`, `pareto_frontier`) and CLI command `route-plan`.
  - Upgraded `kv_planner.py` with `spec_from_hf_config` (GQA, hybrid linear, DeepSeek MLA, MoE, VLM), FP32 recurrent state accounting, shared-prefix OOM reservation, and `--model`/`--vram-gb`/`--hf-config` CLI flags.
  - Upgraded `sse_bench.py` with HTTP/1.1 `Transfer-Encoding: chunked`, `reasoning_content`/`tool_calls` deltas, `stream_options.include_usage`, open-loop Poisson `--qps` arrivals, and multimodal base64 payloads.
  - Hardened `vllm_worker.py` (HTTP 400 on missing/corrupt images, chunked POST body limits, repeatable `--adapter` multi-LoRA `max_loras` sizing, zero module-global mutation).
  - Reconciled `rtx4090_reference_matrix()` to exact concurrency-4 measurements and added schema-agnostic `compare_structured_outputs()`.

## v0.7.0 (2026-12-27)
- Added V7-3 single-factor causal drift dissection & precision attribution on `Qwen3.5-4B` (`docs/v7_qwen_hybrid_drift_causal.md`, `assets/v7_qwen_hybrid_drift_causal.png`):
  - Separated `R1_parity` (`0.000%`), `F3a_cache_full` (`0.000%`), `F1_ident/distinct_b4` (`4.84%`), `F2_leftpad31` (`5.04%`), `F3b_split_cache` (`5.13%`), and `V2_vision_only` (`10.44%`, `66.7%` Top-1) across `N = 24` dev videos spanning 7 unseen rigs.
  - Falsified Gated-DeltaNet chunk-vs-recurrent state drift (`1.17e-6..1.91e-6` state rel-L2 on identical inputs; `P6` sequential recurrence costs `9.15x` latency) and demonstrated full-FP32 closure (`0.0005%–0.0034%`, `100%` Top-1).

## v0.6.0 (2026-12-26)
- Added 32-layer Hugging Face Transformers BF16 SDPA reference drift profile of `Qwen3.5-4B` (`assets/v6_p3_verifier_grad_and_qwen32l.png`).

## v0.5.0 (2026-12-23)
- Added `kv_planner.py` (`kv-plan` CLI) and zero-dependency async `sse_bench.py` (`bench` and `bench-demo` CLI).

## v0.2.0 (2026-12-08)
- Initial public release: RTX 4090 `split_k=1` Triton SHRINK config & GPU buffer audit RPC, and 2x2 continuous-batching vs. prefix-caching drift attribution.
