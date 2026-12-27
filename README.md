# vLLM Multimodal Drift Lab

[![License: Apache-2.0](https://img.shields.io/badge/License-Apache--2.0-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/)
[![CI](https://github.com/shz1073-code/vllm-multimodal-drift-lab/actions/workflows/ci.yml/badge.svg)](https://github.com/shz1073-code/vllm-multimodal-drift-lab/actions)

**Single-GPU AI serving infrastructure toolkit: hybrid KV-cache/linear-state capacity planner, zero-dependency async OpenAI SSE TTFT/TPOT/Goodput benchmarker, `split_k=1` Triton LoRA audits, and 2x2 multimodal drift attribution.**

<p align="center">
  <img src="assets/serving_kv_budget_comparison.png" alt="Single-GPU Hybrid KV Capacity Planner and Serving Infra Workflow" width="100%">
</p>

## What's Inside (`v0.5.0`)

1. **Hybrid KV-Cache & Linear-State Capacity Planner (`mm_drift_lab/serving/kv_planner.py`)**: analytically computes exact paged KV bytes/token, fixed recurrent state for hybrid linear-attention models (e.g., `Qwen3.5-4B`'s 24 linear + 8 full GQA layers), LoRA slot overhead, and vision encoder activation budgets before spinning up a GPU. Flags OOM configs and multimodal LoRA prefix-caching drift risks upfront.
2. **Zero-Dependency Async OpenAI SSE Load Benchmarker (`mm_drift_lab/serving/sse_bench.py`)**: pure-`asyncio` client targeting `/v1/chat/completions` (`stream=True`) that records P50/P95/P99 **TTFT**, **TPOT**, **ITL**, end-to-end latency, aggregate `tok/s`, and **SLA Goodput** — plus a built-in `MockSSEServer` for deterministic CI smoke tests (`bench-demo`).
3. **2x2 Multimodal LoRA Serving Drift Attribution (`mm_drift_lab/serving/drift.py`, `vllm_worker.py`, `audit_vllm_lora.py`)**: custom RTX 4090 `split_k=1` Triton LoRA SHRINK overrides, startup GPU buffer verification RPC, fail-closed HTTP 400 guards against text-only calls on multimodal LoRAs, and factorial drift isolation.

---

## Core Serving Finding (RTX 4090, BF16, `temperature=0`, `seed=42`, `split_k=1`)

When serving a multimodal VLM with LoRA adapters in vLLM, turning on performance flags silently alters structured JSON outputs — even after pinning `temperature=0`, `seed=42`, `mm_processor_cache_gb=0`, and overriding Triton LoRA shrink kernels to `split_k=1`.

<p align="center">
  <img src="assets/serving_drift_2x2.png" alt="2x2 vLLM Serving Drift Attribution and Scaling" width="100%">
</p>

| Config | `max_num_seqs` | `prefix_caching` | Throughput (`req/min`) | Decode (`tok/s`) | Motion-Slot Match | Drift vs. Cell 1 |
|---|---:|---|---:|---:|---:|---|
| **Cell 1 (Deterministic)** | 1 | `False` | 36.5 – 40.8 | 56.4 – 63.1 | **100.0%** | Baseline |
| **Cell 2 (Batch Only)** | 4 | `False` | 93.9 (`2.3x`) | 138.0 | 75.0% | `-25.0 pp` |
| **Cell 3 (Prefix Only)** | 1 | `True` | 41.7 – 46.7 | 61.3 – 68.7 | **25.0%** | **`-75.0 pp` (dominant)** |
| **Cell 4 (Both On)** | 4 | `True` | 127.4 (`3.1x`) | 181.7 | 37.5% | `-62.5 pp` |
| **High-Concurrency Peak** | 8 (`C=8`) | `True` | **178.2 (`4.88x`)** | **259.8** | — | Max throughput |

**Practical takeaway:** **`enable_prefix_caching=True` causes 3x more semantic drift (`-75 pp`) than `max_num_seqs=4` continuous batching (`-25 pp`)**. Keep `--mode deterministic` (`seq=1, prefix=off`) for evals and audits, and expose `--max-sequences` and `--prefix-caching on|off` independently.

### `v0.6.0` Supplement: 32-Layer `Qwen3.5-4B` Transformers Reference Drift Probe

To inspect layer-by-layer numerical behavior independently of vLLM, we instrumented all 32 decoder layers (`24 linear_attention` + `8 full_attention`) of `Qwen3.5-4B` in a **Hugging Face Transformers BF16 SDPA reference probe** across 6 real video trajectories with identical active tokens (*note: this is a Transformers reference observation, not a measured vLLM runtime defect*):

- **Split prefix-cache decode** (`chunk_gated_delta_rule` -> `fused_recurrent_gated_delta_rule`): linear-layer mean rel-L2 `2.27%`, full-layer mean `2.37%`, final `L31` `3.17%`, next-token `KL = 0.00141`, Top-1 preserved `6/6`.
- **Mixed-padding `batch=4` (measured on aligned left-padded row 3)**: linear-layer mean rel-L2 `3.98%`, full-layer mean `4.42%`, final `L31` `8.88%`, next-token `KL = 0.00664` (`Linf = 1.294`), Top-1 preserved `6/6`.

<p align="center">
  <img src="assets/v6_p3_verifier_grad_and_qwen32l.png" alt="Verifier Gradient Alignment and Qwen3.5-4B 32-Layer BF16 Reference Drift Profile" width="100%">
</p>

### `v0.7.0` Causal Dissection: Vision Batching Dominates & Gated-DeltaNet State Is Already FP32 ([full report](docs/v7_qwen_hybrid_drift_causal.md))

Separating every serving factor independently on `Qwen3.5-4B` (Transformers 5.19.0 PyTorch fallback SDPA backend, `N = 24` dev videos across 7 unseen rigs; `N = 12` precision arms; `N = 6` full-FP32 closure; `N = 1` operator replay / local 32-layer injection / latency) falsified our earlier Gated-DeltaNet hypothesis:

<p align="center">
  <img src="assets/v7_qwen_hybrid_drift_causal.png" alt="V7-3 Qwen3.5-4B Single-Factor Causal Drift Dissection and FP32 Closure" width="100%">
</p>

- **Gated-DeltaNet operator myth busted**: replaying `torch_chunk_gated_delta_rule` vs `torch_recurrent_gated_delta_rule` on identical inputs (`L00, L16, L30`) differs by only **`2.60e-7`–`9.48e-6`** output rel-L2 (`1.17e-6`–`1.91e-6` state rel-L2; PyTorch fallback state is already FP32). Forcing sequential recurrence on both paths (`P6`) increases latency **9.15× (`103.2 -> 944.6 ms`)** with minimal drift reduction (`5.32% -> 4.64%`).
- **Vision encoder batching (`V2_vision_only`) is >2× larger than every LM factor**: batching only the BF16 vision encoder (`b=4`, LM `b=1`) yields **`10.44%` final drift (`66.7%` Top-1, `N=24`)**, versus `4.84%–5.13%` (`83.3%–87.5%` Top-1) for LM batching (`F1`), left-padding (`F2`), and split-cache decode (`F3b`), while parity (`R1`) and cache-alloc (`F3a`) controls stay at `0.000%` (`100%` Top-1).
- **Distributed BF16 rounding & FP32 closure**: controlled single-layer injection shows `full_attention` (`0.642%` F1 / `0.329%` F2) injects **1.5×–1.9×** more local error per layer than `linear_attention` (`0.429%` / `0.169%`), while MLP injects `0.393%` under F1 and `0.000%` under F2. Converting only the vision encoder to FP32 cuts visual-embedding batch drift **391× (`4.72% -> 0.012%`)** and achieves **`100%` internal batch Top-1 consistency** (`N=12`, though shifting single-sample logits vs BF16 by `KL = 0.0221`), and full-model FP32 (`N=6`) collapses all five drifts to **`0.0005%–0.0034%` (`100%` Top-1)**. (*All v0.7.0 findings are Transformers fallback observations; fused FLA/vLLM serving latency tradeoffs require separate benchmarking.*)

---

## Try It in 30 Seconds (No GPU Needed)

All capacity planning, SSE load benchmarking (via offline mock server), `split_k=1` JSON audits, drift math, and temporal decoders run on pure CPU:

```bash
git clone https://github.com/shz1073-code/vllm-multimodal-drift-lab.git
cd vllm-multimodal-drift-lab
pip install -e ".[dev]"

# 1. Size paged KV-cache & hybrid recurrent state for 24 GB GPU
python -m mm_drift_lab.cli kv-plan --preset qwen35-4b --vram-gb 24 --kv-dtype fp8 --lora-rank 16

# 2. Run offline async SSE TTFT / TPOT / ITL / SLA Goodput benchmark
python -m mm_drift_lab.cli bench-demo --requests 12 --concurrency 4

# 3. Benchmark a live OpenAI-compatible vLLM endpoint
python -m mm_drift_lab.cli bench --url http://127.0.0.1:8000/v1/chat/completions \
  --model Qwen/Qwen3.5-4B --requests 32 --concurrency 8 --ttft-sla-ms 300 --tpot-sla-ms 35

# 4. Audit Triton LoRA split_k=1 config + run tests
python -m mm_drift_lab.cli audit-shrink configs/vllm_lora_splitk1_4090/NVIDIA_GeForce_RTX_4090_SHRINK.json
pytest tests -q
```

### Launching the GPU vLLM Worker with Startup `split_k=1` RPC Audit

```bash
export VLLM_TUNED_CONFIG_FOLDER="$(pwd)/configs/vllm_lora_splitk1_4090"

# Cell 1: Deterministic reference (fails fast at startup if split_k=1 is not active)
python -m mm_drift_lab.serving.vllm_worker \
  --mode deterministic --max-sequences 1 --prefix-caching off \
  --model-path /path/to/local/vlm --image-root /path/to/allowed/images --port 8770

# Cell 2: 2.3x throughput without prefix-cache drift
python -m mm_drift_lab.serving.vllm_worker \
  --mode throughput --max-sequences 4 --prefix-caching off \
  --model-path /path/to/local/vlm --image-root /path/to/allowed/images --port 8770
```

---

## Frozen-Vision Video Benchmarks (Single RTX 4090)

This repo also bundles the lightweight frozen-vision temporal toolkit extracted from [Interventional-X](https://github.com/shz1073-code/interventional-x):

- **Unsupervised Per-Video Rig Centering** (`mm_drift_lab/vision/rig_centering.py`): stripping static camera background lifts unseen-rig classification Macro-F1 from **44.81% -> 48.81%** (`p = 1.41e-4`, `0.74 GiB` VRAM vs. `8.64 GiB` / `23.26%` for 4B end-to-end LoRA).
- **Long-Video Action Detection**: an ActionFormer-lite 1D multi-scale detector over video-centered frozen features reaches **24.09% `mAP@0.3`**, **10.35% `mAP@0.5` (`2.17x`)**, and **1.63% `mAP@0.7` (`6.52x`)** vs. sliding-window `15.43% / 4.77% / 0.25%`.
- **GRPO Reward-Hacking Diagnostics** (`mm_drift_lab/vision/rl_diagnostics.py`): catches majority-class collapse (`class_5` surge `+5.49 pp`, worst dev F1 `-8.90 pp`) and provides variance-free Dr.GRPO weighting.

<details>
<summary><b>More figures: ActionFormer-lite, 34-point Pareto curve &amp; GRPO reward-hacking curves</b></summary>
<br>
<img src="assets/p3b_actionformer_vs_p1b.png" alt="ActionFormer-lite vs Sliding Window" width="95%">
<br><br>
<img src="assets/accuracy_latency_pareto.png" alt="Accuracy Latency Pareto" width="95%">
<br><br>
<img src="assets/grpo_reward_hacking_curves.png" alt="GRPO Reward Hacking" width="95%">
</details>

## Related AI Infra Repositories

- **[agent-eval-harness](https://github.com/shz1073-code/agent-eval-harness)** — Zero-dependency eval & execution infra: SHA-256 verified `RunLedger`/`ReleaseGate`, contamination firewall, and SQLite WAL `LeaseQueue`.
- **[video-verifier-kit](https://github.com/shz1073-code/video-verifier-kit)** — CPU-first 3-tier video verifier funnel, expected-logit VLM de-saturation, position-bias audit, and GRPO/DPO reward diagnostics.
- **[Interventional-X](https://github.com/shz1073-code/interventional-x)** — Full multimodal fluoroscopy video & medical agent stack.

## License

Apache License 2.0 — see [LICENSE](LICENSE).
