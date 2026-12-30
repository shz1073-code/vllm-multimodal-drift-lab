# vLLM Multimodal Drift Lab

[![License: Apache-2.0](https://img.shields.io/badge/License-Apache--2.0-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/)
[![CI](https://github.com/shz1073-code/vllm-multimodal-drift-lab/actions/workflows/ci.yml/badge.svg)](https://github.com/shz1073-code/vllm-multimodal-drift-lab/actions)

> **Can I accelerate multimodal LLM inference without silently changing behavior?**

`vllm-multimodal-drift-lab` is a pure-CPU-testable serving stability toolkit for vLLM and multimodal VLMs: single-factor causal drift dissection, confidence-bounded stability routing, Hugging Face `config.json` KV-cache & hybrid linear-state planning, and zero-dependency async OpenAI SSE benchmarking.

## Adaptive precision and capacity planning · v1.0.0

![Held-out RTX 4090 speed and flips with seven model capacity estimates](assets/v10_adaptive_precision.png)

We calibrated on 64 Qwen3.5-4B LoRA development clips and held out 64 more
from disjoint rigs and videos. Each layout uses its own FP32 vision batch-one
reference. The uniform layout resizes each temporal slice to 12 × 12 patches.
Compare methods **within each layout** because resizing changes the input.

| RTX 4090 held-out method | Unpadded flips | Clips/s | Uniform flips | Clips/s |
|---|---:|---:|---:|---:|
| FP32 vision, batch 1 | 0/64 | 9.63 | 0/64 | 13.21 |
| Static FP32 vision, batch ≤ 4 | **0/64** | 10.11 | **1/64** | 15.02 |
| Margin routing with live rechecks | 1/64 | **12.72** | 2/64 | **19.78** |
| BF16 vision, batch ≤ 4 | 4/64 | 13.87 | 3/64 | 20.32 |

The empirical rule fit zero calibration flips. It rechecked 4/64 unpadded
and 1/64 uniform clips. Routing was **25.8% faster** than static on unpadded
clips and retained **97.3%** of BF16 throughput at uniform batch four.
The static guard still flipped once at uniform batch four. FP32 vision
alone cannot guarantee identical batched predictions.

Rates include warmed vision and language passes plus routing where applicable.
They exclude preprocessing, positions and setup. Routed rates including setup
and warmups were 11.79 and 18.10 clips/s respectively. The separate offline
`ucb_10pct_policy` used α = 0.05 split across arms. Its nominal upper bound
was 8.401% in each layout, with 1/64 and 2/64 residual flips. That bound
requires iid traffic. The rig-disjoint sample does not establish that assumption.

### Single-device estimates at 80 GiB and 4,096 tokens

| BF16 model | Weights GiB | KV + state MiB/seq | Max sequences |
|---|---:|---:|---:|
| Qwen3.5-4B | 8.456 | 177.5 | 354 |
| Qwen2.5-VL-7B | 15.441 | 224 | 249 |
| LLaVA-OneVision-7B | 14.957 | 224 | 251 |
| Gemma3-12B | 22.724 | 576 | 83 |
| Nemotron-H-8B | 15.646 | 161.875 | 346 |
| DeepSeek-V3 MLA | 1,249.835 | 274.5 | 0 |
| Llama3.3-70B | 131.503 | 1,280 | 0 |

Gemma sliding-window eviction reduces KV from 1,536 to 576 MiB per sequence.
The planner reserves 10% of VRAM plus runtime overhead. Zero indicates
insufficient memory for the resident weights. [Reproduce the estimates](#margin-routing-and-model-planning).

## FP32 vision guard · v0.9.0

![Prediction drift, throughput and peak allocation for three serving cells](assets/v9_fp32_vision_guard.png)

A frozen Qwen3.5-4B with LoRA ran on an RTX 4090 using the same 64 development clips
in each cell. Prediction flips and logit differences use the unhooked FP32 vision
batch-one run as reference. The batch-four limit yielded **1.45 clips per batch**
on average because clips with incompatible shapes were kept separate without padding.

| Vision / LLM batch limit | Flips | Mean absolute logit error | Mean KL | Macro-F1 | Clips/s | Peak MiB |
|---|---:|---:|---:|---:|---:|---:|
| FP32 / 1 | 0/64 | 0 | 0 | 0.23147 | 9.67 | 9,459.9 |
| BF16 / 4 | 4/64 | 0.156827 | 0.004994 | 0.23084 | **13.61** | 9,179.5 |
| Guarded / 4 | **0/64** | 0.048601 | 0.000344 | 0.23147 | **10.02** | 9,817.3 |

The guard cut mean logit error by **69.0%** and mean KL by a factor of **14.5**.
It processed 3.6% more clips/s than the reference and **26.4% fewer than BF16 / 4**.
Peak allocation rose **637.8 MiB** over BF16 / 4. Predicted and measured weight
allocation both rose 636.128 MiB. The guard restored BF16 and left zero hooks.

| Timed pass (seconds) | FP32 / 1 | BF16 / 4 | Guarded / 4 |
|---|---:|---:|---:|
| Vision | 2.8017 | 1.1131 | 2.8076 |
| LLM | 3.8151 | 3.5876 | 3.5798 |

Throughput includes warmed vision and LLM passes and excludes preprocessing,
position setup and guard installation. The 0.2% difference between the two FP32
vision times is a single observation. It does not isolate hook overhead. Zero
observed flips still allowed nonzero logit drift. The earlier V8 timing experiment
below used a separate run and a different embedding transfer path.

<p align="center">
  <img src="assets/v8_serving_causal_dissection.png" alt="Real Qwen3.5-4B Causal Precision x Batching Drift Dissection on RTX 4090" width="100%">
</p>

## Margin routing and model planning

Run `mm-drift-lab adaptive-precision-demo` to replay the recorded V9 margins.
The first 32 clips set the threshold. The remaining 32 are held out by
position. The empirical threshold of 0.00507 left **2/32 flips** on that
second half. The archived aggregate timings give a crossover of **25.49%**.
For serial rechecks the two-tier plan is faster exactly when the fraction
escalated is below `(static_seconds - fast_seconds) / safe_seconds`, with
all costs per item. A cache changes the incremental safe cost. Fixed overhead,
queueing and batch composition can change measured throughput.

~~~python
from mm_drift_lab import calibrate_margin_threshold, MarginAdaptivePrecisionRouter

policy = calibrate_margin_threshold(
    fast_cal, reference_cal, static_logits=guarded_cal,
    fast_sec_per_item=fast_time, safe_sec_per_item=reference_time,
    static_sec_per_item=guarded_time, max_flip_rate=.10, alpha_conformal=.05,
)
router = MarginAdaptivePrecisionRouter(policy)
recheck = router.route(fast_test)
report = router.evaluate(fast_test, reference_test)
~~~

Use independent calibration pairs and evaluate the frozen policy once.
The flip target is marginal disagreement with the reference. The router uses
a [one-sided order statistic](https://www.jmp.com/content/dam/jmp/documents/en/support/jmp162/basic-analysis.pdf#page=85)
and binomial inversion under iid traffic. When comparing a measured static arm
it divides the confidence error between arms. A zero target requires rechecking
everything for a distribution-free guarantee. Omitting `alpha_conformal` selects
an empirical threshold. Without static logits the empirical comparison assumes
the guard matches the reference. The returned mask always describes the two-tier
alternative, even when the recommendation favors static serving.

Run `mm-drift-lab matrix-plan --vram-gb 80 --seq-tokens 4096` with optional
`--fp32-vision`. Totals include resident experts, estimated vision weights,
block-rounded KV and per-sequence recurrent state. Parameter counts are
estimates. The matrix assumes sliding-cache eviction on Gemma and reports
full-context KV alongside it. Shared-prefix plans retain the upper bound.
The [Qwen3.5-4B config](https://huggingface.co/Qwen/Qwen3.5-4B/blob/main/config.json)
uses 32 value heads. The matrix string key uses that shape (49.5 MiB/sequence).
Use `qwen35-4b-hf` in `kv-plan` for the same result. The older `qwen35-4b`
preset there preserves the 16-value-head v0.9 calculation.

Reference configurations include [Qwen2.5-VL](https://huggingface.co/Qwen/Qwen2.5-VL-7B-Instruct/blob/main/config.json),
[LLaVA-OneVision](https://huggingface.co/llava-hf/llava-onevision-qwen2-7b-ov-hf/blob/main/config.json),
[DeepSeek-V3](https://huggingface.co/deepseek-ai/DeepSeek-V3/blob/main/config.json),
[Gemma 3](https://huggingface.co/unsloth/gemma-3-12b-it/blob/main/config.json),
[Llama 3.3](https://huggingface.co/unsloth/Llama-3.3-70B-Instruct/blob/main/config.json)
and [Nemotron-H](https://huggingface.co/nvidia/Nemotron-H-8B-Reasoning-128K/blob/main/config.json).

## Selective FP32 vision inference

Install the guard on an idle, frozen, eager PyTorch model. Inspect the chosen module
paths before placing the worker in service.

~~~python
from mm_drift_lab import fp32_vision_guard, inspect_vision_modules

print([match.to_dict() for match in inspect_vision_modules(model)])
with fp32_vision_guard(model, strict=True) as handle:
    prediction = model(**inputs)
    print(handle.report.to_dict())
~~~

For a long-lived worker, keep the handle returned by `enable_fp32_vision_guard(model)`
and call `handle.restore()` after draining requests. Do this before training, exporting,
or changing device placement. Installing a second guard raises an error.

- Input hooks promote floating tensors, preserve integer grids and masks, and disable
  CPU or CUDA autocast inside the selected forward. Output hooks restore the language
  embedding dtype, falling back to a floating parameter outside the selected roots.
  Set `output_dtype` explicitly for mixed-dtype decoders.
- Use `extra_patterns` and `exclude_patterns` with shell globs on leaf names or dotted
  paths. Nested matches collapse into one encoder. Exclusions must be disjoint from
  promoted roots. Set `keep_projector_fp32=False` to leave standalone projectors alone.
- The boundary applies when the model invokes the module through PyTorch hooks.
  Direct calls to `forward`, compiled graphs, quantized or offloaded vision weights,
  and fused serving engines require separate integration checks. Weights already
  rounded to BF16 retain that rounding when promoted.
- `mm-drift-lab precision-plan --model qwen35-4b --vram-gb 24` and
  `mm-drift-lab precision-plan --hf-config config.json` run without PyTorch.
  The Qwen3.5-4B preset counts 333,514,240 vision parameters, adding 636.128 MiB
  for FP32 over BF16. Generic config counts are estimates. The planner holds
  activation reserves fixed. Measure actual peaks, throughput and task flips on
  the serving device. The historical 64-clip reference below is workload-specific.

## Real `Qwen3.5-4B` Precision x Batching Causal Dissection (`v0.8.0`, RTX 4090, `n=64` 8-Frame Clips)

A controlled $2 \times 3$ factorial dissection (`vision_dtype ∈ {fp32, bf16}` × `batch_size ∈ {1, 2, 4}`) on frozen `Qwen3.5-4B` + LoRA reveals that **logit drift and GPU throughput decouple cleanly**:

| Serving Cell | Vision Dtype | Batch | `max\|Δz\|` | `mean\|Δz\|` | Top-1 Flips | Macro-F1 | End-to-End Speed |
|---|---|---:|---:|---:|---:|---:|---:|
| `fp32_b1` (Reference) | FP32 | 1 | `0.0000` | `0.0000` | `0/64 (0.0%)` | `0.2315` | `4.82 clip/s` |
| **`fp32_b4`** | **FP32** | **4** | **`0.4336`** | **`0.0486`** | **`0/64 (0.0%)`** | **`0.2315`** | **`6.08 clip/s (+26.1%)`** |
| `bf16_b1` | BF16 | 1 | `0.9736` | `0.1655` | `3/64 (4.7%)` | `0.2138` (`-1.77 pp`) | `5.33 clip/s` |
| `bf16_b4` | BF16 | 4 | `0.9762` | `0.1542` | `2/64 (3.1%)` | `0.2147` (`-1.67 pp`) | `6.88 clip/s` |

- **2x2 Main-Effect Attribution**: switching the visual encoder `FP32 -> BF16` causes **87.9% of logit drift** (`+0.1356` vs. `+0.0187` for batching, **7.3x larger**), while LLM batching `b=1 -> 4` drives **98.9% of LLM throughput gain** (`+2.59 clip/s`, **92x larger** than vision precision) with **`0/64` flips** under FP32 vision.
- **Selective-Precision Pareto Rule**: single-pass `fp32_b4` strictly Pareto-dominates both `bf16_b1` (`+14.2%` faster, `0%` vs. `4.7%` flips, `+1.77 pp` F1) and two-tier margin-gated re-execution (`bf16_b4 -> fp32_b1`, `5.84 clip/s` at `1.6%` flips or `4.02 clip/s` at `0%` flips).

## Additional modules

1. **Single-Factor Causal Drift Dissector (`mm_drift_lab/serving/causal_dissector.py`)**: backend-agnostic `ProbeBackend` protocol with explicit observability levels (`blackbox`, `logits`, `activations`), exact softmax `logit_kl`, `logit_linf`, `rel_l2`, per-layer local operator injection, saved JSON receipts, and `analyze_receipts()` root-cause synthesis.
2. **Confidence-Bounded Stability Router (`mm_drift_lab/serving/stability_router.py`)**: selects `argmax LCB(Goodput)` subject to verified `UCB(Drift) <= max_drift`, P95 TTFT/TPOT SLA bounds, VRAM caps, and deployment scope (`request` vs. `worker`), or returns explicit `ABSTAIN` with per-policy violations plus the non-dominated Pareto frontier.
3. **HF-Config KV-Cache & Hybrid State Planner (`mm_drift_lab/serving/kv_planner.py`)**: auto-parses Hugging Face `config.json` (`--hf-config`) across GQA, hybrid linear-attention (`Qwen3.5`), DeepSeek MLA (`kv_lora_rank`), sparse MoE, and VLM towers; models FP32 recurrent state, shared-prefix OOM reservation, and layer/hidden-scaled LoRA memory.
4. **Zero-Dependency Async OpenAI SSE Benchmarker (`mm_drift_lab/serving/sse_bench.py`)**: pure-`asyncio` `/v1/chat/completions` client handling HTTP/1.1 `Transfer-Encoding: chunked`, `reasoning_content` and `tool_calls` deltas, authoritative `stream_options.include_usage` accounting, open-loop Poisson arrivals (`--qps`), multimodal base64 image payloads, and an in-process `MockSSEServer`.
5. **2x2 Drift Attribution & `split_k=1` Worker Guard (`mm_drift_lab/serving/drift_attribution.py`, `vllm_worker.py`, `audit_vllm_lora.py`)**: schema-agnostic nested JSON diffing (`compare_structured_outputs`), orthogonal 2x2 factorial drift math, bundled RTX 4090 `split_k=1` Triton SHRINK JSON, startup GPU audit RPC, and fail-closed HTTP 400 image/adapter guards.

---

## Core Serving Finding (RTX 4090, BF16, `temperature=0`, `seed=42`, `split_k=1`)

Enabling serving optimizations on a multimodal LoRA VLM silently changes structured JSON outputs even with greedy decoding, fixed seed, `mm_processor_cache_gb=0`, and `split_k=1` Triton SHRINK overrides (`4` unique request IDs × `4` repeats = `16` requests/cell, concurrency `4`):

<p align="center">
  <img src="assets/serving_drift_2x2.png" alt="2x2 vLLM Serving Drift Attribution and Scaling" width="100%">
</p>

| Config | `max_num_seqs` | `prefix_caching` | Throughput (`req/min`) | Exact Text | Motion-Slot Match | Drift vs. Cell 1 |
|---|---:|---|---:|---:|---:|---|
| **Cell 1 (Deterministic)** | 1 | `False` | 40.83 | **100.00%** | **100.0%** | Baseline |
| **Cell 2 (Batch Only)** | 4 | `False` | 93.91 (`2.30x`) | 31.25% | 75.0% | `-25.0 pp` |
| **Cell 3 (Prefix Only)** | 1 | `True` | 46.73 (`1.14x`) | 25.00% | **25.0%** | **`-75.0 pp` (dominated)** |
| **Cell 4 (Both On)** | 4 | `True` | 127.42 (`3.12x`) | 43.75% | 37.5% | `-62.5 pp` |
| **High-Concurrency Peak** | 8 (`C=8`) | `True` | **178.2 (`4.36x` vs. `C=4`; `4.88x` vs. `C=1` `36.51`)** | — | — | Max throughput |

**Takeaway:** `enable_prefix_caching=True` induces **3x more semantic drift (`-75 pp`)** than `max_num_seqs=4` batching (`-25 pp`) while being Pareto-dominated on goodput. Isolate audit/eval traffic onto a deterministic worker (`seq=1, prefix=off`).

### Causal Dissection on `Qwen3.5-4B` ([full report](docs/v7_qwen_hybrid_drift_causal.md))

Isolating every factor on `Qwen3.5-4B` (32 layers: 24 Gated-DeltaNet + 8 full attention; Transformers 5.19.0 PyTorch fallback SDPA backend, `N = 24` dev videos across 7 unseen rigs; `N = 12` precision arms; `N = 6` full-FP32 closure) falsified our initial Gated-DeltaNet state hypothesis:

<p align="center">
  <img src="assets/v7_qwen_hybrid_drift_causal.png" alt="Qwen3.5-4B Single-Factor Causal Drift Dissection and FP32 Closure" width="100%">
</p>

- **Vision encoder batching (`V2_vision_only`) dominates (>2x every LM factor):** batching only the BF16 vision tower (`b=4`, LM `b=1`) yields **`10.44%` final rel-L2 drift (`66.7%` Top-1)** vs. `4.84%–5.13%` (`83.3%–87.5%` Top-1) for LM batching (`F1`), left-padding (`F2`), and split-cache decode (`F3b`), while parity (`R1`) and cache-alloc (`F3a`) stay at `0.000%` (`100%` Top-1).
- **Gated-DeltaNet chunk vs. recurrent state is NOT the culprit:** identical-input replay differs by only `2.6e-7`–`9.5e-6` (PyTorch fallback state is already FP32); forcing sequential recurrence costs `9.15x` latency (`103.2 -> 944.6 ms`) with minimal drift reduction. Per-layer local injection shows `full_attention` (`0.642%` F1) injects `1.5x–1.9x` more local BF16 error per layer than `linear_attention` (`0.429%`).
- **FP32 precision closure:** promoting the vision tower to FP32 cuts visual-embedding batch drift **391x (`4.72% -> 0.012%`)** with `100%` internal batch Top-1 consistency (shifting single-sample logits vs. BF16 by `KL = 0.0221`), and full-model FP32 collapses all five drifts to `0.0005%–0.0034%` (`100%` Top-1).

<details>
<summary><b>Earlier 32-layer BF16 SDPA reference profile (`v0.6.0`)</b></summary>
<br>
<img src="assets/v6_p3_verifier_grad_and_qwen32l.png" alt="Qwen3.5-4B 32-Layer BF16 Reference Drift Profile" width="95%">
</details>

---

## Try It in 30 Seconds (No GPU Needed)

```bash
pip install -e ".[dev]"

# 1. Size paged KV-cache & hybrid state (--model or --preset, --vram-gb or --vram-gib, or --hf-config)
mm-drift-lab kv-plan --model qwen35-4b --vram-gb 24 --kv-dtype fp8 --lora-rank 16
mm-drift-lab kv-plan --hf-config /path/to/hf/config.json --vram-gib 80 --weight-dtype fp8

# 2. Run single-factor causal drift dissection + aggregate receipts
mm-drift-lab dissect-demo --samples 12
mm-drift-lab analyze-receipts

# 3. Route to a confidence-bounded serving policy (or ABSTAIN with exact violations)
mm-drift-lab route-plan --max-drift 0.20 --max-vram-gib 16

# 4. Run offline async SSE TTFT / TPOT / ITL / SLA Goodput benchmark (or target live vLLM with --qps)
mm-drift-lab bench-demo --requests 12 --concurrency 4

# 5. Verify bundled RTX 4090 Triton split_k=1 config + run tests
mm-drift-lab audit-shrink
pytest tests -q
```

### Launching the GPU vLLM Worker with Startup `split_k=1` Audit RPC

```bash
export VLLM_TUNED_CONFIG_FOLDER="$(pwd)/mm_drift_lab/configs/vllm_lora_splitk1_4090"

# Cell 1: Deterministic audit worker (fails fast if split_k=1 is inactive)
python -m mm_drift_lab.serving.vllm_worker \
  --mode deterministic --max-sequences 1 --prefix-caching off \
  --model-path /path/to/local/vlm --image-root /path/to/allowed/images --port 8770

# Cell 2: 2.3x throughput with multi-LoRA without prefix-cache drift
python -m mm_drift_lab.serving.vllm_worker \
  --mode throughput --max-sequences 4 --prefix-caching off \
  --adapter desc_lora:vision_adapter:/path/to/lora \
  --model-path /path/to/local/vlm --image-root /path/to/allowed/images --port 8770
```

## Companion Repositories

- **[agent-eval-harness](https://github.com/shz1073-code/agent-eval-harness)** — Zero-dependency Python stdlib eval, anytime-valid sequential release gates, judge calibration, and replay debugging.
- **[video-verifier-kit](https://github.com/shz1073-code/video-verifier-kit)** — Verifier calibration, unbiased policy-gradient variance reduction (`Inclusion-PG`), and streaming doubly robust estimators.
- **[Interventional-X](https://github.com/shz1073-code/interventional-x)** — Flagship multimodal medical video & agent case study proving all three companion libraries under stress.

## License

Apache License 2.0 — see [LICENSE](LICENSE).
