# vLLM Multimodal Drift Lab

[![License: Apache-2.0](https://img.shields.io/badge/License-Apache--2.0-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/)
[![Pure-CPU CI](https://github.com/shz1073-code/vllm-multimodal-drift-lab/actions/workflows/ci.yml/badge.svg)](https://github.com/shz1073-code/vllm-multimodal-drift-lab/actions/workflows/ci.yml)

**Single-GPU Multimodal LoRA Serving, 2x2 Serving Drift Attribution, and Frozen-Vision Temporal Pareto Toolkit.**

Extracted and generalized from [Interventional-X](https://github.com/shz1073-code/interventional-x) so multimodal ML / inference engineers can reuse:

1. **vLLM `AsyncLLM` Multimodal LoRA Worker + RTX 4090 `split_k=1` Triton Audit**: Fail-closed startup RPC verifying both `split_k=1` SHRINK kernel overrides (`VLLM_TUNED_CONFIG_FOLDER`) and bit-exact GPU LoRA buffer parity across fused `qkv_proj` / `in_proj_qkvz` layers, plus an HTTP 400 guard preventing vision LoRAs from silently degrading text-only requests.
2. **2x2 Orthogonal Serving Drift Attribution**: Separates the exact drift contribution of **continuous batching (`max_num_seqs`)** vs. **prefix caching (`enable_prefix_caching`)** under identical `temperature=0, seed=42, split_k=1, mm_processor_cache_gb=0`.
3. **Frozen-Vision Temporal Pareto & Sliding-Window Localization**: `ObservabilityGate` (all-120-pair raw pixel MAD), `TemporalDiffPool` + `H1-MLP-Diff / H2-1DConv / H3-Tiny-Transformer`, Soft-NMS proposal decoding, and `mAP@tIoU`.

---

## Finding 1: 2x2 Orthogonal Serving Drift on a Single RTX 4090

Even with `temperature=0`, `seed=42`, `mm_processor_cache_gb=0`, and custom Triton LoRA `split_k=1` active, turning on high-throughput vLLM features introduces measurable structured-output drift on multimodal LoRA requests (`Qwen3.5-4B` BF16 + LoRA, RTX 4090 24 GB):

| Cell | `max_num_seqs` | `prefix_caching` | Throughput (`req/min`) | Decode (`tok/s`) | Exact Text Match | Key Motion-Slot Match | Drift vs. Cell 1 |
|---|---:|---|---:|---:|---:|---:|---|
| **Cell 1 (Deterministic)** | `1` | `False` | `36.5 - 40.8` | `53.2` | **100.0%** | **100.0%** | Baseline (`0 pp`) |
| **Cell 2 (Batching Only)** | `4` | `False` | `93.9` (`2.3x`) | `138.0` | `50.0%` | `75.0%` | `-25.0 pp` motion |
| **Cell 3 (Prefix Only)** | `1` | `True` | `41.2` | `60.1` | `25.0%` | **25.0%** | **`-75.0 pp` motion (dominant)** |
| **Cell 4 (Both On)** | `4` | `True` | `127.4` (`3.1x`) | `181.7` | `25.0%` | `37.5%` | `-62.5 pp` motion |
| **High-Concurrency Peak** | `8` (`C=8`) | `True` | **`178.2` (`4.88x`)** | **`259.8`** | — | — | Peak throughput envelope |

> **Actionable takeaway for multimodal serving teams:** Under `split_k=1`, **`enable_prefix_caching=True` (`-75 pp`) is a 3x larger drift driver than `max_num_seqs=4` continuous batching (`-25 pp`)**. Do not collapse throughput and determinism into one undocumented flag — expose explicit `--mode deterministic|throughput`, `--max-sequences`, and `--prefix-caching on|off` controls.

---

## Finding 2: Frozen-Vision Temporal Heads vs. End-to-End 4B VLM LoRA

On an unseen-camera-cluster video classification benchmark (`44 videos / 871 clips`, 6 classes, single RTX 4090), training lightweight temporal heads over frozen VLM vision features dramatically outperforms end-to-end 4B VLM LoRA fine-tuning at **1/11th the VRAM**:

![Accuracy vs. Latency Pareto](assets/accuracy_latency_pareto.png)

| Approach | Input / Head | Peak VRAM | E2E Latency (P50 / P95) | Unseen-Cluster Macro-F1 (95% CI) | Paired Significance |
|---|---|---:|---:|---:|---|
| **Frozen Vision + `H1-MLP-Diff`** | 8 Temporal-RGB frames (`TemporalDiffPool`) | **0.74 GiB** | **355.2 / 452.1 ms** | **44.81% `[40.43, 49.18]`** | Baseline winner |
| End-to-End 4B VLM LoRA (`B4`) | 16 frames + closed-set LoRA | `8.64 GiB` | `~1,800 ms` | `23.26%` | `-21.55 pp` (`p=2.97e-13`) |
| End-to-End 4B VLM LoRA (`B5`) | 16 frames + multi-task LoRA | `8.64 GiB` | `~1,800 ms` | `20.77%` | `-24.04 pp` (`p=5.52e-40`) |

### Long-Video Sliding-Window Localization (`44 full videos / 107,253 frames / 449 intervals`)

![Long-Video Timeline Examples](assets/timeline_examples.png)

- **5-class `mAP@0.3`**: Optical Flow `0.37%` -> Raw Sliding Head `12.87%` -> **Smoothed + Soft-NMS `15.43% [12.76, 20.40]`** (`0.801 GiB` peak VRAM).
- **Class-agnostic `Proposal mAP@0.3`**: Optical Flow `1.01%` -> Raw `31.26%` -> **Smoothed + Soft-NMS `41.97%`**.
- **Honest limitation**: Smoothing + Soft-NMS slightly reduces strict-boundary `mAP@0.7` (`0.52% -> 0.25%`); temporal boundary refinement requires a dedicated boundary regression head rather than fixed-stride smoothing.

---

---

## Finding 3: Visual GRPO Reward-Hacking vs. Verifiable-DPO

Under 49.4% majority-class imbalance on frozen-vision action classification (`cluster_test N=871`, 44 unseen videos):

![Visual GRPO Reward-Hacking Curves](assets/grpo_reward_hacking_curves.png)

- **Unweighted GRPO triggers majority collapse**: within 5 epochs on `cluster_dev`, `class_5` share surged **`+5.49 pp` (`54.61% -> 60.10%`)** while dev Macro-F1 dropped **`-8.90 pp` worst-case**.
- **Mathematical insight**: per-group std normalization (`(r - mean) / std`) cancels constant per-sample class weights; `mm_drift_lab/vision/rl_diagnostics.py` implements Dr.GRPO variance-free weighted advantages + KL control.
- **Verifiable On-Policy DPO** (hard negatives sampled from $\pi_{\text{ref}}$'s own errors) improved `cluster_dev` Macro-F1 **`+2.58 pp` (`50.05% -> 52.63%`)** and achieved **`44.03% [38.70, 48.78]`** on `cluster_test` (accuracy **`+4.02 pp`** vs `SFT-Balanced`, exact McNemar **`p = 0.0020`**).

---

## Finding 4: Rig-Invariant Fusion & ActionFormer-lite Long-Video Detection

- **Unsupervised Per-Video Static-Background Centering + Dual-Stream Fusion (`P3-a`)**: Lifts unseen-rig Macro-F1 from **`44.81% -> 48.81% [42.54, 54.18]`** (`+5.79 pp` vs rich baseline, McNemar **`p = 1.41e-4`**) and cross-hospital `external observable (504)` from **`15.14% -> 17.63%`**.
- **ActionFormer-lite 1D Boundary-Regression Detector (`P3-b`)**: Trained on 110 full videos over video-centered frozen vision features; on frozen unseen `cluster_test` (`44 videos / 449 GT`), jumps **`mAP@0.3`: `15.43% -> 24.09%`** (*non-overlapping 95% CIs*), **`mAP@0.5`: `4.77% -> 10.35%` (`2.17x`)**, **`mAP@0.7`: `0.25% -> 1.63%` (`6.52x`)**, and **`Macro-AR`: `23.85% -> 58.74%` (`2.46x`)**.

![ActionFormer-lite vs P1-b](assets/p3b_actionformer_vs_p1b.png)

## 60-Second Pure-CPU Quickstart

No GPU or model weights are required to run the full test suite, audit the RTX 4090 `split_k=1` kernel JSON, and run the offline drift + observability demo:

```bash
git clone https://github.com/shz1073-code/vllm-multimodal-drift-lab.git
cd vllm-multimodal-drift-lab
pip install -e ".[dev]"

pytest tests -q
python -m mm_drift_lab.cli demo
python -m mm_drift_lab.cli audit-shrink configs/vllm_lora_splitk1_4090/NVIDIA_GeForce_RTX_4090_SHRINK.json
```

### Launching the GPU vLLM Worker with `split_k=1` Active

```bash
export VLLM_TUNED_CONFIG_FOLDER="$(pwd)/configs/vllm_lora_splitk1_4090"

# Cell 1: Deterministic reference (100% reproducible motion slot)
python -m mm_drift_lab.serving.vllm_worker \
  --mode deterministic --max-sequences 1 --prefix-caching off \
  --model-path /path/to/local/vlm --image-root /path/to/allowed/images --port 8770

# Cell 2: Throughput without prefix-cache drift (2.3x throughput, -25 pp vs -75 pp)
python -m mm_drift_lab.serving.vllm_worker \
  --mode throughput --max-sequences 4 --prefix-caching off \
  --model-path /path/to/local/vlm --image-root /path/to/allowed/images --port 8770
```

---

## Related Projects

- **[Interventional-X](https://github.com/shz1073-code/interventional-x)** — Flagship multimodal medical video & agent harness that originated this serving and vision stack.
- **[Agent Eval Harness](https://github.com/shz1073-code/agent-eval-harness)** — Zero-dependency statistical evaluation, CN/EN source-leakage CI linter, and bilingual CJK RAG ablation toolkit.

## License

Apache License 2.0 — see [LICENSE](LICENSE).
