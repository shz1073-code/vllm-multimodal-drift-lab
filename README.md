# vLLM Multimodal Drift Lab

[![License: Apache-2.0](https://img.shields.io/badge/License-Apache--2.0-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/)
[![CI](https://github.com/shz1073-code/vllm-multimodal-drift-lab/actions/workflows/ci.yml/badge.svg)](https://github.com/shz1073-code/vllm-multimodal-drift-lab/actions)

**Diagnosing and controlling structured-output drift in single-GPU vLLM multimodal LoRA serving, plus frozen-vision temporal video tools.**

<p align="center">
  <img src="assets/serving_drift_2x2.png" alt="2x2 vLLM Serving Drift Attribution and Scaling" width="100%">
</p>

## The Core Finding (RTX 4090, BF16, `temperature=0`, `seed=42`, `split_k=1`)

When serving a multimodal VLM with LoRA adapters in vLLM, turning on performance flags silently alters structured JSON outputs — even after pinning `temperature=0`, `seed=42`, `mm_processor_cache_gb=0`, and overriding Triton LoRA shrink kernels to `split_k=1`.

To isolate the cause, we ran a 2x2 factorial sweep over `max_num_seqs` (`1` vs `4`) and `enable_prefix_caching` (`False` vs `True`):

| Config | `max_num_seqs` | `prefix_caching` | Throughput (`req/min`) | Decode (`tok/s`) | Motion-Slot Match | Drift vs. Cell 1 |
|---|---:|---|---:|---:|---:|---|
| **Cell 1 (Deterministic)** | 1 | `False` | 36.5 – 40.8 | 56.4 – 63.1 | **100.0%** | Baseline |
| **Cell 2 (Batch Only)** | 4 | `False` | 93.9 (`2.3x`) | 138.0 | 75.0% | `-25.0 pp` |
| **Cell 3 (Prefix Only)** | 1 | `True` | 41.7 – 46.7 | 61.3 – 68.7 | **25.0%** | **`-75.0 pp` (dominant)** |
| **Cell 4 (Both On)** | 4 | `True` | 127.4 (`3.1x`) | 181.7 | 37.5% | `-62.5 pp` |
| **High-Concurrency Peak** | 8 (`C=8`) | `True` | **178.2 (`4.88x`)** | **259.8** | — | Max throughput |

**Practical takeaway:** **`enable_prefix_caching=True` causes 3x more semantic drift (`-75 pp`) than `max_num_seqs=4` continuous batching (`-25 pp`)**. Keep `--mode deterministic` (`seq=1, prefix=off`) for evals and audits, and expose `--max-sequences` and `--prefix-caching on|off` independently.

---

## Try It in 30 Seconds (No GPU Needed)

All request guards, `split_k=1` JSON audits, drift math, and temporal decoders run on pure CPU:

```bash
git clone https://github.com/shz1073-code/vllm-multimodal-drift-lab.git
cd vllm-multimodal-drift-lab
pip install -e ".[dev]"

pytest tests -q
python -m mm_drift_lab.cli demo
python -m mm_drift_lab.cli audit-shrink configs/vllm_lora_splitk1_4090/NVIDIA_GeForce_RTX_4090_SHRINK.json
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

This repo also bundles the lightweight frozen-vision toolkit extracted from [Interventional-X](https://github.com/shz1073-code/interventional-x):

- **Unsupervised Per-Video Rig Centering** (`mm_drift_lab/vision/rig_centering.py`): stripping static camera background lifts unseen-rig classification Macro-F1 from **44.81% -> 48.81%** (`p = 1.41e-4`, `0.74 GiB` VRAM vs. `8.64 GiB` / `23.26%` for 4B end-to-end LoRA).
- **Long-Video Action Detection**: an ActionFormer-lite 1D multi-scale detector over video-centered frozen features reaches **24.09% `mAP@0.3`**, **10.35% `mAP@0.5` (`2.17x`)**, and **1.63% `mAP@0.7` (`6.52x`)** vs. sliding-window `15.43% / 4.77% / 0.25%`.
- **GRPO Reward-Hacking Diagnostics** (`mm_drift_lab/vision/rl_diagnostics.py`): catches majority-class collapse (`class_5` surge `+5.49 pp`, worst dev F1 `-8.90 pp`) and provides variance-free Dr.GRPO weighting.

<p align="center">
  <img src="assets/p3b_actionformer_vs_p1b.png" alt="ActionFormer-lite vs Sliding Window" width="96%">
</p>

<details>
<summary><b>More figures: 34-point Pareto curve &amp; GRPO reward-hacking curves</b></summary>
<br>
<img src="assets/accuracy_latency_pareto.png" alt="Accuracy Latency Pareto" width="95%">
<br><br>
<img src="assets/grpo_reward_hacking_curves.png" alt="GRPO Reward Hacking" width="95%">
</details>

## Related Projects

- **[Interventional-X](https://github.com/shz1073-code/interventional-x)** — Full multimodal fluoroscopy video & medical agent stack.
- **[agent-eval-harness](https://github.com/shz1073-code/agent-eval-harness)** — Zero-dependency statistical evaluation, leakage CI lint, `RunLedger`, and `ReleaseGate`.

## License

Apache License 2.0 — see [LICENSE](LICENSE).
