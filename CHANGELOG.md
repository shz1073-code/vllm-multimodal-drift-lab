# Changelog

## v0.3.0 (2026-12-09)
- Added `mm_drift_lab/vision/rl_diagnostics.py` (Dr.GRPO variance-free advantage weighting,
  inverse-frequency class weights, and majority-class reward-hacking detector) plus verified
  5-arm GRPO/DPO curves (`assets/grpo_reward_hacking_curves.png`).
- Added `mm_drift_lab/vision/boundary_refiner.py` (multi-scale waterfall decoder + unsupervised
  feature-change snapping ablation module) and unit tests.

## v0.2.0 (2026-12-08)
- Initial public release: RTX 4090 `split_k=1` Triton SHRINK config & GPU buffer audit RPC,
  2x2 continuous-batching vs. prefix-caching drift attribution, and frozen-vision temporal Pareto.
