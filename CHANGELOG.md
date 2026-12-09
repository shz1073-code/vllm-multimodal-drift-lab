# Changelog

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
