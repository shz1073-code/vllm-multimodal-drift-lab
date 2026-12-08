"""Offline CLI for auditing split_k=1 configs and 2x2 serving drift attribution."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import numpy as np

from mm_drift_lab.serving.audit_vllm_lora import validate_tuned_shrink_json
from mm_drift_lab.serving.drift_attribution import rtx4090_reference_matrix
from mm_drift_lab.vision.observability_gate import ObservabilityGate


def run_demo() -> dict[str, object]:
    root = Path(__file__).resolve().parents[1]
    shrink_path = root / 'configs/vllm_lora_splitk1_4090/NVIDIA_GeForce_RTX_4090_SHRINK.json'
    shrink_audit = validate_tuned_shrink_json(shrink_path)
    gate = ObservabilityGate()
    frozen_clip = [np.full((32, 32), 100, dtype=np.uint8) for _ in range(16)]
    moving_clip = [np.full((32, 32), 60 + i * 6, dtype=np.uint8) for i in range(16)]
    return {
        'split_k_config_audit': shrink_audit,
        'rtx4090_2x2_drift': rtx4090_reference_matrix(),
        'observability_gate_demo': {
            'frozen_clip': gate.check(frozen_clip).to_dict(),
            'moving_clip': gate.check(moving_clip).to_dict(),
        },
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog='mm-drift-lab')
    sub = parser.add_subparsers(dest='cmd', required=True)
    sub.add_parser('demo', help='Run pure-CPU split_k audit, 2x2 drift, and gate demo')
    audit_cmd = sub.add_parser(
        'audit-shrink', help='Verify a vLLM tuned SHRINK JSON uses split_k=1',
    )
    audit_cmd.add_argument('path', type=Path)
    args = parser.parse_args(argv)
    if args.cmd == 'demo':
        print(json.dumps(run_demo(), indent=2, ensure_ascii=False))
        return
    report = validate_tuned_shrink_json(args.path)
    print(json.dumps(report, indent=2, ensure_ascii=False))
    if not report['all_split_k_one']:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
