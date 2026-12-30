"""Pure-CPU unit tests covering serving guards, drift math, split_k audit, and package API."""
from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys

from PIL import Image
import pytest

import mm_drift_lab
from mm_drift_lab.cli import audit_packaged_shrink_json
from mm_drift_lab.serving.audit_vllm_lora import validate_tuned_shrink_json
from mm_drift_lab.serving.drift_attribution import (
    compare_load,
    orthogonal_effects,
    rtx4090_reference_matrix,
)
from mm_drift_lab.serving.vllm_worker import (
    WorkerConfig,
    file_sha256,
    prepare_messages,
    select_model,
)


def test_worker_config_and_vision_adapter_guard(tmp_path: Path) -> None:
    det = WorkerConfig('deterministic', tmp_path, max_sequences=4)
    assert det.capacity == 1 and det.prefix_enabled is False
    cell2 = WorkerConfig('throughput', tmp_path, max_sequences=4, prefix_caching=False)
    assert cell2.capacity == 4 and cell2.prefix_enabled is False
    cell3 = WorkerConfig('deterministic', tmp_path, max_sequences=1, prefix_caching=True)
    assert cell3.capacity == 1 and cell3.prefix_enabled is True
    with pytest.raises(ValueError, match='invalid_sequence_capacity'):
        WorkerConfig('throughput', tmp_path, max_sequences=3)

    kinds = {'desc_lora': 'vision_adapter'}
    assert select_model('desc_lora', 4, kinds) == 'desc_lora'
    with pytest.raises(ValueError, match='visual_adapter_requires_images'):
        select_model('desc_lora', 0, kinds)
    with pytest.raises(ValueError, match='unknown_or_unsafe_adapter'):
        select_model('unregistered', 4, kinds)


def test_prepare_messages_digest_and_allowlist(tmp_path: Path) -> None:
    root = tmp_path / 'allowed'
    root.mkdir()
    img_path = root / 'frame.png'
    Image.new('RGB', (32, 32), (80, 90, 100)).save(img_path)
    digest = file_sha256(img_path)
    msgs = [{'role': 'user', 'content': [
        {'type': 'text', 'text': 'Describe frame'},
        {'type': 'image', 'path': str(img_path), 'sha256': digest},
    ]}]
    cleaned, images = prepare_messages(msgs, root)
    assert len(images) == 1 and cleaned[0]['content'][1] == {'type': 'image'}
    for img in images:
        img.close()
    msgs[0]['content'][1]['sha256'] = '0' * 64
    with pytest.raises(ValueError, match='image_digest_mismatch'):
        prepare_messages(msgs, root)
    outside = tmp_path / 'outside.png'
    Image.new('RGB', (16, 16), (0, 0, 0)).save(outside)
    msgs[0]['content'][1] = {'type': 'image', 'path': str(outside), 'sha256': file_sha256(outside)}
    with pytest.raises(ValueError, match='image_outside_allowlist'):
        prepare_messages(msgs, root)


def test_split_k_tuned_json_and_2x2_drift_math() -> None:
    cfg = Path(__file__).resolve().parents[1] / (
        'mm_drift_lab/configs/vllm_lora_splitk1_4090/NVIDIA_GeForce_RTX_4090_SHRINK.json'
    )
    audit = validate_tuned_shrink_json(cfg)
    assert audit['all_split_k_one'] and audit['entries_checked'] >= 16
    pkg_audit = audit_packaged_shrink_json()
    assert pkg_audit == audit

    effects = orthogonal_effects(1.0, 0.75, 0.25, 0.375)
    assert effects['capacity_alone_drift_pp'] == pytest.approx(25.0)
    assert effects['prefix_alone_drift_pp'] == pytest.approx(75.0)
    assert effects['interaction_drift_pp'] == pytest.approx(-37.5)

    ref = {'rows': [{'request_id': 'r1', 'repeat': 0, 'adapter_id': 'a1', 'text': 'ok',
                     'structured': {'catheter': {'motion': 'advancing'}}}]}
    cand = {'rows': [{'request_id': 'r1', 'repeat': 0, 'adapter_id': 'a1', 'text': 'diff',
                      'structured': {'catheter': {'motion': 'static'}}}]}
    diff = compare_load(ref, cand)
    assert diff['exact_text'] == 0.0 and diff['slot_match'] == 0.0
    assert rtx4090_reference_matrix()['cells']['cell1_seq1_prefix_off']['motion_slot'] == 1.0


def test_public_package_exports_and_cli_module_entrypoint() -> None:
    assert mm_drift_lab.__version__ == '0.8.0'
    for sym in (
        'kv_planner',
        'sse_bench',
        'drift_attribution',
        'causal_dissector',
        'stability_router',
        'vllm_worker',
        'CausalDriftDissector',
        'StabilityRouter',
        'plan_capacity',
    ):
        assert hasattr(mm_drift_lab, sym)

    demo_out = subprocess.check_output([sys.executable, '-m', 'mm_drift_lab', 'demo'], text=True)
    demo_data = json.loads(demo_out)
    assert demo_data['split_k_config_audit']['all_split_k_one'] is True
    assert demo_data['stability_router_demo']['status'] == 'SELECTED'

    kv_out = subprocess.check_output(
        [
            sys.executable, '-m', 'mm_drift_lab', 'kv-plan',
            '--model', 'qwen35-4b', '--vram-gb', '24',
        ],
        text=True,
    )
    assert json.loads(kv_out)['max_safe_concurrency'] > 0

    rec_out = subprocess.check_output(
        [sys.executable, '-m', 'mm_drift_lab', 'analyze-receipts'],
        text=True,
    )
    assert json.loads(rec_out)['dominant_factor'] == 'V2_vision_batch'
