"""Pure-CPU unit tests covering serving guards, drift math, split_k audit, and localization."""
from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys

import numpy as np
from PIL import Image
import pytest

from mm_drift_lab.serving.audit_vllm_lora import validate_tuned_shrink_json
from mm_drift_lab.serving.drift_attribution import (
    compare_load, orthogonal_effects, rtx4090_reference_matrix
)
from mm_drift_lab.serving.vllm_worker import (
    WorkerConfig, file_sha256, prepare_messages, select_model
)
from mm_drift_lab.vision.observability_gate import ObservabilityGate
from mm_drift_lab.vision.temporal_localization import (
    LocalizationConfig, decode_proposals, soft_nms, temporal_diff_pool, temporal_iou
)
from mm_drift_lab.vision.temporal_metrics import detection_metrics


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
        'configs/vllm_lora_splitk1_4090/NVIDIA_GeForce_RTX_4090_SHRINK.json'
    )
    audit = validate_tuned_shrink_json(cfg)
    assert audit['all_split_k_one'] and audit['entries_checked'] >= 16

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


def test_observability_gate_temporal_localization_and_cli() -> None:
    gate = ObservabilityGate()
    frozen = [np.full((16, 16), 42, dtype=np.uint8) for _ in range(16)]
    moving = [np.full((16, 16), 20 + i * 8, dtype=np.uint8) for i in range(16)]
    assert gate.check(frozen).bucket == 'exact_frozen'
    assert gate.check(moving).status == 'observable'

    pooled = temporal_diff_pool(np.ones((8, 64), dtype=np.float32))
    assert pooled.shape == (320,)

    centers = np.array([32, 40, 48, 56, 64])
    probs = np.zeros((5, 6), dtype=np.float32)
    probs[:, 5] = 0.9
    probs[1:4, 1] = 0.85
    probs[1:4, 5] = 0.05
    rows = decode_proposals('vid1', centers, probs, (0, 100), LocalizationConfig(), smooth=True)
    assert len(rows) == 1 and rows[0]['label'] == 1
    assert temporal_iou(rows[0], rows[0]) == pytest.approx(1.0)
    suppressed = soft_nms([rows[0], {**rows[0], 'score': 0.5}], sigma=0.5)
    assert suppressed[1]['score'] < 0.5
    metrics = detection_metrics([{'video_id': 'vid1', 'label': 1, 'start': rows[0]['start'],
                                  'stop': rows[0]['stop']}], rows, labels=(1,))
    assert metrics['0.5']['mAP'] == pytest.approx(1.0)

    out = subprocess.check_output([sys.executable, '-m', 'mm_drift_lab.cli', 'demo'], text=True)
    assert json.loads(out)['split_k_config_audit']['all_split_k_one'] is True


def test_rl_diagnostics_and_boundary_refiner() -> None:
    from mm_drift_lab.vision.boundary_refiner import (
        BoundaryRefinerConfig, decode_boundary_aware, feature_change_curve
    )
    from mm_drift_lab.vision.rl_diagnostics import (
        detect_reward_hacking, group_relative_advantages, inverse_frequency_weights
    )

    labels = np.array([0, 1, 2, 3, 4] + [5] * 20)
    weights = inverse_frequency_weights(labels, classes=6)
    assert weights[5] < weights[0] and np.isclose(weights.sum(), 6.0, atol=1e-4)
    rewards = np.array([[1.0, 0.0, 1.0, 0.0]])
    std_adv = group_relative_advantages(rewards, normalize_std=True)
    assert np.allclose(group_relative_advantages(rewards * 4.0, True), std_adv, atol=1e-5)
    dr_adv = group_relative_advantages(rewards * 4.0, normalize_std=False)
    assert np.allclose(dr_adv, [[2.0, -2.0, 2.0, -2.0]])
    audit = detect_reward_hacking(
        [{'dev_majority_share': 0.50, 'dev_macro_f1': 0.50},
         {'dev_majority_share': 0.60, 'dev_macro_f1': 0.42}],
        0.50, 0.50,
    )
    assert audit['majority_collapse_observed'] is True

    feats = np.zeros((16, 8), dtype=np.float32)
    feats[:, 0] = 1.0
    feats[6:10, 0] = 0.0
    feats[6:10, 1] = 1.0
    curve = feature_change_curve(feats)
    centers = np.arange(16) * 8 + 32
    probs = np.zeros((16, 6), dtype=np.float32)
    probs[:, 5] = 0.9
    probs[6:10, 1] = 0.85
    probs[6:10, 5] = 0.05
    rows = decode_boundary_aware(
        'v1', centers, probs, (0, 200), BoundaryRefinerConfig(thresholds=(0.3,)),
        feature_changes=curve,
    )
    assert rows and all(r['label'] == 1 for r in rows)


def test_rig_centering_strips_static_bias() -> None:
    from mm_drift_lab.vision.rig_centering import video_center_sequence

    rng = np.random.default_rng(7)
    dyn = rng.normal(0.0, 1.0, size=(12, 16)).astype(np.float32)
    bias = np.zeros(16, dtype=np.float32)
    bias[0] = 60.0
    out_a = video_center_sequence(dyn + bias)
    out_b = video_center_sequence(dyn + 2.0 * bias)
    assert out_a.shape == (12, 32)
    cos = float(np.dot(out_a.ravel(), out_b.ravel()) / (
        np.linalg.norm(out_a) * np.linalg.norm(out_b) + 1e-12
    ))
    assert cos > 0.90
