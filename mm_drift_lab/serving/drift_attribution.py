"""2x2 orthogonal serving drift attribution: Exact Text, JSON Field, and Slot Match."""
from __future__ import annotations

from typing import Any


def compare_load(
    reference: dict[str, Any],
    load: dict[str, Any],
    slot_entities: tuple[str, ...] = ('catheter', 'guidewire'),
    slot_field: str = 'motion',
) -> dict[str, Any]:
    """Compare candidate serving rows against a deterministic reference run."""
    baseline = {(row['request_id'], row['repeat']): row for row in reference['rows']}
    texts = fields = field_count = slots = slot_count = 0
    details = []
    for row in load['rows']:
        before = baseline[(row['request_id'], row['repeat'])]
        if row['adapter_id'] != before['adapter_id']:
            raise ValueError('benchmark_adapter_route_changed')
        left, right = before['structured'], row['structured']
        keys = set(left) | set(right)
        matched = sum(key in left and key in right and left[key] == right[key] for key in keys)
        fields += matched
        field_count += len(keys)
        texts += int(row['text'] == before['text'])
        for entity in slot_entities:
            if entity in left and isinstance(left[entity], dict) and slot_field in left[entity]:
                slot_count += 1
                slots += int(left[entity][slot_field] == right.get(entity, {}).get(slot_field))
        details.append({
            'request_id': row['request_id'],
            'repeat': row['repeat'],
            'reference': left,
            'candidate': right,
            'exact_text': row['text'] == before['text'],
        })
    return {
        'exact_text': texts / max(1, len(load['rows'])),
        'json_field_match': fields / max(1, field_count),
        'slot_match': slots / max(1, slot_count),
        'text_denominator': len(load['rows']),
        'field_denominator': field_count,
        'slot_denominator': slot_count,
        'details': details,
    }


def orthogonal_effects(
    cell1: float,
    cell2: float,
    cell3: float,
    cell4: float,
) -> dict[str, float]:
    """Decompose 2x2 factorial drift increase (pp) relative to deterministic Cell 1.

    Cell 1: seq=1, prefix_caching=False (deterministic baseline)
    Cell 2: seq=4, prefix_caching=False (continuous batching only)
    Cell 3: seq=1, prefix_caching=True  (prefix caching only)
    Cell 4: seq=4, prefix_caching=True  (batching + prefix caching)
    """
    d1, d2, d3, d4 = (1.0 - x for x in (cell1, cell2, cell3, cell4))
    return {
        'capacity_alone_drift_pp': (d2 - d1) * 100.0,
        'prefix_alone_drift_pp': (d3 - d1) * 100.0,
        'interaction_drift_pp': (d4 - d2 - d3 + d1) * 100.0,
        'combined_drift_pp': (d4 - d1) * 100.0,
    }


def rtx4090_reference_matrix() -> dict[str, Any]:
    """Verified Qwen3.5-4B + LoRA BF16 (split_k=1) 2x2 matrix on a single RTX 4090."""
    cells = {
        'cell1_seq1_prefix_off': {
            'max_num_seqs': 1, 'prefix_caching': False,
            'throughput_req_per_min': 40.8, 'exact_text': 1.0, 'motion_slot': 1.0,
        },
        'cell2_seq4_prefix_off': {
            'max_num_seqs': 4, 'prefix_caching': False,
            'throughput_req_per_min': 93.9, 'exact_text': 0.50, 'motion_slot': 0.75,
        },
        'cell3_seq1_prefix_on': {
            'max_num_seqs': 1, 'prefix_caching': True,
            'throughput_req_per_min': 41.2, 'exact_text': 0.25, 'motion_slot': 0.25,
        },
        'cell4_seq4_prefix_on': {
            'max_num_seqs': 4, 'prefix_caching': True,
            'throughput_req_per_min': 127.4, 'exact_text': 0.25, 'motion_slot': 0.375,
        },
    }
    return {
        'cells': cells,
        'motion_slot_decomposition': orthogonal_effects(1.0, 0.75, 0.25, 0.375),
        'exact_text_decomposition': orthogonal_effects(1.0, 0.50, 0.25, 0.25),
    }
