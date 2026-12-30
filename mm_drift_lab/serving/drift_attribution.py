"""2x2 orthogonal serving drift attribution and schema-agnostic structured output comparison."""
from __future__ import annotations

from typing import Any, Sequence


def _flatten_json(obj: Any, prefix: str = '') -> dict[str, Any]:
    """Recursively flatten arbitrary nested dicts/lists to canonical dotted/indexed leaf paths."""
    if isinstance(obj, dict):
        if not obj:
            return {prefix or '$': {}}
        out: dict[str, Any] = {}
        for key in sorted(obj):
            sub = f'{prefix}.{key}' if prefix else str(key)
            out.update(_flatten_json(obj[key], sub))
        return out
    if isinstance(obj, list):
        if not obj:
            return {prefix or '$': []}
        out = {}
        for idx, item in enumerate(obj):
            sub = f'{prefix}[{idx}]' if prefix else f'[{idx}]'
            out.update(_flatten_json(item, sub))
        return out
    return {prefix or '$': obj}


def _resolve_path(obj: Any, path: str | Sequence[str | int]) -> tuple[bool, Any]:
    """Safely traverse a dotted/bracket path or tuple of keys through nested dicts and lists."""
    tokens: list[str | int] = []
    if isinstance(path, str):
        for segment in path.split('.'):
            if not segment:
                continue
            cur = segment
            while '[' in cur and cur.endswith(']'):
                head, rest = cur.split('[', 1)
                if head:
                    tokens.append(head)
                idx_str, cur = rest.split(']', 1)
                if not idx_str.isdigit():
                    return False, None
                tokens.append(int(idx_str))
            if cur:
                tokens.append(cur)
    else:
        tokens = list(path)

    node = obj
    for tok in tokens:
        if isinstance(tok, int):
            if isinstance(node, list) and 0 <= tok < len(node):
                node = node[tok]
            else:
                return False, None
        else:
            if isinstance(node, dict) and tok in node:
                node = node[tok]
            else:
                return False, None
    return True, node


def compare_structured_outputs(
    left: Any,
    right: Any,
    slot_paths: Sequence[str | Sequence[str | int]] | None = None,
) -> dict[str, Any]:
    """Compare arbitrary nested JSON payloads without domain-specific key hardcoding."""
    left_flat = _flatten_json(left)
    right_flat = _flatten_json(right)
    all_keys = sorted(set(left_flat) | set(right_flat))
    mismatches: list[dict[str, Any]] = []
    leaf_matched = 0
    for key in all_keys:
        in_l = key in left_flat
        in_r = key in right_flat
        if in_l and in_r and left_flat[key] == right_flat[key]:
            leaf_matched += 1
        else:
            mismatches.append({
                'path': key,
                'left': left_flat.get(key) if in_l else '__MISSING__',
                'right': right_flat.get(key) if in_r else '__MISSING__',
            })
    leaf_total = len(all_keys)

    if slot_paths is None:
        slot_total = len(left_flat)
        slot_matched = sum(
            1 for k, v in left_flat.items() if k in right_flat and right_flat[k] == v
        )
    else:
        slot_total = 0
        slot_matched = 0
        for sp in slot_paths:
            ok_l, val_l = _resolve_path(left, sp)
            if ok_l:
                slot_total += 1
                ok_r, val_r = _resolve_path(right, sp)
                if ok_r and val_l == val_r:
                    slot_matched += 1

    return {
        'leaf_match_rate': leaf_matched / max(1, leaf_total),
        'leaf_matched': leaf_matched,
        'leaf_total': leaf_total,
        'slot_match_rate': slot_matched / max(1, slot_total),
        'slot_matched': slot_matched,
        'slot_total': slot_total,
        'exact_match': leaf_matched == leaf_total,
        'mismatched_paths': mismatches,
    }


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
        left = before['structured'] if isinstance(before.get('structured'), dict) else {}
        right = row['structured'] if isinstance(row.get('structured'), dict) else {}
        keys = set(left) | set(right)
        matched = sum(key in left and key in right and left[key] == right[key] for key in keys)
        fields += matched
        field_count += len(keys)
        texts += int(row['text'] == before['text'])
        for entity in slot_entities:
            left_ent = left.get(entity)
            if isinstance(left_ent, dict) and slot_field in left_ent:
                slot_count += 1
                right_ent = right.get(entity)
                matched_slot = (
                    isinstance(right_ent, dict)
                    and slot_field in right_ent
                    and left_ent[slot_field] == right_ent[slot_field]
                )
                slots += int(matched_slot)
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
    """Reconciled Qwen3.5-4B + LoRA BF16 (split_k=1) concurrency-4 2x2 matrix on RTX 4090.

    Matches outputs/v4_p1d/factor_results.json (4 unique request IDs x 4 repeats = 16 requests).
    """
    cells = {
        'cell1_seq1_prefix_off': {
            'max_num_seqs': 1, 'prefix_caching': False,
            'throughput_req_per_min': 40.83, 'exact_text': 1.0, 'motion_slot': 1.0,
        },
        'cell2_seq4_prefix_off': {
            'max_num_seqs': 4, 'prefix_caching': False,
            'throughput_req_per_min': 93.91, 'exact_text': 0.3125, 'motion_slot': 0.75,
        },
        'cell3_seq1_prefix_on': {
            'max_num_seqs': 1, 'prefix_caching': True,
            'throughput_req_per_min': 46.73, 'exact_text': 0.25, 'motion_slot': 0.25,
        },
        'cell4_seq4_prefix_on': {
            'max_num_seqs': 4, 'prefix_caching': True,
            'throughput_req_per_min': 127.42, 'exact_text': 0.4375, 'motion_slot': 0.375,
        },
    }
    return {
        'sample_design': {
            'unique_request_ids': 4,
            'repeats_per_request': 4,
            'total_requests_per_cell': 16,
            'concurrency': 4,
            'source': 'outputs/v4_p1d/factor_results.json',
        },
        'cells': cells,
        'motion_slot_decomposition': orthogonal_effects(1.0, 0.75, 0.25, 0.375),
        'exact_text_decomposition': orthogonal_effects(1.0, 0.3125, 0.25, 0.4375),
    }
