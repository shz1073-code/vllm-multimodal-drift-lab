"""Read-only vLLM worker RPC extension for split_k=1 & exact GPU LoRA buffer audit.

Designed for TP=1 Qwen3.5 fused projection layouts (q_proj/v_proj -> qkv_proj and
in_proj_qkv -> in_proj_qkvz). Fails explicitly on unknown layouts rather than
silently claiming all tensors were loaded.
"""
from __future__ import annotations

from collections import Counter
import json
import os
from pathlib import Path
from typing import Any


class AuditWorkerExtension:
    """Attach via AsyncEngineArgs(worker_extension_cls=...)."""

    def audit_memory(self) -> dict[str, Any]:
        import torch

        torch.cuda.synchronize()
        return {
            'allocated_GiB': torch.cuda.memory_allocated() / 2**30,
            'reserved_GiB': torch.cuda.memory_reserved() / 2**30,
            'peak_allocated_GiB': torch.cuda.max_memory_allocated() / 2**30,
            'peak_reserved_GiB': torch.cuda.max_memory_reserved() / 2**30,
            'scope': 'vLLM model worker only',
        }

    def audit_runtime_identity(self) -> dict[str, Any]:
        runner = self.model_runner
        env_keys = ('VLLM_USE_V2_MODEL_RUNNER', 'VLLM_BATCH_INVARIANT', 'VLLM_TUNED_CONFIG_FOLDER')
        return {
            'runner_class': f'{type(runner).__module__}.{type(runner).__name__}',
            'async_scheduling': self.vllm_config.scheduler_config.async_scheduling,
            'worker_use_v2_model_runner': self.use_v2_model_runner,
            'environment': {key: os.environ.get(key) for key in env_keys},
            'lora_dtype': str(self.vllm_config.lora_config.lora_dtype),
        }

    def audit_adapter_buffers(self, adapter_path: str) -> dict[str, Any]:
        return audit_worker(self, adapter_path)

    def audit_shrink_config(self) -> dict[str, Any]:
        from vllm.lora.ops.triton_ops.utils import get_lora_op_configs

        rows = []
        for batch in (1, 23, 127, 128, 4055, 8027):
            for slices in (3, 4):
                cfg = get_lora_op_configs(
                    'shrink', max_loras=1, batch=batch, hidden_size=2560, rank=8, num_slices=slices,
                )
                rows.append({'batch': batch, 'slices': slices, 'config': cfg})
        return {
            'folder': os.environ.get('VLLM_TUNED_CONFIG_FOLDER'),
            'configs': rows,
            'split_k_one': all(row['config']['split_k'] == 1 for row in rows),
        }


def validate_tuned_shrink_json(path: Path) -> dict[str, Any]:
    """Pure-CPU verifier that every anchor in a tuned vLLM SHRINK JSON enforces split_k=1."""
    data = json.loads(path.read_text(encoding='utf-8'))
    checked = 0
    non_one = []

    def walk(node: Any, trail: list[str]) -> None:
        nonlocal checked
        if isinstance(node, dict):
            if 'split_k' in node:
                checked += 1
                if node['split_k'] != 1:
                    non_one.append({'path': '/'.join(trail), 'split_k': node['split_k']})
            else:
                for key, value in node.items():
                    walk(value, trail + [str(key)])

    walk(data, [])
    return {
        'file': path.name,
        'entries_checked': checked,
        'all_split_k_one': checked > 0 and not non_one,
        'violations': non_one,
    }


def audit_worker(worker: Any, adapter_path: str) -> dict[str, Any]:
    """Verify bit-exact GPU LoRA buffers after BF16 cast and alpha/r scaling."""
    import torch
    from safetensors import safe_open
    from vllm.lora.utils import parse_fine_tuned_lora_name

    manager = worker.model_runner.lora_manager._adapter_manager
    if 1 not in manager.lora_index_to_id:
        raise RuntimeError('expected_adapter_id_1_not_active')
    slot = manager.lora_index_to_id.index(1)
    mapper = manager.model.hf_to_vllm_mapper.get_rename_mapper()
    cfg = json.loads((Path(adapter_path) / 'adapter_config.json').read_text(encoding='utf-8'))
    reverse = {name: packed for packed, names in manager.packed_modules.items() for name in names}
    rows = []
    safetensors_path = Path(adapter_path) / 'adapter_model.safetensors'
    with safe_open(safetensors_path, framework='pt', device='cpu') as f:
        for key in f.keys():
            name, is_a = parse_fine_tuned_lora_name(key, mapper)
            owner = reverse.get(name, name)
            if owner not in manager.modules:
                raise RuntimeError(f'unwrapped_target:{name}')
            module = manager.modules[owner]
            if module.tp_size != 1:
                raise RuntimeError('only_tp1_audited')
            suffix = name.rsplit('.', 1)[-1]
            if suffix == 'in_proj_qkv' and owner.endswith('.in_proj_qkvz'):
                slices = [0, 1, 2]
            elif suffix in ('q_proj', 'v_proj') and owner.endswith('.qkv_proj'):
                slices = [0 if suffix == 'q_proj' else 2]
            else:
                raise ValueError(f'unknown_checkpoint_to_runtime_layout:{name}->{owner}')
            source = f.get_tensor(key)
            buffers = module.lora_a_stacked if is_a else module.lora_b_stacked
            expected = source.to(buffers[0].dtype)
            if not is_a:
                expected = expected * (cfg['lora_alpha'] / cfg['r'])
            if is_a:
                actual = [buffers[i][slot, 0, :source.shape[0], :source.shape[1]].detach().cpu()
                          for i in slices]
            else:
                chunks = [buffers[i][slot, 0, :module.output_sizes[i], :cfg['r']].detach().cpu()
                          for i in slices]
                actual = [torch.cat(chunks, dim=0)]
            matches = all(a.shape == expected.shape and torch.equal(a, expected) for a in actual)
            rows.append({
                'checkpoint_tensor': key, 'runtime_module': owner,
                'wrapper': type(module).__name__, 'slices': slices, 'shape': list(source.shape),
                'dtype': str(expected.dtype),
                'exact_gpu_values_match_after_cast_and_scale': matches,
            })
    counts = Counter(r['checkpoint_tensor'].split('.lora_')[0].rsplit('.', 1)[-1] for r in rows)
    passed = bool(rows) and all(r['exact_gpu_values_match_after_cast_and_scale'] for r in rows)
    return {
        'passed': passed, 'adapter_id': 1, 'slot': slot, 'rank': cfg['r'],
        'tensor_count': len(rows), 'tensor_counts_by_target': dict(counts),
        'runtime_fused_module_count': len({r['runtime_module'] for r in rows}),
        'tensors': rows,
    }
