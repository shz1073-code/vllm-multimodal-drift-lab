"""Reversible FP32 vision boundaries for eager, frozen, floating-point VLMs."""
from __future__ import annotations

from contextlib import ExitStack
from contextvars import ContextVar
from copy import copy
from dataclasses import asdict, dataclass, field, fields, is_dataclass
from fnmatch import fnmatchcase
import math
from typing import Any, Iterable, Iterator

from mm_drift_lab.serving.kv_planner import DTYPE_BYTES, PRESETS, ModelArchSpec, plan_capacity

_VISION = (
    'visual', 'vision_tower', 'vision_model', 'vision_encoder', 'image_encoder',
    'vision_backbone', 'visual_encoder', 'vision_transformer', 'vision', 'patch_embed',
    'patch_embedding', 'vision_tower_aux', 'vit',
)
_PROJECTORS = (
    'multi_modal_projector', 'multimodal_projector', 'mm_projector', 'visual_projection',
    'vision_projector', 'image_projector', 'connector',
)
_DTYPES = {'fp16': 'float16', 'bf16': 'bfloat16', 'fp32': 'float32', 'fp64': 'float64'}
_MARKER = '_mm_drift_active_fp32_guard'


@dataclass(frozen=True)
class VisionModuleMatch:
    path: str
    parameter_count: int
    buffer_count: int
    dtypes: tuple[str, ...]
    original_bytes: int
    fp32_bytes: int

    @property
    def delta_vram_mib(self) -> float:
        return (self.fp32_bytes - self.original_bytes) / 2**20

    def to_dict(self) -> dict[str, Any]:
        return {**asdict(self), 'delta_vram_mib': self.delta_vram_mib}


@dataclass(frozen=True)
class SelectivePrecisionReport:
    matches: tuple[VisionModuleMatch, ...]
    output_dtype: str | None
    cast_inputs: bool

    @property
    def matched_paths(self) -> tuple[str, ...]:
        return tuple(m.path for m in self.matches)

    @property
    def parameter_count(self) -> int:
        return sum(m.parameter_count for m in self.matches)

    @property
    def delta_vram_mib(self) -> float:
        return sum(m.delta_vram_mib for m in self.matches)

    def to_dict(self) -> dict[str, Any]:
        return {
            'matches': [m.to_dict() for m in self.matches], 'matched_paths': self.matched_paths,
            'parameter_count': self.parameter_count, 'delta_vram_mib': self.delta_vram_mib,
            'output_dtype': self.output_dtype, 'cast_inputs': self.cast_inputs,
        }


@dataclass
class PrecisionGuardHandle:
    """The report describes the installation. The active flag tracks current state."""

    report: SelectivePrecisionReport
    active: bool = False
    _cleanup: ExitStack = field(default_factory=ExitStack, repr=False)

    def restore(self) -> None:
        self._cleanup.close()
        self.active = False

    def __enter__(self) -> PrecisionGuardHandle:
        return self

    def __exit__(self, *exc: Any) -> None:
        self.restore()

    def to_dict(self) -> dict[str, Any]:
        return {'active': self.active, 'report': self.report.to_dict()}


def _name(dtype: Any) -> str:
    key = str(dtype).removeprefix('torch.')
    return _DTYPES.get(key, key)


def _floating(t: Any) -> bool:
    flag = getattr(t, 'is_floating_point', None)
    if flag is None:
        return _name(t.dtype) in _DTYPES.values()
    return bool(flag() if callable(flag) else flag)


def _tensors(module: Any) -> Iterator[tuple[Any, bool]]:
    for key in ('parameters', 'buffers'):
        if hasattr(module, key):
            values = getattr(module, key)()
        elif hasattr(module, 'named_' + key):
            values = (t for _, t in getattr(module, 'named_' + key)())
        else:
            continue
        for t in values:
            yield t, key == 'parameters'


def _size(t: Any) -> int:
    if hasattr(t, 'element_size'):
        return int(t.element_size())
    sizes = {'float16': 2, 'bfloat16': 2, 'float32': 4, 'float64': 8, 'int64': 8,
             'int32': 4, 'int16': 2, 'int8': 1, 'uint8': 1, 'bool': 1}
    return sizes[_name(t.dtype)]


def _matches(path: str, patterns: tuple[str, ...]) -> bool:
    leaf = path.rsplit('.', 1)[-1]
    return any(fnmatchcase(leaf, pat) or fnmatchcase(path, pat) for pat in patterns)


def _discover(
    model: Any, extra: Iterable[str], exclude: Iterable[str], projectors: bool,
) -> list[tuple[VisionModuleMatch, Any, list[Any]]]:
    if not callable(getattr(model, 'named_modules', None)):
        raise TypeError('expected a torch.nn.Module or mock implementing named_modules()')
    include = _VISION + (_PROJECTORS if projectors else ()) + tuple(extra)
    excluded = tuple(exclude) + (() if projectors else _PROJECTORS)
    modules = sorted(model.named_modules(), key=lambda item: item[0].count('.'))
    # ModuleList and ModuleDict never run their own forward. Guard callable entries instead.
    containers = {path for path, mod in modules
                  if type(mod).__module__ == 'torch.nn.modules.container'
                  and type(mod).__name__ in ('ModuleList', 'ModuleDict')}
    if projectors:
        include += tuple(path[:-len('vision_model')] + 'mlp1' for path, _ in modules
                         if path.rsplit('.', 1)[-1] == 'vision_model')
    blocked = [path for path, _ in modules if path and _matches(path, excluded)]
    roots: list[tuple[VisionModuleMatch, Any, list[Any]]] = []
    seen: set[int] = set()
    for path, module in modules:
        if not path or path in containers:
            continue
        candidate = path
        while candidate.rpartition('.')[0] in containers and '.' in candidate:
            candidate = candidate.rpartition('.')[0]
        if not (_matches(path, include) or _matches(candidate, include)):
            continue
        if any(path == p or path.startswith(p + '.') for p in blocked):
            continue
        if any(module is root or path.startswith(m.path + '.') for m, root, _ in roots):
            continue
        # A group's dtype boundary cannot safely bisect a fused encoder.
        if any(p.startswith(path + '.') for p in blocked):
            raise ValueError(f'exclusion inside vision root {path}: select disjoint roots')
        params = buffers = orig = promoted = 0
        dtypes = set()
        tensors = []
        for t, parameter in _tensors(module):
            if id(t) in seen:
                continue
            seen.add(id(t))
            tensors.append(t)
            n = int(t.numel())
            if parameter:
                params += n
            else:
                buffers += n
            dtypes.add(_name(t.dtype))
            orig += n * _size(t)
            promoted += n * (4 if _floating(t) else _size(t))
        match = VisionModuleMatch(path, params, buffers, tuple(sorted(dtypes)), orig, promoted)
        roots.append((match, module, tensors))
    return roots


def inspect_vision_modules(
    model: Any, *, extra_patterns: Iterable[str] = (), exclude_patterns: Iterable[str] = (),
) -> list[VisionModuleMatch]:
    """Discover non-overlapping roots. Shell globs match a leaf or full dotted path."""
    return [m for m, _, _ in _discover(model, extra_patterns, exclude_patterns, True)]


def _cast(value: Any, dtype: Any) -> Any:
    if hasattr(value, 'dtype') and callable(getattr(value, 'to', None)):
        if _floating(value) and value.dtype != dtype:
            return value.to(dtype=dtype)
        return value
    if is_dataclass(value) and not isinstance(value, type):
        # HF ModelOutput subclasses also expose their fields through an ordered mapping.
        result = copy(value)
        for f in fields(value):
            item = _cast(getattr(value, f.name), dtype)
            object.__setattr__(result, f.name, item)
            if isinstance(result, dict) and f.name in result:
                result[f.name] = item
        return result
    if isinstance(value, dict):
        result = copy(value)
        for key, item in value.items():
            result[key] = _cast(item, dtype)
        return result
    if isinstance(value, tuple):
        items = tuple(_cast(v, dtype) for v in value)
        return type(value)(*items) if hasattr(value, '_fields') else items
    if isinstance(value, list):
        return [_cast(v, dtype) for v in value]
    if hasattr(value, 'pooler_output') or hasattr(value, 'last_hidden_state'):
        result = copy(value)
        for key in ('pooler_output', 'last_hidden_state'):
            if hasattr(value, key):
                setattr(result, key, _cast(getattr(value, key), dtype))
        return result
    return value


def _torch(module: Any) -> Any:
    if not any(cls.__module__.startswith('torch.nn.') for cls in type(module).__mro__):
        return None
    try:
        import torch
    except ImportError as exc:
        raise ImportError('install vllm-multimodal-drift-lab[torch] for PyTorch models') from exc
    return torch


def _promote(t: Any, fp32: Any, cleanup: ExitStack, torch: Any) -> None:
    if not _floating(t) or t.dtype == fp32:
        return
    original = t.dtype
    if torch is None:
        cleanup.callback(setattr, t, 'dtype', original)
        t.dtype = fp32
        return
    if t.is_meta or t.layout != torch.strided:
        raise ValueError('guard requires materialized dense vision tensors')
    # Preserve Parameter identities. Half and bfloat16 round-trip through FP32 exactly.
    saved = t.data if _size(t) > 4 else None

    def restore() -> None:
        t.data = saved if saved is not None else t.data.to(dtype=original)

    t.data = t.data.to(dtype=fp32)
    cleanup.callback(restore)


def _hooks(
    module: Any, fp32: Any, output: Any, cast_inputs: bool, torch: Any, stack: ExitStack,
) -> None:
    contexts: ContextVar[tuple[Any, ...]] = ContextVar('vision_autocast', default=())
    device = None
    if torch is not None:
        device = next((t.device.type for t, _ in _tensors(module) if _floating(t)), None)

    def before(root: Any, args: tuple[Any, ...], kwargs: dict[str, Any]) -> Any:
        if cast_inputs:
            args, kwargs = _cast(args, fp32), _cast(kwargs, fp32)
        if device in ('cpu', 'cuda'):
            ctx = torch.autocast(device, enabled=False)
            ctx.__enter__()
            contexts.set((*contexts.get(), ctx))
        return args, kwargs

    def after(root: Any, args: tuple[Any, ...], result: Any) -> Any:
        current = contexts.get()
        if current:
            contexts.set(current[:-1])
            current[-1].__exit__(None, None, None)
        return _cast(result, output) if output is not None else result

    if cast_inputs or device:
        hook = module.register_forward_pre_hook(before, with_kwargs=True)
        stack.callback(hook.remove)
    options = {'always_call': True} if torch is not None else {}
    stack.callback(module.register_forward_hook(after, **options).remove)


def enable_fp32_vision_guard(
    model: Any, *, output_dtype: Any = None, cast_inputs: bool = True,
    keep_projector_fp32: bool = True, extra_patterns: Iterable[str] = (),
    exclude_patterns: Iterable[str] = (), strict: bool = False,
) -> PrecisionGuardHandle:
    """Install before inference, while the model is idle. Restore before training or export."""
    roots = _discover(model, extra_patterns, exclude_patterns, keep_projector_fp32)
    if not roots:
        if strict:
            raise ValueError('no matching vision modules')
        return PrecisionGuardHandle(SelectivePrecisionReport((), None, cast_inputs))
    if any(getattr(module, _MARKER, False) for _, module in model.named_modules()):
        raise RuntimeError('vision guard already active')
    torch = _torch(roots[0][1])
    fp32 = torch.float32 if torch is not None else 'float32'
    selected = {id(t) for _, _, tensors in roots for t in tensors}
    if torch is not None:
        # A tensor tied to a language layer cannot be selectively promoted in place.
        for named in (model.named_parameters, model.named_buffers):
            for path, tensor in named(remove_duplicate=False):
                if id(tensor) in selected and not any(
                    path.startswith(m.path + '.') for m, _, _ in roots
                ):
                    raise ValueError(f'vision tensor shared outside selected roots: {path}')
    if output_dtype is None and callable(getattr(model, 'get_input_embeddings', None)):
        try:
            weight = getattr(model.get_input_embeddings(), 'weight', None)
        except NotImplementedError:
            weight = None
        if weight is not None and id(weight) not in selected and _floating(weight):
            output_dtype = weight.dtype
    if output_dtype is None:
        output_dtype = next((t.dtype for t, param in _tensors(model)
                             if param and id(t) not in selected and _floating(t)), None)
    if output_dtype is None:
        output_dtype = getattr(model, 'dtype', None) or next(
            (t.dtype for _, _, tensors in roots for t in tensors if _floating(t)), fp32,
        )
    if _name(output_dtype) not in _DTYPES.values():
        raise ValueError('output_dtype must be a floating point dtype')
    if torch is not None:
        output_dtype = getattr(torch, _name(output_dtype))
    report = SelectivePrecisionReport(tuple(m for m, _, _ in roots), _name(output_dtype),
                                      cast_inputs)
    handle = PrecisionGuardHandle(report)
    with ExitStack() as stack:
        for _, root, tensors in roots:
            setattr(root, _MARKER, True)
            stack.callback(delattr, root, _MARKER)
            for t in tensors:
                _promote(t, fp32, stack, torch)
            _hooks(root, fp32, output_dtype, cast_inputs, torch, stack)
        handle._cleanup = stack.pop_all()
    handle.active = True
    return handle


def fp32_vision_guard(model: Any, **kwargs: Any) -> PrecisionGuardHandle:
    """Context manager for temporary FP32 vision inference."""
    return enable_fp32_vision_guard(model, **kwargs)


def estimate_selective_precision_cost(
    spec: ModelArchSpec, *, vision_dtype: str = 'fp32', base_dtype: str = 'bf16',
    **capacity_options: Any,
) -> dict[str, Any]:
    """Replan with the real weight byte delta, holding KV dtype and runtime reserves fixed."""
    if vision_dtype not in DTYPE_BYTES or base_dtype not in DTYPE_BYTES:
        raise ValueError('unsupported dtype')
    if not 0 <= spec.vision_encoder_params_b <= spec.params_billions < math.inf:
        raise ValueError('invalid parameter counts')
    n = round(spec.vision_encoder_params_b * 1e9)
    delta = n * (DTYPE_BYTES[vision_dtype] - DTYPE_BYTES[base_dtype])
    base = plan_capacity(spec, weight_dtype=base_dtype, **capacity_options)
    guarded = plan_capacity(spec, weight_dtype=base_dtype, weight_delta_bytes=delta,
                            **capacity_options)
    reference = None
    if spec == PRESETS['qwen35-4b'] and (base_dtype, vision_dtype) == ('bf16', 'fp32'):
        reference = {
            'source': 'Qwen3.5-4B RTX 4090 development comparison against FP32 batch 1',
            'clips': 64, 'batch_limit': 4, 'bf16_flips': 2, 'fp32_flips': 0,
            'observed_flip_reduction_pp': 100 * 2 / 64,
        }
    return {
        'model': spec.name, 'base_dtype': base_dtype, 'vision_dtype': vision_dtype,
        'vision_parameters': n, 'delta_vram_mib': delta / 2**20,
        'baseline': base.to_dict(), 'guarded': guarded.to_dict(),
        'concurrency_delta': guarded.max_safe_concurrency - base.max_safe_concurrency,
        'drift_reference': reference,
        'limitations': 'Weight-only estimate. Measure peak memory and flips on target hardware.',
    }
