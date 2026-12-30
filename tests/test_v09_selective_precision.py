"""CPU-only mocks cover guard behavior even with no torch installation."""
from __future__ import annotations

from dataclasses import dataclass, replace
import json
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
from typing import Any

import pytest

import mm_drift_lab as lab
from mm_drift_lab.serving import fp32_vision_guard

try:
    import torch
except ImportError:
    torch = None


@dataclass
class Tensor:
    dtype: str
    count: int = 4

    def numel(self) -> int:
        return self.count

    def to(self, *, dtype: str) -> Tensor:
        return replace(self, dtype=dtype)


@dataclass(frozen=True)
class Output:
    last_hidden_state: Tensor
    pooler_output: tuple[Tensor, ...]


class Module:
    def __init__(self, **children: Module) -> None:
        self.children = children
        self.weight = Tensor('bfloat16', 12)
        self.offset = Tensor('float16', 3)
        self.index = Tensor('int64', 2)
        self.pre: list[Any] = []
        self.post: list[Any] = []

    def named_modules(self) -> Any:
        yield '', self
        for name, child in self.children.items():
            for path, mod in child.named_modules():
                yield name + ('.' + path if path else ''), mod

    def parameters(self) -> Any:
        for _, mod in self.named_modules():
            yield mod.weight

    def buffers(self) -> Any:
        for _, mod in self.named_modules():
            yield mod.offset
            yield mod.index

    def register_forward_pre_hook(self, fn: Any, *, with_kwargs: bool) -> Any:
        assert with_kwargs
        self.pre.append(fn)
        return SimpleNamespace(remove=lambda: self.pre.remove(fn))

    def register_forward_hook(self, fn: Any) -> Any:
        self.post.append(fn)
        return SimpleNamespace(remove=lambda: self.post.remove(fn))

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        for fn in self.pre:
            args, kwargs = fn(self, args, kwargs)
        self.last = args, kwargs
        result = kwargs.get('pixel_values', args[0] if args else None)
        for fn in self.post:
            result = fn(self, args, result)
        return result


@pytest.mark.parametrize('name', [
    'visual', 'vision_tower', 'vision_model', 'vision_encoder', 'image_encoder',
    'multi_modal_projector', 'mm_projector', 'visual_projection', 'patch_embed',
])
def test_discovery_dedup_and_exact_bytes(name: str) -> None:
    tower = Module(patch_embed=Module())
    model = Module(model=Module(**{name: tower}), language_model=Module())
    matches = lab.inspect_vision_modules(model)
    assert len(matches) == 1
    m = matches[0]
    assert m.path == 'model.' + name and m.parameter_count == 24
    assert m.original_bytes == 2 * (12 * 2 + 3 * 2 + 2 * 8)
    assert m.delta_vram_mib == 60 / 2**20
    assert set(m.dtypes) == {'int64', 'float16', 'bfloat16'}
    with fp32_vision_guard(model) as handle:
        assert handle.active and handle.report.matched_paths == (m.path,)
        assert handle.report.parameter_count == 24
        assert handle.report.delta_vram_mib == m.delta_vram_mib
        json.dumps(handle.to_dict())
        assert tower.children['patch_embed'].weight.dtype == 'float32'
        assert not tower.children['patch_embed'].pre
        assert model.children['language_model'].weight.dtype == 'bfloat16'
        assert tower.offset.dtype == 'float32' and tower.index.dtype == 'int64'
        with pytest.raises(RuntimeError, match='already'):
            lab.enable_fp32_vision_guard(model)
        assert len(tower.pre) == len(tower.post) == 1
    handle.restore()
    assert not handle.active
    assert not tower.pre and not tower.post
    assert tower.offset.dtype == 'float16' and tower.weight.dtype == 'bfloat16'


def test_all_mock_input_and_output_containers_and_exception() -> None:
    visual = Module()
    model = Module(visual=visual)
    pixel, grid = Tensor('float16'), Tensor('int64')
    original = Output(pixel, (pixel,))
    with pytest.raises(LookupError):
        with fp32_vision_guard(model) as handle:
            assert visual(pixel_values=pixel, image_grid_thw=grid).dtype == 'bfloat16'
            assert visual.last[1]['pixel_values'].dtype == 'float32'
            assert visual.last[1]['image_grid_thw'] is grid
            out = visual((pixel, [grid, {'hidden': original}]), attention_mask=grid)
            assert visual.last[0][0][0].dtype == 'float32'
            assert visual.last[1]['attention_mask'] is grid
            assert out[0].dtype == 'bfloat16' and out[1][0] is grid
            obj = out[1][1]['hidden']
            assert obj.pooler_output[0].dtype == obj.last_hidden_state.dtype == 'bfloat16'
            assert original.pooler_output[0].dtype == 'float16'
            raise LookupError
    assert not handle.active and not visual.pre and not visual.post
    assert visual(pixel) is pixel
    with fp32_vision_guard(model, output_dtype='float16', cast_inputs=False):
        assert visual(Tensor('float32')).dtype == 'float16'
        assert visual(pixel).dtype == 'float16' and visual.last[0][0] is pixel


def test_projector_patterns_and_no_matches() -> None:
    model = Module(vision_tower=Module(), multi_modal_projector=Module(), sensor=Module())
    with fp32_vision_guard(model) as h:
        assert h.report.matched_paths == ('vision_tower', 'multi_modal_projector')
    with fp32_vision_guard(model, keep_projector_fp32=False, extra_patterns=('sens*',),
                           exclude_patterns=('vision_tower',)) as h:
        assert h.report.matched_paths == ('sensor',)
        assert model.children['multi_modal_projector'].weight.dtype == 'bfloat16'
    with fp32_vision_guard(Module()) as h:
        assert h.report.matched_paths == () and not h.active
    with pytest.raises(ValueError, match='no matching'):
        fp32_vision_guard(Module(), strict=True)
    with pytest.raises(TypeError, match='named_modules'):
        fp32_vision_guard(object())


def test_installation_failure_rolls_back_all_roots() -> None:
    a, b = Module(), Module()
    model = Module(visual=a, mm_projector=b)
    b.register_forward_hook = None
    with pytest.raises(TypeError):
        lab.enable_fp32_vision_guard(model)
    for root in (a, b):
        assert root.weight.dtype == 'bfloat16' and root.offset.dtype == 'float16'
        assert not root.pre and not root.post


def test_planner_and_cli(tmp_path: Path) -> None:
    spec = lab.PRESETS['qwen35-4b']
    plan = lab.estimate_selective_precision_cost(spec)
    assert plan['delta_vram_mib'] == 333514240 * 2 / 2**20
    assert plan['baseline'] == lab.plan_capacity(spec).to_dict()
    assert plan['concurrency_delta'] == -10
    assert plan['guarded']['kv_bytes_per_token'] == plan['baseline']['kv_bytes_per_token']
    text = lab.estimate_selective_precision_cost(lab.PRESETS['llama31-8b'])
    assert text['delta_vram_mib'] == 0 and text['drift_reference'] is None
    with pytest.raises(ValueError):
        lab.estimate_selective_precision_cost(spec, vision_dtype='bad')
    cmd = [sys.executable, '-m', 'mm_drift_lab', 'precision-plan']
    res = json.loads(subprocess.check_output(cmd + ['--model', 'qwen35-4b', '--vram-gb', '24']))
    assert res['guarded']['max_safe_concurrency'] == 169
    assert res['drift_reference']['fp32_flips'] == 0
    assert res['drift_reference']['bf16_flips'] == 4
    assert res['v8_reference']['bf16_flips'] == 2
    cfg = tmp_path / 'model.json'
    cfg.write_text(json.dumps({
        'text_config': {'hidden_size': 128, 'num_hidden_layers': 3, 'num_attention_heads': 4,
                        'torch_dtype': 'bfloat16'},
        'vision_config': {'hidden_size': 64, 'depth': 2},
    }))
    hf = json.loads(subprocess.check_output(cmd + ['--hf-config', str(cfg)]))
    assert hf['delta_vram_mib'] == 2 * 16 * 64 * 64 * 2 / 2**20
    assert hf['drift_reference'] is None and hf['base_dtype'] == 'bf16'


@pytest.mark.skipif(torch is None, reason='optional torch integration')
def test_real_cpu_torch_mixed_dtype_and_autocast() -> None:
    class Tower(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.layer = torch.nn.Linear(4, 3).bfloat16()
            self.register_buffer('offset', torch.ones(3, dtype=torch.float16))
            self.register_buffer('exact', torch.tensor([math_pi], dtype=torch.float64))
            self.register_buffer('ids', torch.arange(3))

        def forward(self, pixel_values: Any, image_grid_thw: Any) -> Any:
            assert pixel_values.dtype == torch.float32
            assert image_grid_thw is self.ids
            out = self.layer(pixel_values)
            assert out.dtype == torch.float32
            return Output(out, (out + self.offset,))

    math_pi = 3.141592653589793
    model = torch.nn.Module()
    model.visual = Tower()
    model.text = torch.nn.Linear(3, 1).half()
    saved = {k: v.clone() for k, v in model.state_dict().items()}
    x = torch.ones(4, 2, dtype=torch.bfloat16).T
    assert not x.is_contiguous()
    with torch.no_grad(), torch.autocast('cpu'), fp32_vision_guard(model):
        out = model.visual(pixel_values=x, image_grid_thw=model.visual.ids)
        assert out.pooler_output[0].dtype == out.last_hidden_state.dtype == torch.float16
        assert torch.is_autocast_enabled('cpu')
    for k, v in model.state_dict().items():
        assert v.dtype == saved[k].dtype and torch.equal(v, saved[k])
    assert not model.visual._forward_hooks and not model.visual._forward_pre_hooks


@pytest.mark.skipif(torch is None, reason='optional torch integration')
def test_tied_weights_and_list_wrapped_towers() -> None:
    model = torch.nn.Module()
    tower = torch.nn.Linear(2, 2).half()
    model.vision_tower = torch.nn.ModuleList([tower])
    model.text = torch.nn.Linear(2, 2).bfloat16()
    with fp32_vision_guard(model) as h:
        assert h.report.matched_paths == ('vision_tower.0',)
        assert tower(torch.ones(1, 2).half()).dtype == torch.bfloat16
    model.text.weight = tower.weight
    with pytest.raises(ValueError, match='shared'):
        fp32_vision_guard(model)
    assert tower.weight.dtype == torch.float16 and not tower._forward_hooks


def test_named_fields_and_mock_dtype_inference() -> None:
    model = Module(vision_model=Module(), mlp1=Module())
    model.get_input_embeddings = lambda: SimpleNamespace(weight=Tensor('float16'))
    with fp32_vision_guard(model) as handle:
        assert handle.report.matched_paths == ('vision_model', 'mlp1')
        obj = SimpleNamespace(pooler_output=Tensor('bfloat16'), last_hidden_state=Tensor('float16'))
        out = model.children['vision_model'](obj)
        assert out.pooler_output.dtype == 'float16'
        assert obj.pooler_output.dtype == 'bfloat16'
