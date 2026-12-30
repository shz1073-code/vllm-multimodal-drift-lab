"""P0 hardening tests for vllm_worker: HTTP 400 on missing image, chunked body, multi-LoRA."""
from __future__ import annotations

import asyncio
import json
from pathlib import Path
import sys
import types
from typing import Any, AsyncIterator

import pytest

from mm_drift_lab.serving import vllm_worker
from mm_drift_lab.serving.vllm_worker import (
    Worker,
    WorkerConfig,
    build_app,
    config_from_cli_args,
    parse_adapter_spec,
    prepare_messages,
)


def _install_fake_fastapi(monkeypatch: pytest.MonkeyPatch) -> tuple[type[Any], type[Exception]]:
    class FakeHTTPException(Exception):
        def __init__(self, status_code: int, detail: str) -> None:
            super().__init__(detail)
            self.status_code = status_code
            self.detail = detail

    class FakeRequest:
        def __init__(
            self,
            chunks: list[bytes],
            headers: dict[str, str] | None = None,
        ) -> None:
            self._chunks = chunks
            self.headers = headers or {}

        async def stream(self) -> AsyncIterator[bytes]:
            for chunk in self._chunks:
                yield chunk

        async def body(self) -> bytes:
            return b''.join(self._chunks)

    class FakeFastAPI:
        def __init__(self, lifespan: Any = None) -> None:
            self.lifespan = lifespan
            self.routes: dict[tuple[str, str], Any] = {}

        def get(self, path: str) -> Any:
            def _reg(fn: Any) -> Any:
                self.routes[('GET', path)] = fn
                return fn
            return _reg

        def post(self, path: str) -> Any:
            def _reg(fn: Any) -> Any:
                self.routes[('POST', path)] = fn
                return fn
            return _reg

    class FakeStreamingResponse:
        def __init__(self, iterator: Any, media_type: str = '') -> None:
            self.iterator = iterator
            self.media_type = media_type

    fastapi_mod = types.ModuleType('fastapi')
    fastapi_mod.FastAPI = FakeFastAPI  # type: ignore[attr-defined]
    fastapi_mod.HTTPException = FakeHTTPException  # type: ignore[attr-defined]
    fastapi_mod.Request = FakeRequest  # type: ignore[attr-defined]
    starlette_mod = types.ModuleType('starlette')
    starlette_resp = types.ModuleType('starlette.responses')
    starlette_resp.StreamingResponse = FakeStreamingResponse  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, 'fastapi', fastapi_mod)
    monkeypatch.setitem(sys.modules, 'starlette', starlette_mod)
    monkeypatch.setitem(sys.modules, 'starlette.responses', starlette_resp)

    vllm_mod = types.ModuleType('vllm')
    vllm_sp_mod = types.ModuleType('vllm.sampling_params')
    vllm_mod.SamplingParams = lambda **kw: kw  # type: ignore[attr-defined]
    vllm_sp_mod.StructuredOutputsParams = lambda **kw: kw  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, 'vllm', vllm_mod)
    monkeypatch.setitem(sys.modules, 'vllm.sampling_params', vllm_sp_mod)
    return FakeRequest, FakeHTTPException


def test_missing_and_corrupt_image_returns_http_400_and_no_global_mutation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    root = tmp_path / 'imgs'
    root.mkdir()
    missing = root / 'does_not_exist.png'
    corrupt = root / 'broken.png'
    corrupt.write_bytes(b'not-a-valid-png')

    missing_msgs = [{'role': 'user', 'content': [
        {'type': 'image', 'path': str(missing), 'sha256': '0' * 64},
    ]}]
    with pytest.raises(ValueError, match='image_not_found'):
        prepare_messages(missing_msgs, root)

    corrupt_msgs = [{'role': 'user', 'content': [
        {'type': 'image', 'path': str(corrupt), 'sha256': vllm_worker.file_sha256(corrupt)},
    ]}]
    with pytest.raises(ValueError, match='image_unreadable'):
        prepare_messages(corrupt_msgs, root)

    FakeRequest, FakeHTTPException = _install_fake_fastapi(monkeypatch)
    assert 'Request' not in vllm_worker.__dict__

    app = build_app(WorkerConfig('deterministic', root))
    # build_app must NEVER mutate module globals
    assert 'Request' not in vllm_worker.__dict__
    gen_handler = app.routes[('POST', '/v1/generate')]
    assert gen_handler.__annotations__['request'] is FakeRequest

    # Chunked POST body (no content-length header) with missing image -> HTTP 400 (never 500/413)
    payload = json.dumps({'messages': missing_msgs}).encode('utf-8')
    chunked_req = FakeRequest([payload[:16], payload[16:]], headers={})
    with pytest.raises(FakeHTTPException) as exc_info:
        asyncio.run(gen_handler(chunked_req))
    assert exc_info.value.status_code == 400
    assert 'image_not_found' in exc_info.value.detail

    # Oversized chunked POST body without content-length -> HTTP 413
    oversized_req = FakeRequest([b'x' * (130 * 1024), b'y' * (130 * 1024)], headers={})
    with pytest.raises(FakeHTTPException) as exc_big:
        asyncio.run(gen_handler(oversized_req))
    assert exc_big.value.status_code == 413

    # Non-numeric content-length -> HTTP 400
    bad_len_req = FakeRequest([b'{}'], headers={'content-length': 'abc'})
    with pytest.raises(FakeHTTPException) as exc_cl:
        asyncio.run(gen_handler(bad_len_req))
    assert exc_cl.value.status_code == 400


def test_multi_adapter_max_loras_and_cli_adapter_flag(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cfg = config_from_cli_args([
        '--mode', 'throughput',
        '--image-root', str(tmp_path),
        '--model-path', str(tmp_path / 'model'),
        '--adapter', 'desc_lora:vision_adapter:/models/desc',
        '--adapter', 'qa_lora:text_adapter:/models/qa',
        '--adapter', 'safety_lora:vision_adapter:/models/safety',
    ])
    assert len(cfg.adapters) == 3
    assert cfg.max_loras == 3
    assert cfg.adapters[0] == ('desc_lora', 'vision_adapter', '/models/desc')

    with pytest.raises(ValueError, match='invalid_adapter_spec'):
        parse_adapter_spec('missing_parts')
    with pytest.raises(ValueError, match='duplicate_adapter_id'):
        WorkerConfig('deterministic', tmp_path, adapters=(
            ('dup', 'vision_adapter', '/a'),
            ('dup', 'text_adapter', '/b'),
        ))

    # Verify Worker.start passes max_loras=max(1, len(config.adapters)) to AsyncEngineArgs
    captured_args: dict[str, Any] = {}

    class FakeAutoProcessor:
        @staticmethod
        def from_pretrained(*args: Any, **kwargs: Any) -> object:
            return object()

    class FakeAsyncEngineArgs:
        def __init__(self, **kwargs: Any) -> None:
            captured_args.update(kwargs)

    class FakeLoRARequest:
        def __init__(self, name: str, idx: int, path: str) -> None:
            self.name = name
            self.idx = idx
            self.path = path

    class FakeAsyncLLM:
        @staticmethod
        def from_engine_args(args: Any) -> Any:
            class _Eng:
                async def collective_rpc(self, method: str, timeout: int = 30) -> list[Any]:
                    return [{'split_k_one': True}]

                def shutdown(self) -> None:
                    pass

            return _Eng()

    transformers_mod = types.ModuleType('transformers')
    transformers_mod.AutoProcessor = FakeAutoProcessor  # type: ignore[attr-defined]
    vllm_mod = types.ModuleType('vllm')
    vllm_eng = types.ModuleType('vllm.engine')
    vllm_arg = types.ModuleType('vllm.engine.arg_utils')
    vllm_arg.AsyncEngineArgs = FakeAsyncEngineArgs  # type: ignore[attr-defined]
    vllm_lora = types.ModuleType('vllm.lora')
    vllm_lora_req = types.ModuleType('vllm.lora.request')
    vllm_lora_req.LoRARequest = FakeLoRARequest  # type: ignore[attr-defined]
    vllm_v1 = types.ModuleType('vllm.v1')
    vllm_v1_eng = types.ModuleType('vllm.v1.engine')
    vllm_v1_async = types.ModuleType('vllm.v1.engine.async_llm')
    vllm_v1_async.AsyncLLM = FakeAsyncLLM  # type: ignore[attr-defined]

    for name, mod in [
        ('transformers', transformers_mod),
        ('vllm', vllm_mod),
        ('vllm.engine', vllm_eng),
        ('vllm.engine.arg_utils', vllm_arg),
        ('vllm.lora', vllm_lora),
        ('vllm.lora.request', vllm_lora_req),
        ('vllm.v1', vllm_v1),
        ('vllm.v1.engine', vllm_v1_eng),
        ('vllm.v1.engine.async_llm', vllm_v1_async),
    ]:
        monkeypatch.setitem(sys.modules, name, mod)

    worker = Worker(cfg)
    asyncio.run(worker.start())
    assert captured_args['enable_lora'] is True
    assert captured_args['max_loras'] == 3
    assert set(worker.adapters.keys()) == {'desc_lora', 'qa_lora', 'safety_lora'}
