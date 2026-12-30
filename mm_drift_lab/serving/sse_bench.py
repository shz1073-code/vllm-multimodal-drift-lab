"""Zero-dependency async SSE load generator for TTFT, TPOT, ITL, and SLA Goodput.

Supports HTTP/1.1 Transfer-Encoding: chunked streaming, reasoning_content and tool_calls deltas,
authoritative stream_options.include_usage token accounting, total per-request deadlines,
open-loop Poisson arrivals (`qps`), and multimodal base64 image payloads.
"""
from __future__ import annotations

import asyncio
from dataclasses import asdict, dataclass
import json
import math
import random
import time
from typing import Any, AsyncIterator
from urllib.parse import urlparse

STREAM_READER_LIMIT_BYTES = 4 * 1024 * 1024  # 4 MiB line/chunk buffer


@dataclass(frozen=True)
class RequestTrace:
    request_id: int
    ok: bool
    status_code: int
    ttft_ms: float
    e2e_ms: float
    tpot_ms: float
    output_tokens: int
    itls_ms: tuple[float, ...]
    error: str = ''
    sse_events: int = 0
    time_per_event_ms: float = 0.0
    usage_completion_tokens: int | None = None


def percentile(values: list[float], p: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = (len(ordered) - 1) * (p / 100.0)
    lo = int(idx)
    hi = min(len(ordered) - 1, lo + 1)
    frac = idx - lo
    return ordered[lo] * (1.0 - frac) + ordered[hi] * frac


def summarize_traces(
    traces: list[RequestTrace],
    wall_seconds: float,
    ttft_sla_ms: float = 250.0,
    tpot_sla_ms: float = 50.0,
) -> dict[str, Any]:
    """Compute P50/P95/P99 TTFT, TPOT, time-per-event, ITL, E2E, throughput, and SLA Goodput."""
    ok_rows = [t for t in traces if t.ok]
    failed = len(traces) - len(ok_rows)
    ttfts = [t.ttft_ms for t in ok_rows]
    tpots = [t.tpot_ms for t in ok_rows if t.output_tokens > 1]
    tpes = [
        t.time_per_event_ms if t.sse_events > 0 else t.tpot_ms
        for t in ok_rows
        if (t.sse_events > 1 or (t.sse_events == 0 and t.output_tokens > 1))
    ]
    e2es = [t.e2e_ms for t in ok_rows]
    itls = [ms for t in ok_rows for ms in t.itls_ms]
    total_toks = sum(t.output_tokens for t in ok_rows)
    total_events = sum(t.sse_events if t.sse_events > 0 else t.output_tokens for t in ok_rows)
    sla_ok = [
        t for t in ok_rows
        if t.ttft_ms <= ttft_sla_ms and (t.output_tokens <= 1 or t.tpot_ms <= tpot_sla_ms)
    ]
    wall = max(wall_seconds, 1e-6)
    return {
        'requests_total': len(traces),
        'requests_ok': len(ok_rows),
        'requests_failed': failed,
        'wall_seconds': round(wall, 4),
        'throughput_rps': round(len(ok_rows) / wall, 3),
        'output_tokens_total': total_toks,
        'sse_events_total': total_events,
        'output_tokens_per_sec': round(total_toks / wall, 2),
        'ttft_ms': {
            'p50': round(percentile(ttfts, 50), 2),
            'p95': round(percentile(ttfts, 95), 2),
            'p99': round(percentile(ttfts, 99), 2),
        },
        'tpot_ms': {
            'p50': round(percentile(tpots, 50), 2),
            'p95': round(percentile(tpots, 95), 2),
            'p99': round(percentile(tpots, 99), 2),
        },
        'time_per_event_ms': {
            'p50': round(percentile(tpes, 50), 2),
            'p95': round(percentile(tpes, 95), 2),
            'p99': round(percentile(tpes, 99), 2),
        },
        'itl_ms': {
            'p50': round(percentile(itls, 50), 2),
            'p95': round(percentile(itls, 95), 2),
            'p99': round(percentile(itls, 99), 2),
        },
        'e2e_ms': {
            'p50': round(percentile(e2es, 50), 2),
            'p95': round(percentile(e2es, 95), 2),
            'p99': round(percentile(e2es, 99), 2),
        },
        'sla': {
            'ttft_sla_ms': ttft_sla_ms,
            'tpot_sla_ms': tpot_sla_ms,
            'goodput_pass_rate': round(len(sla_ok) / max(1, len(traces)), 4),
            'goodput_rps': round(len(sla_ok) / wall, 3),
        },
    }


def _validate_url(url: str) -> tuple[str, str, int, str, str]:
    parsed = urlparse(url)
    if parsed.scheme not in ('http', 'https') or not parsed.hostname:
        raise ValueError(f'invalid_url_scheme_or_host:{url}')
    host = parsed.hostname
    default_port = 443 if parsed.scheme == 'https' else 80
    port = parsed.port or default_port
    path = parsed.path or '/v1/chat/completions'
    if parsed.query:
        path = f'{path}?{parsed.query}'
    host_fmt = f'[{host}]' if ':' in host else host
    host_header = host_fmt if port == default_port else f'{host_fmt}:{port}'
    return parsed.scheme, host, port, path, host_header


def _remaining_timeout(deadline: float) -> float:
    rem = deadline - time.perf_counter()
    if rem <= 0.0:
        raise asyncio.TimeoutError('request_deadline_exceeded')
    return rem


async def _iter_sse_lines(
    reader: asyncio.StreamReader,
    is_chunked: bool,
    deadline: float,
) -> AsyncIterator[bytes]:
    if not is_chunked:
        while True:
            raw_line = await asyncio.wait_for(
                reader.readline(), timeout=_remaining_timeout(deadline),
            )
            if not raw_line:
                return
            yield raw_line

    buf = b''
    while True:
        size_line = await asyncio.wait_for(
            reader.readline(), timeout=_remaining_timeout(deadline),
        )
        if not size_line:
            break
        size_token = size_line.split(b';', 1)[0].strip()
        if not size_token:
            continue
        chunk_size = int(size_token, 16)
        if chunk_size == 0:
            # Consume optional trailing headers until blank line
            while True:
                trailer = await asyncio.wait_for(
                    reader.readline(), timeout=_remaining_timeout(deadline),
                )
                if trailer in (b'', b'\r\n', b'\n'):
                    break
            break
        chunk = await asyncio.wait_for(
            reader.readexactly(chunk_size), timeout=_remaining_timeout(deadline),
        )
        # Consume chunk-terminating CRLF
        await asyncio.wait_for(reader.readline(), timeout=_remaining_timeout(deadline))
        buf += chunk
        while b'\n' in buf:
            line, buf = buf.split(b'\n', 1)
            yield line + b'\n'
    if buf:
        yield buf


async def _stream_single_request(
    request_id: int,
    url: str,
    model: str,
    prompt: str,
    max_tokens: int,
    api_key: str | None = None,
    timeout_s: float = 60.0,
    *,
    include_usage: bool = True,
    image_b64: str | None = None,
    image_mime: str = 'image/png',
) -> RequestTrace:
    if not math.isfinite(timeout_s) or timeout_s <= 0.0:
        raise ValueError('invalid_timeout_s')
    scheme, host, port, path, host_header = _validate_url(url)

    content: Any
    if image_b64 is not None:
        content = [
            {'type': 'text', 'text': prompt},
            {'type': 'image_url', 'image_url': {'url': f'data:{image_mime};base64,{image_b64}'}},
        ]
    else:
        content = prompt

    payload_obj: dict[str, Any] = {
        'model': model,
        'messages': [{'role': 'user', 'content': content}],
        'max_tokens': max_tokens,
        'temperature': 0.0,
        'stream': True,
    }
    if include_usage:
        payload_obj['stream_options'] = {'include_usage': True}
    body = json.dumps(payload_obj).encode('utf-8')
    headers = [
        f'POST {path} HTTP/1.1',
        f'Host: {host_header}',
        'Content-Type: application/json',
        'Accept: text/event-stream',
        f'Content-Length: {len(body)}',
        'Connection: close',
    ]
    if api_key:
        headers.append(f'Authorization: Bearer {api_key}')
    raw_req = ('\r\n'.join(headers) + '\r\n\r\n').encode('utf-8') + body

    started = time.perf_counter()
    deadline = started + timeout_s
    try:
        reader, writer = await asyncio.wait_for(
            asyncio.open_connection(
                host, port, ssl=(scheme == 'https'), limit=STREAM_READER_LIMIT_BYTES,
            ),
            timeout=_remaining_timeout(deadline),
        )
    except (OSError, asyncio.TimeoutError) as exc:
        return RequestTrace(
            request_id, False, 0, 0.0, (time.perf_counter() - started) * 1000.0,
            0.0, 0, (), str(exc),
        )

    try:
        writer.write(raw_req)
        await asyncio.wait_for(writer.drain(), timeout=_remaining_timeout(deadline))
        status_line = await asyncio.wait_for(
            reader.readline(), timeout=_remaining_timeout(deadline),
        )
        parts = status_line.decode('latin-1', errors='replace').split()
        status_code = int(parts[1]) if len(parts) >= 2 and parts[1].isdigit() else 0

        resp_headers: dict[str, str] = {}
        while True:
            hdr = await asyncio.wait_for(reader.readline(), timeout=_remaining_timeout(deadline))
            if hdr in (b'', b'\r\n', b'\n'):
                break
            decoded = hdr.decode('latin-1', errors='replace')
            if ':' in decoded:
                hk, hv = decoded.split(':', 1)
                resp_headers[hk.strip().lower()] = hv.strip()

        if status_code != 200:
            err_bytes = await asyncio.wait_for(
                reader.read(512), timeout=_remaining_timeout(deadline),
            )
            err_body = err_bytes.decode('utf-8', errors='replace')
            e2e = (time.perf_counter() - started) * 1000.0
            return RequestTrace(
                request_id, False, status_code, 0.0, e2e, 0.0, 0, (), err_body.strip()[:200],
            )

        is_chunked = 'chunked' in resp_headers.get('transfer-encoding', '').lower()
        event_times: list[float] = []
        usage_tokens: int | None = None

        async for raw_line in _iter_sse_lines(reader, is_chunked, deadline):
            line = raw_line.decode('utf-8', errors='replace').strip()
            if not line.startswith('data:'):
                continue
            payload = line[5:].strip()
            if payload == '[DONE]':
                break
            try:
                chunk = json.loads(payload)
            except json.JSONDecodeError:
                continue
            usage = chunk.get('usage')
            if isinstance(usage, dict) and isinstance(usage.get('completion_tokens'), int):
                usage_tokens = int(usage['completion_tokens'])
            choices = chunk.get('choices') or []
            if not choices:
                continue
            delta = choices[0].get('delta') or {}
            has_delta = bool(
                delta.get('content')
                or delta.get('reasoning_content')
                or delta.get('tool_calls')
            )
            if has_delta:
                event_times.append(time.perf_counter())

        finished = time.perf_counter()
        if not event_times and not usage_tokens:
            return RequestTrace(
                request_id, False, status_code, 0.0, (finished - started) * 1000.0,
                0.0, 0, (), 'empty_stream',
            )
        sse_events = len(event_times)
        output_tokens = (
            usage_tokens if (usage_tokens is not None and usage_tokens > 0) else sse_events
        )
        ttft_ms = ((event_times[0] - started) * 1000.0) if event_times else (
            (finished - started) * 1000.0
        )
        e2e_ms = (finished - started) * 1000.0
        itls = tuple(
            (b - a) * 1000.0 for a, b in zip(event_times[:-1], event_times[1:])
        )
        time_per_event_ms = (sum(itls) / len(itls)) if itls else 0.0
        if usage_tokens is not None and usage_tokens > 1 and event_times:
            span_ms = (
                (event_times[-1] - event_times[0]) * 1000.0
                if len(event_times) >= 2
                else max(0.0, (finished - event_times[0]) * 1000.0)
            )
            tpot_ms = span_ms / float(usage_tokens - 1)
        else:
            tpot_ms = time_per_event_ms

        return RequestTrace(
            request_id=request_id,
            ok=True,
            status_code=status_code,
            ttft_ms=ttft_ms,
            e2e_ms=e2e_ms,
            tpot_ms=tpot_ms,
            output_tokens=output_tokens,
            itls_ms=itls,
            sse_events=sse_events,
            time_per_event_ms=time_per_event_ms,
            usage_completion_tokens=usage_tokens,
        )
    except (
        OSError,
        ValueError,
        asyncio.TimeoutError,
        asyncio.LimitOverrunError,
        asyncio.IncompleteReadError,
    ) as exc:
        return RequestTrace(
            request_id, False, 0, 0.0, (time.perf_counter() - started) * 1000.0,
            0.0, 0, (), f'{type(exc).__name__}:{exc}',
        )
    finally:
        writer.close()
        try:
            await writer.wait_closed()
        except OSError:
            pass


async def run_sse_benchmark(
    url: str,
    model: str,
    prompts: list[str],
    concurrency: int = 4,
    max_tokens: int = 32,
    ttft_sla_ms: float = 250.0,
    tpot_sla_ms: float = 50.0,
    api_key: str | None = None,
    timeout_s: float = 60.0,
    *,
    qps: float | None = None,
    seed: int = 20261208,
    include_usage: bool = True,
    image_b64: str | None = None,
    image_mime: str = 'image/png',
) -> dict[str, Any]:
    """Run closed-loop concurrency or open-loop Poisson (`qps`) async SSE benchmark."""
    if concurrency < 1 or not prompts:
        raise ValueError('invalid_concurrency_or_prompts')
    _validate_url(url)
    if qps is not None and (not math.isfinite(qps) or qps <= 0.0):
        raise ValueError('invalid_qps')

    t0 = time.perf_counter()
    if qps is None:
        sem = asyncio.Semaphore(concurrency)

        async def worker(idx: int, prompt: str) -> RequestTrace:
            async with sem:
                return await _stream_single_request(
                    idx, url, model, prompt, max_tokens,
                    api_key=api_key, timeout_s=timeout_s,
                    include_usage=include_usage, image_b64=image_b64, image_mime=image_mime,
                )

        traces = await asyncio.gather(*(worker(i, p) for i, p in enumerate(prompts)))
        arrival_mode = 'closed_loop_concurrency'
    else:
        rng = random.Random(seed)
        offsets: list[float] = [0.0]
        for _ in range(len(prompts) - 1):
            offsets.append(offsets[-1] + rng.expovariate(qps))

        async def scheduled_worker(idx: int, prompt: str, offset_s: float) -> RequestTrace:
            wait_s = (t0 + offset_s) - time.perf_counter()
            if wait_s > 0.0:
                await asyncio.sleep(wait_s)
            return await _stream_single_request(
                idx, url, model, prompt, max_tokens,
                api_key=api_key, timeout_s=timeout_s,
                include_usage=include_usage, image_b64=image_b64, image_mime=image_mime,
            )

        traces = await asyncio.gather(
            *(scheduled_worker(i, p, offsets[i]) for i, p in enumerate(prompts))
        )
        arrival_mode = 'open_loop_poisson'

    wall = time.perf_counter() - t0
    summary = summarize_traces(
        list(traces), wall, ttft_sla_ms=ttft_sla_ms, tpot_sla_ms=tpot_sla_ms,
    )
    summary['concurrency'] = concurrency
    summary['arrival_mode'] = arrival_mode
    summary['target_qps'] = qps
    summary['endpoint'] = url
    summary['model'] = model
    summary['traces'] = [asdict(t) for t in traces]
    return summary


class MockSSEServer:
    """In-process deterministic OpenAI SSE server supporting chunked encoding, reasoning, usage."""

    def __init__(
        self,
        prefill_ms: float = 12.0,
        decode_ms: float = 3.0,
        tokens_per_req: int = 12,
        max_inflight: int = 4,
        *,
        chunked: bool = False,
        reasoning_tokens: int = 0,
        tool_call_events: int = 0,
        include_usage: bool = False,
        tokens_per_event: int = 1,
    ) -> None:
        self.prefill_ms = prefill_ms
        self.decode_ms = decode_ms
        self.tokens_per_req = tokens_per_req
        self.chunked = chunked
        self.reasoning_tokens = reasoning_tokens
        self.tool_call_events = tool_call_events
        self.include_usage = include_usage
        self.tokens_per_event = max(1, int(tokens_per_event))
        self.last_request_body: dict[str, Any] | None = None
        self._sem = asyncio.Semaphore(max_inflight)
        self._server: asyncio.AbstractServer | None = None
        self.port: int = 0

    async def _send_body(self, writer: asyncio.StreamWriter, payload: bytes) -> None:
        if self.chunked:
            # Split across 2 chunks occasionally to exercise mid-line chunk reassembly
            mid = len(payload) // 2
            parts = [payload[:mid], payload[mid:]] if mid > 0 else [payload]
            for part in parts:
                writer.write(f'{len(part):x}\r\n'.encode('ascii') + part + b'\r\n')
        else:
            writer.write(payload)
        await writer.drain()

    async def _handle(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        try:
            content_length = 0
            while True:
                line = await reader.readline()
                if line in (b'', b'\r\n', b'\n'):
                    break
                lower = line.decode('latin-1', errors='replace').lower()
                if lower.startswith('content-length:'):
                    content_length = int(lower.split(':', 1)[1].strip())
            if content_length > 0:
                raw_body = await reader.readexactly(content_length)
                try:
                    self.last_request_body = json.loads(raw_body.decode('utf-8'))
                except json.JSONDecodeError:
                    self.last_request_body = None

            async with self._sem:
                hdr_lines = [
                    'HTTP/1.1 200 OK',
                    'Content-Type: text/event-stream',
                    'Cache-Control: no-cache',
                ]
                if self.chunked:
                    hdr_lines.append('Transfer-Encoding: chunked')
                hdr_lines.append('Connection: close')
                writer.write(('\r\n'.join(hdr_lines) + '\r\n\r\n').encode('ascii'))
                await writer.drain()

                await asyncio.sleep(self.prefill_ms / 1000.0)
                emitted = 0
                for idx in range(self.reasoning_tokens):
                    if emitted > 0:
                        await asyncio.sleep(self.decode_ms / 1000.0)
                    chunk = json.dumps({'choices': [{'delta': {'reasoning_content': f'r{idx} '}}]})
                    await self._send_body(writer, f'data: {chunk}\n\n'.encode('utf-8'))
                    emitted += 1
                for idx in range(self.tool_call_events):
                    if emitted > 0:
                        await asyncio.sleep(self.decode_ms / 1000.0)
                    tc = [{'index': 0, 'function': {'name': 'lookup', 'arguments': f'{idx}'}}]
                    chunk = json.dumps({'choices': [{'delta': {'tool_calls': tc}}]})
                    await self._send_body(writer, f'data: {chunk}\n\n'.encode('utf-8'))
                    emitted += 1
                for idx in range(self.tokens_per_req):
                    if emitted > 0:
                        await asyncio.sleep(self.decode_ms / 1000.0)
                    chunk = json.dumps({'choices': [{'delta': {'content': f't{idx} '}}]})
                    await self._send_body(writer, f'data: {chunk}\n\n'.encode('utf-8'))
                    emitted += 1
                if self.include_usage:
                    total_comp = emitted * self.tokens_per_event
                    usage_chunk = json.dumps({
                        'choices': [],
                        'usage': {'prompt_tokens': 16, 'completion_tokens': total_comp},
                    })
                    await self._send_body(writer, f'data: {usage_chunk}\n\n'.encode('utf-8'))
                await self._send_body(writer, b'data: [DONE]\n\n')
                if self.chunked:
                    writer.write(b'0\r\n\r\n')
                    await writer.drain()
        except (OSError, asyncio.IncompleteReadError):
            pass
        finally:
            writer.close()
            try:
                await writer.wait_closed()
            except OSError:
                pass

    async def __aenter__(self) -> MockSSEServer:
        self._server = await asyncio.start_server(self._handle, '127.0.0.1', 0)
        sock = self._server.sockets[0]
        self.port = int(sock.getsockname()[1])
        return self

    async def __aexit__(self, *_: object) -> None:
        if self._server is not None:
            self._server.close()
            await self._server.wait_closed()


def run_offline_bench_demo(concurrency: int = 4, num_requests: int = 12) -> dict[str, Any]:
    """Spin up MockSSEServer on localhost and run a full TTFT/TPOT/ITL/Goodput benchmark."""
    async def _go() -> dict[str, Any]:
        async with MockSSEServer(prefill_ms=15.0, decode_ms=3.0, tokens_per_req=10) as srv:
            url = f'http://127.0.0.1:{srv.port}/v1/chat/completions'
            prompts = [f'Benchmark prompt #{i}' for i in range(num_requests)]
            res = await run_sse_benchmark(
                url, 'mock-qwen35-4b', prompts, concurrency=concurrency, max_tokens=10,
                ttft_sla_ms=100.0, tpot_sla_ms=25.0,
            )
            res.pop('traces', None)
            return res

    return asyncio.run(_go())
