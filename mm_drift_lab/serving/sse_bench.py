"""Zero-dependency async SSE load generator for TTFT, TPOT, ITL, and SLA Goodput."""
from __future__ import annotations

import asyncio
from dataclasses import asdict, dataclass
import json
import time
from typing import Any
from urllib.parse import urlparse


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
    """Compute P50/P95/P99 TTFT, TPOT, ITL, E2E, token throughput, and SLA Goodput."""
    ok_rows = [t for t in traces if t.ok]
    failed = len(traces) - len(ok_rows)
    ttfts = [t.ttft_ms for t in ok_rows]
    tpots = [t.tpot_ms for t in ok_rows if t.output_tokens > 1]
    e2es = [t.e2e_ms for t in ok_rows]
    itls = [ms for t in ok_rows for ms in t.itls_ms]
    total_toks = sum(t.output_tokens for t in ok_rows)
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
        'output_tokens_per_sec': round(total_toks / wall, 2),
        'ttft_ms': {
            'p50': round(percentile(ttfts, 50), 2),
            'p95': round(percentile(ttfts, 95), 2),
            'p99': round(percentile(ttfts, 99), 2),
        },
        'tpot_ms': {
            'p50': round(percentile(tpots, 50), 2),
            'p95': round(percentile(tpots, 95), 2),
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


async def _stream_single_request(
    request_id: int,
    url: str,
    model: str,
    prompt: str,
    max_tokens: int,
    api_key: str | None = None,
    timeout_s: float = 60.0,
) -> RequestTrace:
    parsed = urlparse(url)
    host = parsed.hostname or '127.0.0.1'
    port = parsed.port or (443 if parsed.scheme == 'https' else 80)
    path = parsed.path or '/v1/chat/completions'
    if parsed.query:
        path = f'{path}?{parsed.query}'

    body = json.dumps({
        'model': model,
        'messages': [{'role': 'user', 'content': prompt}],
        'max_tokens': max_tokens,
        'temperature': 0.0,
        'stream': True,
    }).encode('utf-8')
    headers = [
        f'POST {path} HTTP/1.1',
        f'Host: {host}:{port}',
        'Content-Type: application/json',
        'Accept: text/event-stream',
        f'Content-Length: {len(body)}',
        'Connection: close',
    ]
    if api_key:
        headers.append(f'Authorization: Bearer {api_key}')
    raw_req = ('\r\n'.join(headers) + '\r\n\r\n').encode('utf-8') + body

    started = time.perf_counter()
    try:
        reader, writer = await asyncio.wait_for(
            asyncio.open_connection(host, port, ssl=(parsed.scheme == 'https')),
            timeout=timeout_s,
        )
    except (OSError, asyncio.TimeoutError) as exc:
        return RequestTrace(request_id, False, 0, 0.0, 0.0, 0.0, 0, (), str(exc))

    try:
        writer.write(raw_req)
        await writer.drain()
        status_line = await asyncio.wait_for(reader.readline(), timeout=timeout_s)
        parts = status_line.decode('latin-1', errors='replace').split()
        status_code = int(parts[1]) if len(parts) >= 2 and parts[1].isdigit() else 0
        # Consume response headers
        while True:
            hdr = await asyncio.wait_for(reader.readline(), timeout=timeout_s)
            if hdr in (b'', b'\r\n', b'\n'):
                break
        if status_code != 200:
            err_body = (await reader.read(512)).decode('utf-8', errors='replace')
            e2e = (time.perf_counter() - started) * 1000.0
            return RequestTrace(
                request_id, False, status_code, 0.0, e2e, 0.0, 0, (), err_body.strip()[:200],
            )

        token_times: list[float] = []
        while True:
            raw_line = await asyncio.wait_for(reader.readline(), timeout=timeout_s)
            if not raw_line:
                break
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
            choices = chunk.get('choices') or []
            if not choices:
                continue
            delta = choices[0].get('delta') or {}
            content = delta.get('content')
            if content:
                token_times.append(time.perf_counter())

        finished = time.perf_counter()
        if not token_times:
            return RequestTrace(
                request_id, False, status_code, 0.0, (finished - started) * 1000.0,
                0.0, 0, (), 'empty_stream',
            )
        ttft_ms = (token_times[0] - started) * 1000.0
        e2e_ms = (finished - started) * 1000.0
        itls = tuple(
            (b - a) * 1000.0 for a, b in zip(token_times[:-1], token_times[1:])
        )
        tpot_ms = (sum(itls) / len(itls)) if itls else 0.0
        return RequestTrace(
            request_id=request_id,
            ok=True,
            status_code=status_code,
            ttft_ms=ttft_ms,
            e2e_ms=e2e_ms,
            tpot_ms=tpot_ms,
            output_tokens=len(token_times),
            itls_ms=itls,
        )
    except (OSError, asyncio.TimeoutError) as exc:
        return RequestTrace(
            request_id, False, 0, 0.0, (time.perf_counter() - started) * 1000.0,
            0.0, 0, (), str(exc),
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
) -> dict[str, Any]:
    """Run bounded-concurrency async SSE streaming requests and aggregate latency/goodput."""
    if concurrency < 1 or not prompts:
        raise ValueError('invalid_concurrency_or_prompts')
    sem = asyncio.Semaphore(concurrency)

    async def worker(idx: int, prompt: str) -> RequestTrace:
        async with sem:
            return await _stream_single_request(
                idx, url, model, prompt, max_tokens, api_key=api_key, timeout_s=timeout_s,
            )

    t0 = time.perf_counter()
    traces = await asyncio.gather(*(worker(i, p) for i, p in enumerate(prompts)))
    wall = time.perf_counter() - t0
    summary = summarize_traces(list(traces), wall, ttft_sla_ms=ttft_sla_ms, tpot_sla_ms=tpot_sla_ms)
    summary['concurrency'] = concurrency
    summary['endpoint'] = url
    summary['model'] = model
    summary['traces'] = [asdict(t) for t in traces]
    return summary


class MockSSEServer:
    """In-process deterministic OpenAI SSE server for pure-CPU testing and offline demos."""

    def __init__(
        self,
        prefill_ms: float = 12.0,
        decode_ms: float = 3.0,
        tokens_per_req: int = 12,
        max_inflight: int = 4,
    ) -> None:
        self.prefill_ms = prefill_ms
        self.decode_ms = decode_ms
        self.tokens_per_req = tokens_per_req
        self._sem = asyncio.Semaphore(max_inflight)
        self._server: asyncio.AbstractServer | None = None
        self.port: int = 0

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
                await reader.readexactly(content_length)
            async with self._sem:
                writer.write(
                    b'HTTP/1.1 200 OK\r\n'
                    b'Content-Type: text/event-stream\r\n'
                    b'Cache-Control: no-cache\r\n'
                    b'Connection: close\r\n\r\n'
                )
                await writer.drain()
                await asyncio.sleep(self.prefill_ms / 1000.0)
                for idx in range(self.tokens_per_req):
                    if idx > 0:
                        await asyncio.sleep(self.decode_ms / 1000.0)
                    chunk = json.dumps({'choices': [{'delta': {'content': f't{idx} '}}]})
                    writer.write(f'data: {chunk}\n\n'.encode('utf-8'))
                    await writer.drain()
                writer.write(b'data: [DONE]\n\n')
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
