#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Async chaos load generator for 2x H100 NVL cuda-magic-box + magic-box-mesh tests.

Drives OpenAI-compatible streaming chat completions exclusively through the mesh
data plane (/v1/chat/completions) while orchestrating admin hot-reloads, KV-cache
flood escalation, compute contention, hard-kill failover, and SIGSTOP zombie-GPU
freeze/recovery scenarios.
"""

from __future__ import annotations

import argparse
import asyncio
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import datetime, timezone
import http.client
import json
import os
from pathlib import Path
import random
import re
import sys
import time
from typing import Any, Callable, Optional
import urllib.error
import urllib.parse
import urllib.request
import uuid

try:
    import httpx  # type: ignore[import-not-found]
except ImportError:
    httpx = None  # type: ignore[assignment]

try:
    import aiohttp  # type: ignore[import-not-found]
except ImportError:
    aiohttp = None  # type: ignore[assignment]


MODELS_ALL: tuple[str, ...] = (
    "nemochonk-95b",
    "qwen4-35b",
    "muse-glimmer-30b",
)

MODEL_NEMOCHONK = "nemochonk-95b"
MODEL_QWEN4 = "qwen4-35b"
MODEL_MUSE = "muse-glimmer-30b"

CHARS_PER_TOKEN = 4

# Rich technical prose corpus for deterministic, ~4 chars/token calibrated prompt generation.
_PROSE_PARAGRAPHS: tuple[str, ...] = (
    (
        "Distributed tensor-parallel inference across NVLink-bridged Hopper accelerators depends "
        "on predictable collective synchronization latency during every decoder layer. When two "
        "adjacent GPUs exchange activation shards over high-bandwidth peer links, even brief "
        "kernel preemption on a single rank delays the AllReduce barrier for the entire group. "
        "Maintaining deterministic CUDA graph capture while isolating memory allocators prevents "
        "unexpected host synchronization stalls during sustained concurrent decoding."
    ),
    (
        "Paged key-value cache allocation maps logical sequence blocks onto fixed-size physical "
        "frames inside HBM3e memory. Radix-tree prefix indexing enables multiple requests that "
        "share an identical system prompt or tool schema to reuse computed attention keys and "
        "values without repeating prefill matrix multiplications. Once physical block occupancy "
        "approaches the hard admission cap, eviction pressure forces recomputation unless the "
        "L7 admission router sheds overflow traffic before upstream queues back up."
    ),
    (
        "A two-phase streaming proxy separates pre-commit upstream dialing from post-commit "
        "server-sent event forwarding. Prior to flushing the HTTP 200 status line and the first "
        "semantic token frame to the downstream client, the router can safely retry transient "
        "connection resets or 503 responses against an alternate healthy slice. After the commit "
        "barrier is crossed, silent retries are forbidden because partial tokens have already "
        "reached the caller; upstream stalls must terminate explicitly with an error event."
    ),
    (
        "Circuit breakers protecting GPU inference slices must distinguish empty keepalive "
        "comments from genuine semantic token emission. A wedged CUDA stream or frozen worker "
        "process may leave TCP sockets open indefinitely while failing to advance generation. "
        "By tracking separate remaining budgets for time-to-first-token and inter-token decode "
        "intervals, an upstream watchdog trips the breaker deterministically and transitions the "
        "slice from CLOSED to OPEN before tail latency cascades across sibling workloads."
    ),
    (
        "Half-open recovery probing prevents thundering-herd collapses when a restarted inference "
        "engine first binds its HTTP listener. Instead of admitting hundreds of waiting client "
        "streams immediately upon cooldown expiration, active synthetic decode probes verify that "
        "the model weights are loaded, CUDA graphs are warmed, and tokens stream cleanly across "
        "multiple consecutive checks before returning the slice to CLOSED rotation."
    ),
    (
        "Co-locating heterogeneous transformer models on shared physical silicon introduces "
        "asymmetric contention across compute SMs, L2 cache lines, and HBM memory channels. "
        "Large mixture-of-experts checkpoints exhibit bursty memory-bandwidth demand during "
        "router dispatch and expert GEMM execution, whereas dense 30B backbones sustain high "
        "arithmetic intensity during long-context prefill phases. Without hardware partitioning "
        "or strict SM caps, noisy neighbors amplify inter-token latency variance."
    ),
    (
        "Observability pipelines scraping Prometheus exposition endpoints must bound line length "
        "and payload size while rejecting non-finite floating-point samples. Reconciling scraped "
        "running and waiting queue gauges with local proxy in-flight atomic counters removes the "
        "stale-window blind spot between 500ms scrape ticks, giving the composite scorer accurate "
        "real-time visibility into queue depth and KV occupancy."
    ),
    (
        "Zero-downtime configuration reloads swap immutable routing snapshots through atomic "
        "pointers so in-flight streaming connections finish under their original routing tables "
        "while newly arriving requests immediately honor updated KV hard-cap shedding policies. "
        "Validating schema invariants before publishing the new snapshot ensures malformed edits "
        "never disrupt live production serving planes."
    ),
    (
        "Quantized FP8 matrix multiplication kernels leverage dedicated Hopper tensor cores "
        "with per-block scaling factors to preserve numerical accuracy across deep transformer "
        "stacks. Careful calibration of activation scales and fused dequantization epilogues "
        "keeps throughput close to hardware rooflines while leaving sufficient HBM headroom for "
        "concurrent long-context KV allocations and CUDA graph replay workspaces."
    ),
    (
        "Structured audit logs emitted at millisecond resolution enable exact post-mortem "
        "correlation across client requests, router state transitions, engine Prometheus metrics, "
        "and NVML GPU utilization traces. Recording request start, response header receipt, first "
        "semantic token, and stream completion timestamps isolates proxy overhead from upstream "
        "prefill queueing and decode straggler effects."
    ),
    (
        "High-concurrency HTTP connection pooling requires tuned idle connection limits and "
        "distinct connect, header, write, and stream read timeouts. Disabling transparent gzip "
        "compression on SSE streams guarantees immediate chunk flushing and eliminates proxy "
        "buffering jitter when measuring true inter-token latency distributions at P95 and P99."
    ),
    (
        "Multi-tenant admission fairness relies on separating fast-fail shedding paths from "
        "long-running generation queues. When a saturated model pool rejects excess flood traffic "
        "in single-digit milliseconds with explicit retryable status codes, upstream memory pools "
        "remain stable and co-resident high-priority models on adjacent slices maintain steady "
        "time-to-first-token and decode cadence."
    ),
)

_TECHNICAL_TOPICS: tuple[str, ...] = (
    "nvlink_allreduce_barrier",
    "radix_attention_prefix_tree",
    "paged_kv_block_allocator",
    "hopper_fp8_gemm_schedule",
    "cuda_graph_capture_pool",
    "sse_commit_barrier_framing",
    "zombie_gpu_watchdog_budget",
    "half_open_synthetic_probe",
    "prometheus_delta_reconciler",
    "atomic_snapshot_hot_reload",
    "hbm3e_channel_arbitration",
    "sm_occupancy_contention",
    "l2_cache_thrashing_guard",
    "pre_first_byte_retry_gate",
    "kv_hard_cap_shedding_policy",
    "tail_latency_percentile_drift",
)

_ANALYSIS_QUESTION = (
    "Using the technical context above, write a detailed, structured engineering analysis "
    "with numbered sections covering: (1) memory and KV-cache dynamics, (2) scheduling and "
    "contention bottlenecks, (3) failure modes and isolation guarantees, and (4) concrete "
    "operational tuning recommendations. Expand each section thoroughly."
)


def now_ms() -> int:
    return int(time.time() * 1000)


def utc_iso(ts_ms: Optional[int] = None) -> str:
    sec = (ts_ms / 1000.0) if ts_ms is not None else time.time()
    return datetime.fromtimestamp(sec, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3] + "Z"


def _trim_to_chars(text: str, target_chars: int) -> str:
    if target_chars <= 0:
        return ""
    if len(text) <= target_chars:
        return text
    cut = text[:target_chars]
    last_space = cut.rfind(" ")
    if last_space > int(target_chars * 0.85):
        return cut[:last_space].rstrip()
    return cut.rstrip()


class PromptGenerator:
    """Deterministic ~4 chars/token prompt generator with shared-prefix and unique-flood modes."""

    def __init__(self) -> None:
        self._shared_prefix_cache: dict[tuple[str, str, int], str] = {}

    def build_shared_prefix(self, model: str, group_id: str, target_tokens: int) -> str:
        if target_tokens <= 0:
            return ""
        cache_key = (model, group_id, target_tokens)
        cached = self._shared_prefix_cache.get(cache_key)
        if cached is not None:
            return cached

        rng = random.Random(f"shared-prefix::{model}::{group_id}::{target_tokens}")
        target_chars = target_tokens * CHARS_PER_TOKEN
        parts: list[str] = [
            (
                f"System Architecture Specification for model {model} (group={group_id}, "
                f"target_prefix_tokens={target_tokens}). Retain all subsystem invariants below "
                f"when answering engineering diagnostics.\n"
            )
        ]
        total_len = len(parts[0])
        section_idx = 1
        while total_len < target_chars + 128:
            para = _PROSE_PARAGRAPHS[rng.randrange(len(_PROSE_PARAGRAPHS))]
            topic = _TECHNICAL_TOPICS[rng.randrange(len(_TECHNICAL_TOPICS))]
            block = (
                f"\n[Section {section_idx:03d} | Subsystem: {topic} | Rev: {rng.randrange(1000, 9999)}]\n"
                f"{para}\n"
            )
            parts.append(block)
            total_len += len(block)
            section_idx += 1

        text = _trim_to_chars("".join(parts), target_chars)
        self._shared_prefix_cache[cache_key] = text
        return text

    def build_unique_text(
        self,
        phase: str,
        model: str,
        req_id: str,
        target_tokens: int,
        include_question: bool = True,
    ) -> str:
        if target_tokens <= 0:
            return _ANALYSIS_QUESTION if include_question else ""

        nonce_hex = uuid.uuid4().hex
        rng = random.Random(f"unique::{phase}::{model}::{req_id}::{nonce_hex}")
        target_chars = target_tokens * CHARS_PER_TOKEN
        question_suffix = f"\n\n{_ANALYSIS_QUESTION}" if include_question else ""
        reserve_chars = len(question_suffix)
        body_target = max(64, target_chars - reserve_chars)

        header = (
            f"Trace Envelope | req_id={req_id} | uuid={nonce_hex} | phase={phase} | "
            f"model={model} | epoch_ticket={rng.randrange(10**9, 10**10 - 1)}\n"
        )
        parts: list[str] = [header]
        total_len = len(header)
        block_num = 1

        while total_len < body_target + 128:
            p1 = _PROSE_PARAGRAPHS[rng.randrange(len(_PROSE_PARAGRAPHS))]
            topic = _TECHNICAL_TOPICS[rng.randrange(len(_TECHNICAL_TOPICS))]
            sig = f"{rng.getrandbits(64):016x}"
            lat_us = rng.randrange(120, 48000)
            kv_pct = rng.randrange(10, 99)
            q_depth = rng.randrange(1, 64)
            block = (
                f"\n[Record {block_num:04d} | sig={sig} | topic={topic} | "
                f"lat_us={lat_us} | kv_pct={kv_pct} | queue={q_depth}]\n"
                f"{p1} Observation tag {sig[:8]} records rank delta {rng.randrange(1, 9999)} "
                f"with shard checksum {rng.getrandbits(32):08x}.\n"
            )
            parts.append(block)
            total_len += len(block)
            block_num += 1

        body = _trim_to_chars("".join(parts), body_target)
        return body + question_suffix

    def build_messages(
        self,
        phase: str,
        model: str,
        req_id: str,
        shared_prefix_tokens: int,
        unique_suffix_tokens: int,
        group_id: str = "default",
    ) -> list[dict[str, str]]:
        messages: list[dict[str, str]] = []
        if shared_prefix_tokens > 0:
            sys_prompt = self.build_shared_prefix(model, group_id, shared_prefix_tokens)
            messages.append({"role": "system", "content": sys_prompt})
        user_prompt = self.build_unique_text(
            phase=phase,
            model=model,
            req_id=req_id,
            target_tokens=unique_suffix_tokens,
            include_question=True,
        )
        messages.append({"role": "user", "content": user_prompt})
        return messages


class JsonlWriter:
    """Line-buffered append-only JSONL writer safe for async tasks on one event loop."""

    def __init__(self, path: Path, truncate: bool = False) -> None:
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)
        mode = "w" if truncate else "a"
        self._fp = self.path.open(mode, encoding="utf-8")

    def write(self, record: dict[str, Any]) -> None:
        self._fp.write(json.dumps(record, ensure_ascii=True, separators=(",", ":")) + "\n")
        self._fp.flush()

    def close(self) -> None:
        if not self._fp.closed:
            self._fp.flush()
            self._fp.close()


class EventLogger:
    """Structured event logger writing to artifacts/events.jsonl."""

    def __init__(self, artifacts_dir: Path) -> None:
        self._writer = JsonlWriter(artifacts_dir / "events.jsonl", truncate=False)

    def log(self, phase: str, event: str, detail: Optional[dict[str, Any]] = None) -> dict[str, Any]:
        ts = now_ms()
        rec: dict[str, Any] = {
            "ts_ms": ts,
            "ts_utc": utc_iso(ts),
            "phase": phase,
            "event": event,
            "detail": detail or {},
        }
        self._writer.write(rec)
        print(
            f"[{rec['ts_utc']}] [phase={phase}] {event}: {json.dumps(rec['detail'], ensure_ascii=True)}",
            flush=True,
        )
        return rec

    def close(self) -> None:
        self._writer.close()


def _data_plane_headers() -> dict[str, str]:
    headers = {
        "Content-Type": "application/json",
        "Accept": "text/event-stream",
    }
    api_key = os.environ.get("MESH_API_KEY", "").strip()
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    return headers


def _admin_headers(content_type: Optional[str] = None) -> dict[str, str]:
    headers: dict[str, str] = {}
    if content_type:
        headers["Content-Type"] = content_type
    admin_key = os.environ.get("MAGIC_BOX_ADMIN_API_KEY", "").strip()
    admin_bearer = os.environ.get("MESH_ADMIN_TOKEN", "").strip()
    if admin_key:
        headers["X-Admin-API-Key"] = admin_key
    if admin_bearer:
        headers["Authorization"] = f"Bearer {admin_bearer}"
    return headers


def _parse_error_json(raw_bytes: bytes) -> tuple[Optional[str], Optional[str]]:
    if not raw_bytes:
        return None, None
    text = raw_bytes[:16384].decode("utf-8", errors="replace").strip()
    try:
        obj = json.loads(text)
    except json.JSONDecodeError:
        return None, text[:512] if text else None
    if isinstance(obj, dict):
        err = obj.get("error")
        if isinstance(err, dict):
            code = err.get("code") or err.get("type")
            msg = err.get("message")
            return (
                str(code) if code is not None else None,
                str(msg)[:512] if msg is not None else None,
            )
        if isinstance(err, str):
            return None, err[:512]
        msg = obj.get("message") or obj.get("detail")
        if msg is not None:
            return None, str(msg)[:512]
    return None, text[:512] if text else None


class SSEAccumulator:
    """Stateful incremental SSE stream parser capturing exact per-request telemetry."""

    def __init__(self, t_start_perf: float) -> None:
        self.t_start_perf = t_start_perf
        self.t_first_token_perf: Optional[float] = None
        self.t_last_token_perf: Optional[float] = None
        self.ts_first_token_ms: Optional[int] = None
        self.output_tokens_streamed: int = 0
        self.usage_prompt_tokens: Optional[int] = None
        self.usage_completion_tokens: Optional[int] = None
        self.cached_tokens: Optional[int] = None
        self.has_usage_chunk: bool = False
        self.has_cached_tokens_field: bool = False
        self.finish_reason: Optional[str] = None
        self.stream_aborted: bool = False
        self.error_code: Optional[str] = None
        self.error_message: Optional[str] = None
        self.done_received: bool = False
        self._current_event: Optional[str] = None
        self._data_lines: list[str] = []

    def feed_line(self, raw_line: str) -> None:
        line = raw_line.rstrip("\r\n")
        if line == "":
            self._flush_event()
            return
        if line.startswith(":"):
            return
        if line.startswith("event:"):
            self._current_event = line[6:].strip()
            return
        if line.startswith("data:"):
            payload = line[5:]
            if payload.startswith(" "):
                payload = payload[1:]
            self._data_lines.append(payload)
            # Single-line JSON OpenAI events are common; also handle multi-line on blank line.
            return

    def finish(self) -> None:
        if self._data_lines or self._current_event:
            self._flush_event()

    def _flush_event(self) -> None:
        ev = self._current_event
        data_lines = self._data_lines
        self._current_event = None
        self._data_lines = []

        if not data_lines:
            if ev == "error":
                self.stream_aborted = True
                if not self.error_code:
                    self.error_code = "sse_error_event"
            return

        payload_str = "\n".join(data_lines).strip()
        if not payload_str:
            if ev == "error":
                self.stream_aborted = True
                if not self.error_code:
                    self.error_code = "sse_error_event"
            return

        if payload_str == "[DONE]":
            self.done_received = True
            return

        try:
            obj = json.loads(payload_str)
        except json.JSONDecodeError:
            if ev == "error":
                self.stream_aborted = True
                self.error_code = self.error_code or "sse_error_unparseable"
                self.error_message = payload_str[:512]
            return

        if not isinstance(obj, dict):
            return

        # Detect post-commit abort events emitted by magic-box-mesh or upstream errors.
        err_obj = obj.get("error")
        if ev == "error" or err_obj is not None:
            if isinstance(err_obj, dict):
                code = err_obj.get("code") or err_obj.get("type")
                msg = err_obj.get("message") or err_obj.get("type")
                self.error_code = str(code) if code is not None else "stream_aborted"
                self.error_message = str(msg)[:512] if msg is not None else None
            elif err_obj is not None:
                self.error_code = "stream_aborted"
                self.error_message = str(err_obj)[:512]
            else:
                self.error_code = self.error_code or "sse_error_event"
            self.stream_aborted = True
            return

        # Capture OpenAI streaming usage chunk (stream_options.include_usage=true).
        usage = obj.get("usage")
        if isinstance(usage, dict):
            self.has_usage_chunk = True
            pt = usage.get("prompt_tokens")
            ct = usage.get("completion_tokens")
            if isinstance(pt, (int, float)):
                self.usage_prompt_tokens = int(pt)
            if isinstance(ct, (int, float)):
                self.usage_completion_tokens = int(ct)
            details = usage.get("prompt_tokens_details")
            if isinstance(details, dict) and "cached_tokens" in details and details["cached_tokens"] is not None:
                try:
                    self.cached_tokens = int(details["cached_tokens"])
                    self.has_cached_tokens_field = True
                except (TypeError, ValueError):
                    pass

        choices = obj.get("choices")
        if isinstance(choices, list):
            for ch in choices:
                if not isinstance(ch, dict):
                    continue
                fr = ch.get("finish_reason")
                if fr is not None and fr != "":
                    self.finish_reason = str(fr)
                delta = ch.get("delta")
                if isinstance(delta, dict):
                    content = delta.get("content")
                    reasoning_content = delta.get("reasoning_content")
                    reasoning = delta.get("reasoning")
                    has_semantic = (
                        (isinstance(content, str) and len(content) > 0)
                        or (isinstance(reasoning_content, str) and len(reasoning_content) > 0)
                        or (isinstance(reasoning, str) and len(reasoning) > 0)
                    )
                    if has_semantic:
                        t_now = time.perf_counter()
                        if self.t_first_token_perf is None:
                            self.t_first_token_perf = t_now
                            self.ts_first_token_ms = now_ms()
                        self.t_last_token_perf = t_now
                        self.output_tokens_streamed += 1

    def finalize_metrics(self, t_end_perf: float) -> tuple[Optional[float], Optional[float], float]:
        total_ms = round((t_end_perf - self.t_start_perf) * 1000.0, 3)
        ttft_ms: Optional[float] = None
        if self.t_first_token_perf is not None:
            ttft_ms = round(max(0.0, (self.t_first_token_perf - self.t_start_perf) * 1000.0), 3)
        tpot_ms: Optional[float] = None
        if (
            self.output_tokens_streamed >= 2
            and self.t_first_token_perf is not None
            and self.t_last_token_perf is not None
        ):
            decode_span_ms = max(0.0, (self.t_last_token_perf - self.t_first_token_perf) * 1000.0)
            tpot_ms = round(decode_span_ms / float(self.output_tokens_streamed - 1), 3)
        return ttft_ms, tpot_ms, total_ms


class AsyncHttpBackend:
    """Unified async HTTP client preferring httpx, falling back to aiohttp or urllib threadpool."""

    def __init__(self) -> None:
        self.backend_name: str = "urllib"
        self._httpx_client: Any = None
        self._aiohttp_session: Any = None
        self._executor: Optional[ThreadPoolExecutor] = None

    async def __aenter__(self) -> "AsyncHttpBackend":
        if httpx is not None:
            self.backend_name = "httpx"
            self._httpx_client = httpx.AsyncClient(
                limits=httpx.Limits(max_connections=200, max_keepalive_connections=100),
                timeout=httpx.Timeout(connect=10.0, read=180.0, write=30.0, pool=30.0),
                follow_redirects=False,
            )
        elif aiohttp is not None:
            self.backend_name = "aiohttp"
            connector = aiohttp.TCPConnector(limit=200, limit_per_host=200)
            timeout = aiohttp.ClientTimeout(connect=10.0, sock_read=180.0, total=None)
            self._aiohttp_session = aiohttp.ClientSession(connector=connector, timeout=timeout)
        else:
            self.backend_name = "urllib_threadpool"
            self._executor = ThreadPoolExecutor(max_workers=200, thread_name_prefix="chaos-http")
        return self

    async def __aexit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        if self._httpx_client is not None:
            await self._httpx_client.aclose()
            self._httpx_client = None
        if self._aiohttp_session is not None:
            await self._aiohttp_session.close()
            self._aiohttp_session = None
        if self._executor is not None:
            self._executor.shutdown(wait=False)
            self._executor = None

    async def request_simple(
        self,
        method: str,
        url: str,
        headers: Optional[dict[str, str]] = None,
        content: Optional[bytes] = None,
        timeout_sec: float = 15.0,
    ) -> tuple[Optional[int], bytes, Optional[str]]:
        hdrs = headers or {}
        if self._httpx_client is not None:
            try:
                resp = await self._httpx_client.request(
                    method,
                    url,
                    headers=hdrs,
                    content=content,
                    timeout=httpx.Timeout(connect=5.0, read=timeout_sec, write=10.0, pool=10.0),
                )
                return resp.status_code, resp.content, None
            except Exception as exc:
                return None, b"", f"{type(exc).__name__}: {exc}"

        if self._aiohttp_session is not None:
            try:
                req_timeout = aiohttp.ClientTimeout(connect=5.0, sock_read=timeout_sec, total=timeout_sec + 5.0)
                async with self._aiohttp_session.request(
                    method, url, headers=hdrs, data=content, timeout=req_timeout, allow_redirects=False
                ) as resp:
                    body = await resp.read()
                    return resp.status, body, None
            except Exception as exc:
                return None, b"", f"{type(exc).__name__}: {exc}"

        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(
            self._executor,
            self._urllib_request_simple,
            method,
            url,
            hdrs,
            content,
            timeout_sec,
        )

    @staticmethod
    def _urllib_request_simple(
        method: str,
        url: str,
        headers: dict[str, str],
        content: Optional[bytes],
        timeout_sec: float,
    ) -> tuple[Optional[int], bytes, Optional[str]]:
        req = urllib.request.Request(url=url, data=content, headers=headers, method=method)
        try:
            with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
                return int(resp.status), resp.read(), None
        except urllib.error.HTTPError as exc:
            body = exc.read() if exc.fp is not None else b""
            return int(exc.code), body, None
        except Exception as exc:
            return None, b"", f"{type(exc).__name__}: {exc}"

    async def stream_chat_completion(
        self,
        url: str,
        payload: dict[str, Any],
        phase: str,
        model: str,
        req_id: str,
    ) -> dict[str, Any]:
        body_bytes = json.dumps(payload, ensure_ascii=True).encode("utf-8")
        headers = _data_plane_headers()
        if self._httpx_client is not None:
            return await self._stream_httpx(url, headers, body_bytes, phase, model, req_id)
        if self._aiohttp_session is not None:
            return await self._stream_aiohttp(url, headers, body_bytes, phase, model, req_id)
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(
            self._executor,
            self._stream_urllib,
            url,
            headers,
            body_bytes,
            phase,
            model,
            req_id,
        )

    async def _stream_httpx(
        self,
        url: str,
        headers: dict[str, str],
        body_bytes: bytes,
        phase: str,
        model: str,
        req_id: str,
    ) -> dict[str, Any]:
        ts_start = now_ms()
        t_start = time.perf_counter()
        ts_headers: Optional[int] = None
        http_status: Optional[int] = None
        x_slice: Optional[str] = None
        x_node: Optional[str] = None
        x_mesh_state: Optional[str] = None
        acc = SSEAccumulator(t_start)

        try:
            async with self._httpx_client.stream("POST", url, headers=headers, content=body_bytes) as resp:
                ts_headers = now_ms()
                http_status = int(resp.status_code)
                x_slice = resp.headers.get("x-magicbox-slice")
                x_node = resp.headers.get("x-magicbox-node")
                x_mesh_state = resp.headers.get("x-magicbox-mesh-state")

                if http_status != 200:
                    raw_err = await resp.aread()
                    acc.error_code, acc.error_message = _parse_error_json(raw_err)
                else:
                    async for line in resp.aiter_lines():
                        acc.feed_line(line)
                    acc.finish()
        except Exception as exc:
            if http_status == 200:
                acc.stream_aborted = True
            acc.error_code = acc.error_code or type(exc).__name__
            acc.error_message = acc.error_message or str(exc)[:512]

        t_end = time.perf_counter()
        ts_end = now_ms()
        if http_status == 200 and not acc.stream_aborted and not acc.done_received and acc.finish_reason is None:
            acc.stream_aborted = True
            acc.error_code = acc.error_code or "premature_eof"
            acc.error_message = acc.error_message or "SSE stream closed before [DONE] and without finish_reason"

        return _build_request_record(
            phase=phase,
            model=model,
            req_id=req_id,
            ts_start_ms=ts_start,
            ts_headers_ms=ts_headers,
            ts_end_ms=ts_end,
            t_end_perf=t_end,
            http_status=http_status,
            x_slice=x_slice,
            x_node=x_node,
            x_mesh_state=x_mesh_state,
            acc=acc,
        )

    async def _stream_aiohttp(
        self,
        url: str,
        headers: dict[str, str],
        body_bytes: bytes,
        phase: str,
        model: str,
        req_id: str,
    ) -> dict[str, Any]:
        ts_start = now_ms()
        t_start = time.perf_counter()
        ts_headers: Optional[int] = None
        http_status: Optional[int] = None
        x_slice: Optional[str] = None
        x_node: Optional[str] = None
        x_mesh_state: Optional[str] = None
        acc = SSEAccumulator(t_start)

        try:
            async with self._aiohttp_session.post(
                url, headers=headers, data=body_bytes, allow_redirects=False
            ) as resp:
                ts_headers = now_ms()
                http_status = int(resp.status)
                x_slice = resp.headers.get("X-MagicBox-Slice")
                x_node = resp.headers.get("X-MagicBox-Node")
                x_mesh_state = resp.headers.get("X-MagicBox-Mesh-State")

                if http_status != 200:
                    raw_err = await resp.read()
                    acc.error_code, acc.error_message = _parse_error_json(raw_err)
                else:
                    buf = b""
                    async for chunk in resp.content.iter_any():
                        buf += chunk
                        while b"\n" in buf:
                            raw_line, buf = buf.split(b"\n", 1)
                            acc.feed_line(raw_line.decode("utf-8", errors="replace"))
                    if buf:
                        acc.feed_line(buf.decode("utf-8", errors="replace"))
                    acc.finish()
        except Exception as exc:
            if http_status == 200:
                acc.stream_aborted = True
            acc.error_code = acc.error_code or type(exc).__name__
            acc.error_message = acc.error_message or str(exc)[:512]

        t_end = time.perf_counter()
        ts_end = now_ms()
        if http_status == 200 and not acc.stream_aborted and not acc.done_received and acc.finish_reason is None:
            acc.stream_aborted = True
            acc.error_code = acc.error_code or "premature_eof"
            acc.error_message = acc.error_message or "SSE stream closed before [DONE] and without finish_reason"

        return _build_request_record(
            phase=phase,
            model=model,
            req_id=req_id,
            ts_start_ms=ts_start,
            ts_headers_ms=ts_headers,
            ts_end_ms=ts_end,
            t_end_perf=t_end,
            http_status=http_status,
            x_slice=x_slice,
            x_node=x_node,
            x_mesh_state=x_mesh_state,
            acc=acc,
        )

    @staticmethod
    def _stream_urllib(
        url: str,
        headers: dict[str, str],
        body_bytes: bytes,
        phase: str,
        model: str,
        req_id: str,
    ) -> dict[str, Any]:
        ts_start = now_ms()
        t_start = time.perf_counter()
        ts_headers: Optional[int] = None
        http_status: Optional[int] = None
        x_slice: Optional[str] = None
        x_node: Optional[str] = None
        x_mesh_state: Optional[str] = None
        acc = SSEAccumulator(t_start)

        parsed = urllib.parse.urlparse(url)
        conn_cls = http.client.HTTPSConnection if parsed.scheme == "https" else http.client.HTTPConnection
        host = parsed.hostname or "127.0.0.1"
        port = parsed.port or (443 if parsed.scheme == "https" else 80)
        path = parsed.path or "/"
        if parsed.query:
            path = f"{path}?{parsed.query}"

        conn: Optional[http.client.HTTPConnection] = None
        try:
            conn = conn_cls(host, port, timeout=180.0)
            conn.request("POST", path, body=body_bytes, headers=headers)
            resp = conn.getresponse()
            ts_headers = now_ms()
            http_status = int(resp.status)
            x_slice = resp.getheader("X-MagicBox-Slice")
            x_node = resp.getheader("X-MagicBox-Node")
            x_mesh_state = resp.getheader("X-MagicBox-Mesh-State")

            if http_status != 200:
                raw_err = resp.read(16384)
                acc.error_code, acc.error_message = _parse_error_json(raw_err)
            else:
                while True:
                    raw_line = resp.readline()
                    if not raw_line:
                        break
                    acc.feed_line(raw_line.decode("utf-8", errors="replace"))
                acc.finish()
        except Exception as exc:
            if http_status == 200:
                acc.stream_aborted = True
            acc.error_code = acc.error_code or type(exc).__name__
            acc.error_message = acc.error_message or str(exc)[:512]
        finally:
            if conn is not None:
                try:
                    conn.close()
                except Exception:
                    pass

        t_end = time.perf_counter()
        ts_end = now_ms()
        if http_status == 200 and not acc.stream_aborted and not acc.done_received and acc.finish_reason is None:
            acc.stream_aborted = True
            acc.error_code = acc.error_code or "premature_eof"
            acc.error_message = acc.error_message or "SSE stream closed before [DONE] and without finish_reason"

        return _build_request_record(
            phase=phase,
            model=model,
            req_id=req_id,
            ts_start_ms=ts_start,
            ts_headers_ms=ts_headers,
            ts_end_ms=ts_end,
            t_end_perf=t_end,
            http_status=http_status,
            x_slice=x_slice,
            x_node=x_node,
            x_mesh_state=x_mesh_state,
            acc=acc,
        )


def _build_request_record(
    *,
    phase: str,
    model: str,
    req_id: str,
    ts_start_ms: int,
    ts_headers_ms: Optional[int],
    ts_end_ms: int,
    t_end_perf: float,
    http_status: Optional[int],
    x_slice: Optional[str],
    x_node: Optional[str],
    x_mesh_state: Optional[str],
    acc: SSEAccumulator,
) -> dict[str, Any]:
    ttft_ms, tpot_ms, total_ms = acc.finalize_metrics(t_end_perf)
    return {
        "phase": phase,
        "model": model,
        "req_id": req_id,
        "ts_start_ms": ts_start_ms,
        "ts_headers_ms": ts_headers_ms,
        "ts_first_token_ms": acc.ts_first_token_ms,
        "ts_end_ms": ts_end_ms,
        "http_status": http_status,
        "ttft_ms": ttft_ms,
        "tpot_ms": tpot_ms,
        "total_ms": total_ms,
        "output_tokens_streamed": acc.output_tokens_streamed,
        "usage_prompt_tokens": acc.usage_prompt_tokens,
        "usage_completion_tokens": acc.usage_completion_tokens,
        "cached_tokens": acc.cached_tokens,
        "has_usage_chunk": acc.has_usage_chunk,
        "has_cached_tokens_field": acc.has_cached_tokens_field,
        "finish_reason": acc.finish_reason,
        "x_magicbox_slice": x_slice,
        "x_magicbox_node": x_node,
        "x_magicbox_mesh_state": x_mesh_state,
        "stream_aborted": acc.stream_aborted,
        "error_code": acc.error_code,
        "error_message": acc.error_message,
    }


@dataclass
class PhaseCounters:
    total: int = 0
    ok_200: int = 0
    status_429: int = 0
    status_503: int = 0
    status_5xx: int = 0
    aborted: int = 0
    other_err: int = 0

    def observe(self, rec: dict[str, Any]) -> None:
        self.total += 1
        st = rec.get("http_status")
        if rec.get("stream_aborted"):
            self.aborted += 1
        elif st == 200:
            self.ok_200 += 1
        elif st == 429:
            self.status_429 += 1
        elif st == 503:
            self.status_503 += 1
        elif isinstance(st, int) and st >= 500:
            self.status_5xx += 1
        else:
            self.other_err += 1

    def to_dict(self) -> dict[str, int]:
        return {
            "total": self.total,
            "ok_200": self.ok_200,
            "status_429": self.status_429,
            "status_503": self.status_503,
            "status_5xx": self.status_5xx,
            "stream_aborted": self.aborted,
            "other_err": self.other_err,
        }


class ChaosRunner:
    """Orchestrates all chaos phases, admin hot-reloads, and subprocess fault injectors."""

    def __init__(self, args: argparse.Namespace) -> None:
        self.base_url = args.base_url.rstrip("/")
        self.admin_url = args.admin_url.rstrip("/")
        self.chat_url = f"{self.base_url}/v1/chat/completions"
        self.artifacts_dir = Path(args.artifacts_dir).resolve()
        self.artifacts_dir.mkdir(parents=True, exist_ok=True)
        self.mesh_default_yaml = Path(args.mesh_default_yaml).resolve()
        self.mesh_shed_yaml = Path(args.mesh_shed_yaml).resolve()
        self.port_30003_health_url = args.port_30003_health_url
        self.prompts = PromptGenerator()
        self.events = EventLogger(self.artifacts_dir)
        self.http = AsyncHttpBackend()
        self._req_counter = 0
        self._observed_model_slices: dict[str, str] = {}
        self._yaml_model_slices: dict[str, str] = self._extract_yaml_slice_map()

    def _next_req_id(self, phase: str, model: str) -> str:
        self._req_counter += 1
        short_model = model.split("-")[0]
        return f"{phase}-{short_model}-{self._req_counter:06d}"

    def _extract_yaml_slice_map(self) -> dict[str, str]:
        """Parse slice_id -> model/port hints from mesh YAML without external deps."""
        mapping: dict[str, str] = {}
        for path in (self.mesh_shed_yaml, self.mesh_default_yaml):
            if not path.is_file():
                continue
            try:
                text = path.read_text(encoding="utf-8")
            except OSError:
                continue
            current_model: Optional[str] = None
            current_slice: Optional[str] = None
            for raw_line in text.splitlines():
                m_model = re.search(r"^\s*model_id:\s*[\"']?([A-Za-z0-9._-]+)[\"']?", raw_line)
                if m_model:
                    current_model = m_model.group(1)
                    continue
                m_slice = re.search(r"^\s*-?\s*slice_id:\s*[\"']?([A-Za-z0-9._-]+)[\"']?", raw_line)
                if m_slice:
                    current_slice = m_slice.group(1)
                    if current_model:
                        mapping[current_model] = current_slice
                    continue
                m_ep = re.search(r"^\s*endpoint:\s*[\"']?([^\"'\s]+)[\"']?", raw_line)
                if m_ep and current_slice:
                    ep = m_ep.group(1)
                    if ":30001" in ep:
                        mapping.setdefault(MODEL_NEMOCHONK, current_slice)
                    elif ":30002" in ep:
                        mapping.setdefault(MODEL_QWEN4, current_slice)
                    elif ":30003" in ep:
                        mapping.setdefault(MODEL_MUSE, current_slice)
            if mapping:
                break
        return mapping

    def _resolve_slice_ids(self, state: dict[str, Any], model: str) -> list[str]:
        """Resolve slice_id(s) for a logical model from observed headers, YAML, or state keys."""
        candidates: list[str] = []
        obs = self._observed_model_slices.get(model)
        if obs:
            candidates.append(obs)
        ym = self._yaml_model_slices.get(model)
        if ym and ym not in candidates:
            candidates.append(ym)

        slices_map = state.get("slices") if isinstance(state.get("slices"), dict) else {}
        breakers_map = state.get("breakers") if isinstance(state.get("breakers"), dict) else {}
        all_ids = sorted(set(slices_map.keys()) | set(breakers_map.keys()))

        valid_direct = [sid for sid in candidates if sid in all_ids]
        if valid_direct:
            return valid_direct

        tokens_by_model = {
            MODEL_NEMOCHONK: ("nemochonk", "nemo", "95b", "30001"),
            MODEL_QWEN4: ("qwen4", "qwen", "35b", "30002"),
            MODEL_MUSE: ("muse", "glimmer", "30b", "30003"),
        }
        needles = tokens_by_model.get(model, (model.lower(),))
        matched: list[str] = []
        for sid in all_ids:
            sl_info = slices_map.get(sid) if isinstance(slices_map.get(sid), dict) else {}
            haystack = f"{sid} {sl_info.get('pool_id', '')}".lower()
            if any(tok in haystack for tok in needles):
                matched.append(sid)
        return matched

    async def get_admin_state(self) -> Optional[dict[str, Any]]:
        status, body, err = await self.http.request_simple(
            "GET",
            f"{self.admin_url}/admin/v1/state",
            headers=_admin_headers(),
            timeout_sec=10.0,
        )
        if status != 200 or err is not None:
            return None
        try:
            obj = json.loads(body.decode("utf-8", errors="replace"))
            return obj if isinstance(obj, dict) else None
        except json.JSONDecodeError:
            return None

    async def reload_mesh_yaml(self, phase: str, yaml_path: Path) -> bool:
        if not yaml_path.is_file():
            self.events.log(
                phase,
                "ADMIN_RELOAD_MISSING_FILE",
                {"yaml_path": str(yaml_path)},
            )
            return False
        raw_yaml = yaml_path.read_bytes()
        status, body, err = await self.http.request_simple(
            "POST",
            f"{self.admin_url}/admin/v1/reload",
            headers=_admin_headers(content_type="application/x-yaml"),
            content=raw_yaml,
            timeout_sec=15.0,
        )
        parsed_body: Any = None
        if body:
            try:
                parsed_body = json.loads(body.decode("utf-8", errors="replace"))
            except json.JSONDecodeError:
                parsed_body = body.decode("utf-8", errors="replace")[:512]
        self.events.log(
            phase,
            "ADMIN_RELOAD",
            {
                "yaml_path": str(yaml_path),
                "http_status": status,
                "response": parsed_body,
                "error": err,
            },
        )
        return status == 200

    async def wait_for_queue_drain(self, phase: str, min_wait_s: float = 15.0, max_wait_s: float = 45.0) -> None:
        t0 = time.monotonic()
        drained_logged = False
        last_summary: dict[str, Any] = {}

        while True:
            elapsed = time.monotonic() - t0
            state = await self.get_admin_state()
            if state is not None:
                stats = state.get("stats") if isinstance(state.get("stats"), dict) else {}
                active_streams = int(stats.get("active_streams", 0) or 0)
                slices_map = state.get("slices") if isinstance(state.get("slices"), dict) else {}
                qwen_ids = self._resolve_slice_ids(state, MODEL_QWEN4)
                qwen_running = 0.0
                qwen_waiting = 0.0
                qwen_kv = -1.0
                for sid in qwen_ids:
                    sl = slices_map.get(sid)
                    if isinstance(sl, dict):
                        qwen_running += float(sl.get("scraped_running", 0.0) or 0.0)
                        qwen_waiting += float(sl.get("scraped_waiting", 0.0) or 0.0)
                        if sl.get("has_kv_usage"):
                            qwen_kv = max(qwen_kv, float(sl.get("kv_usage", -1.0)))
                last_summary = {
                    "elapsed_s": round(elapsed, 2),
                    "active_streams": active_streams,
                    "qwen_slices": qwen_ids,
                    "qwen_scraped_running": qwen_running,
                    "qwen_scraped_waiting": qwen_waiting,
                    "qwen_kv_usage": round(qwen_kv, 4) if qwen_kv >= 0 else None,
                    "operational_state": state.get("operational_state"),
                }
                if active_streams == 0 and qwen_running == 0.0 and qwen_waiting == 0.0 and not drained_logged:
                    drained_logged = True
                    self.events.log(phase, "QUEUE_DRAIN_COMPLETE", last_summary)
            if elapsed >= min_wait_s and (drained_logged or elapsed >= max_wait_s):
                if not drained_logged:
                    self.events.log(phase, "QUEUE_DRAIN_TIMEOUT", last_summary)
                break
            await asyncio.sleep(1.0)

    async def wait_for_breaker_closed(
        self, phase: str, model: str, timeout_s: float = 120.0
    ) -> bool:
        t0 = time.monotonic()
        last_status: dict[str, Any] = {}
        while time.monotonic() - t0 <= timeout_s:
            state = await self.get_admin_state()
            if state is not None:
                breakers = state.get("breakers") if isinstance(state.get("breakers"), dict) else {}
                sids = self._resolve_slice_ids(state, model)
                if sids:
                    statuses = {sid: breakers.get(sid, {}) for sid in sids}
                    last_status = {
                        sid: (st.get("state") if isinstance(st, dict) else None)
                        for sid, st in statuses.items()
                    }
                    if all(st_name == "CLOSED" for st_name in last_status.values()):
                        self.events.log(
                            phase,
                            "BREAKER_CLOSED_CONFIRMED",
                            {
                                "model": model,
                                "slices": last_status,
                                "waited_s": round(time.monotonic() - t0, 2),
                            },
                        )
                        return True
            await asyncio.sleep(1.0)
        self.events.log(
            phase,
            "BREAKER_CLOSED_TIMEOUT",
            {
                "model": model,
                "slices": last_status,
                "waited_s": round(time.monotonic() - t0, 2),
            },
        )
        return False

    def set_monitor_interval_ms(self, phase: str, interval_ms: int) -> None:
        target = self.artifacts_dir / "monitor_interval_ms"
        tmp = self.artifacts_dir / f".monitor_interval_ms.{os.getpid()}.tmp"
        tmp.write_text(f"{interval_ms}\n", encoding="utf-8")
        tmp.replace(target)
        self.events.log(phase, "MONITOR_INTERVAL_SET", {"interval_ms": interval_ms, "path": str(target)})

    async def run_helper_script(
        self,
        phase: str,
        script_name: str,
        event_name: str,
        background: bool = False,
    ) -> Optional[asyncio.subprocess.Process]:
        script_path = self.artifacts_dir / script_name
        self.events.log(
            phase,
            event_name,
            {"script": str(script_path), "exists": script_path.is_file(), "background": background},
        )
        if not script_path.is_file():
            self.events.log(
                phase,
                f"{event_name}_SCRIPT_MISSING",
                {"script": str(script_path)},
            )
            return None

        if background:
            log_path = self.artifacts_dir / f"{Path(script_name).stem}.log"
            log_fp = log_path.open("ab")
            try:
                proc = await asyncio.create_subprocess_exec(
                    "bash",
                    str(script_path),
                    stdout=log_fp,
                    stderr=asyncio.subprocess.STDOUT,
                )
            finally:
                log_fp.close()
            return proc

        proc = await asyncio.create_subprocess_exec(
            "bash",
            str(script_path),
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        stdout_b, stderr_b = await proc.communicate()
        self.events.log(
            phase,
            f"{event_name}_DONE",
            {
                "script": str(script_path),
                "returncode": proc.returncode,
                "stdout": stdout_b.decode("utf-8", errors="replace").strip()[:500],
                "stderr": stderr_b.decode("utf-8", errors="replace").strip()[:500],
            },
        )
        return proc

    async def _send_one(
        self,
        *,
        phase: str,
        model: str,
        shared_prefix_tokens: int,
        unique_suffix_tokens: int,
        max_tokens: int,
        writer: JsonlWriter,
        counters: dict[str, PhaseCounters],
        group_id: str = "default",
    ) -> dict[str, Any]:
        req_id = self._next_req_id(phase, model)
        messages = self.prompts.build_messages(
            phase=phase,
            model=model,
            req_id=req_id,
            shared_prefix_tokens=shared_prefix_tokens,
            unique_suffix_tokens=unique_suffix_tokens,
            group_id=group_id,
        )
        payload = {
            "model": model,
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": 0.2,
            "stream": True,
            "stream_options": {"include_usage": True},
        }
        rec = await self.http.stream_chat_completion(
            url=self.chat_url,
            payload=payload,
            phase=phase,
            model=model,
            req_id=req_id,
        )
        if rec.get("x_magicbox_slice"):
            self._observed_model_slices[model] = str(rec["x_magicbox_slice"])
        writer.write(rec)
        counters.setdefault(model, PhaseCounters()).observe(rec)
        return rec

    async def _continuous_worker(
        self,
        *,
        phase: str,
        model: str,
        shared_prefix_tokens: int,
        unique_suffix_tokens_fn: Callable[[], int],
        max_tokens: int,
        stop_event: asyncio.Event,
        writer: JsonlWriter,
        counters: dict[str, PhaseCounters],
        group_id: str = "default",
        stagger_s: float = 0.0,
    ) -> None:
        if stagger_s > 0:
            try:
                await asyncio.wait_for(stop_event.wait(), timeout=stagger_s)
                return
            except asyncio.TimeoutError:
                pass
        while not stop_event.is_set():
            rec = await self._send_one(
                phase=phase,
                model=model,
                shared_prefix_tokens=shared_prefix_tokens,
                unique_suffix_tokens=unique_suffix_tokens_fn(),
                max_tokens=max_tokens,
                writer=writer,
                counters=counters,
                group_id=group_id,
            )
            # Avoid tight hot-spinning if router returns sub-millisecond 503 during OPEN/shedding.
            if rec.get("http_status") != 200 and (rec.get("total_ms") or 0.0) < 25.0:
                try:
                    await asyncio.wait_for(stop_event.wait(), timeout=0.05)
                except asyncio.TimeoutError:
                    pass

    async def _run_wave_flood(
        self,
        *,
        phase: str,
        model: str,
        wave_size: int,
        concurrency: int,
        unique_tokens_fn: Callable[[], int],
        max_tokens: int,
        stop_event: asyncio.Event,
        writer: JsonlWriter,
        counters: dict[str, PhaseCounters],
    ) -> None:
        wave_num = 0
        while not stop_event.is_set():
            wave_num += 1
            prompt_tokens = unique_tokens_fn()
            self.events.log(
                phase,
                "FLOOD_WAVE_START",
                {
                    "model": model,
                    "wave": wave_num,
                    "wave_size": wave_size,
                    "concurrency": concurrency,
                    "input_tokens": prompt_tokens,
                    "max_tokens": max_tokens,
                },
            )
            sem = asyncio.Semaphore(concurrency)

            async def _run_item() -> None:
                if stop_event.is_set():
                    return
                async with sem:
                    if stop_event.is_set():
                        return
                    rec = await self._send_one(
                        phase=phase,
                        model=model,
                        shared_prefix_tokens=0,
                        unique_suffix_tokens=prompt_tokens,
                        max_tokens=max_tokens,
                        writer=writer,
                        counters=counters,
                    )
                    if rec.get("http_status") != 200 and (rec.get("total_ms") or 0.0) < 25.0:
                        await asyncio.sleep(0.05)

            tasks = [asyncio.create_task(_run_item()) for _ in range(wave_size)]
            await asyncio.gather(*tasks, return_exceptions=True)

    async def run_phase_1a(self) -> None:
        phase = "1a"
        duration_s = 120.0
        writer = JsonlWriter(self.artifacts_dir / f"requests_{phase}.jsonl", truncate=True)
        counters: dict[str, PhaseCounters] = {}
        stop_event = asyncio.Event()
        self.events.log(
            phase,
            "PHASE_START",
            {
                "duration_s": duration_s,
                "models": list(MODELS_ALL),
                "concurrency_per_model": 4,
                "shared_prefix_tokens": 384,
                "unique_suffix_tokens": 128,
                "max_tokens": 128,
                "http_backend": self.http.backend_name,
            },
        )
        try:
            tasks: list[asyncio.Task[Any]] = []
            for m_idx, model in enumerate(MODELS_ALL):
                for w_idx in range(4):
                    tasks.append(
                        asyncio.create_task(
                            self._continuous_worker(
                                phase=phase,
                                model=model,
                                shared_prefix_tokens=384,
                                unique_suffix_tokens_fn=lambda: 128,
                                max_tokens=128,
                                stop_event=stop_event,
                                writer=writer,
                                counters=counters,
                                group_id="baseline",
                                stagger_s=0.05 * (m_idx * 4 + w_idx),
                            )
                        )
                    )
            await asyncio.sleep(duration_s)
            stop_event.set()
            await asyncio.gather(*tasks, return_exceptions=True)
        finally:
            writer.close()
            self.events.log(
                phase,
                "PHASE_END",
                {"counters": {m: c.to_dict() for m, c in counters.items()}},
            )

    async def run_phase_2a(self) -> None:
        phase = "2a"
        duration_s = 45.0
        writer = JsonlWriter(self.artifacts_dir / f"requests_{phase}.jsonl", truncate=True)
        counters: dict[str, PhaseCounters] = {}
        stop_event = asyncio.Event()
        self.events.log(
            phase,
            "PHASE_START",
            {
                "duration_s": duration_s,
                "mesh_yaml": str(self.mesh_default_yaml),
                "background_model": MODEL_NEMOCHONK,
                "background_concurrency": 4,
                "flood_model": MODEL_QWEN4,
                "flood_concurrency": 30,
                "flood_input_tokens": 8192,
                "flood_max_tokens": 512,
            },
        )
        try:
            await self.reload_mesh_yaml(phase, self.mesh_default_yaml)
            await asyncio.sleep(2.0)

            tasks: list[asyncio.Task[Any]] = []
            for w_idx in range(4):
                tasks.append(
                    asyncio.create_task(
                        self._continuous_worker(
                            phase=phase,
                            model=MODEL_NEMOCHONK,
                            shared_prefix_tokens=384,
                            unique_suffix_tokens_fn=lambda: 128,
                            max_tokens=128,
                            stop_event=stop_event,
                            writer=writer,
                            counters=counters,
                            group_id="bg_2a",
                            stagger_s=0.05 * w_idx,
                        )
                    )
                )
            for w_idx in range(30):
                tasks.append(
                    asyncio.create_task(
                        self._continuous_worker(
                            phase=phase,
                            model=MODEL_QWEN4,
                            shared_prefix_tokens=0,
                            unique_suffix_tokens_fn=lambda: 8192,
                            max_tokens=512,
                            stop_event=stop_event,
                            writer=writer,
                            counters=counters,
                            stagger_s=0.03 * w_idx,
                        )
                    )
                )
            await asyncio.sleep(duration_s)
            stop_event.set()
            await asyncio.gather(*tasks, return_exceptions=True)
        finally:
            writer.close()
            self.events.log(
                phase,
                "PHASE_END",
                {"counters": {m: c.to_dict() for m, c in counters.items()}},
            )

    async def run_phase_2b(self) -> None:
        phase = "2b"
        duration_s = 180.0
        writer = JsonlWriter(self.artifacts_dir / f"requests_{phase}.jsonl", truncate=True)
        counters: dict[str, PhaseCounters] = {}
        stop_event = asyncio.Event()
        current_prompt_tokens = [8192]
        escalated = [False]
        max_observed_kv = [-1.0]

        self.events.log(
            phase,
            "PHASE_START",
            {
                "duration_s": duration_s,
                "mesh_yaml": str(self.mesh_shed_yaml),
                "background_model": MODEL_NEMOCHONK,
                "background_concurrency": 4,
                "flood_model": MODEL_QWEN4,
                "flood_wave_size": 60,
                "flood_concurrency": 30,
                "initial_flood_input_tokens": 8192,
                "escalate_after_s": 60.0,
                "escalate_kv_threshold": 0.94,
                "escalate_input_tokens": 16384,
                "flood_max_tokens": 512,
            },
        )
        try:
            await self.reload_mesh_yaml(phase, self.mesh_shed_yaml)
            await self.wait_for_queue_drain(phase, min_wait_s=15.0, max_wait_s=45.0)

            phase_load_t0 = time.monotonic()

            async def _kv_monitor() -> None:
                while not stop_event.is_set():
                    try:
                        await asyncio.wait_for(stop_event.wait(), timeout=5.0)
                        break
                    except asyncio.TimeoutError:
                        pass
                    elapsed = time.monotonic() - phase_load_t0
                    state = await self.get_admin_state()
                    if state is None:
                        continue
                    slices_map = state.get("slices") if isinstance(state.get("slices"), dict) else {}
                    qwen_ids = self._resolve_slice_ids(state, MODEL_QWEN4)
                    snap_kv: dict[str, Optional[float]] = {}
                    for sid in qwen_ids:
                        sl = slices_map.get(sid)
                        if isinstance(sl, dict) and sl.get("has_kv_usage"):
                            kv = float(sl.get("kv_usage", -1.0))
                            snap_kv[sid] = round(kv, 4)
                            if kv > max_observed_kv[0]:
                                max_observed_kv[0] = kv
                        else:
                            snap_kv[sid] = None

                    if elapsed >= 60.0 and not escalated[0] and max_observed_kv[0] < 0.94:
                        escalated[0] = True
                        current_prompt_tokens[0] = 16384
                        self.events.log(
                            phase,
                            "PHASE2B_ESCALATE_16K",
                            {
                                "elapsed_s": round(elapsed, 2),
                                "max_observed_kv": round(max_observed_kv[0], 4)
                                if max_observed_kv[0] >= 0
                                else None,
                                "qwen_slice_kv": snap_kv,
                                "new_input_tokens": 16384,
                            },
                        )

            tasks: list[asyncio.Task[Any]] = []
            for w_idx in range(4):
                tasks.append(
                    asyncio.create_task(
                        self._continuous_worker(
                            phase=phase,
                            model=MODEL_NEMOCHONK,
                            shared_prefix_tokens=384,
                            unique_suffix_tokens_fn=lambda: 128,
                            max_tokens=128,
                            stop_event=stop_event,
                            writer=writer,
                            counters=counters,
                            group_id="bg_2b",
                            stagger_s=0.05 * w_idx,
                        )
                    )
                )
            tasks.append(
                asyncio.create_task(
                    self._run_wave_flood(
                        phase=phase,
                        model=MODEL_QWEN4,
                        wave_size=60,
                        concurrency=30,
                        unique_tokens_fn=lambda: current_prompt_tokens[0],
                        max_tokens=512,
                        stop_event=stop_event,
                        writer=writer,
                        counters=counters,
                    )
                )
            )
            monitor_task = asyncio.create_task(_kv_monitor())

            await asyncio.sleep(duration_s)
            stop_event.set()
            await asyncio.gather(*tasks, monitor_task, return_exceptions=True)
        finally:
            writer.close()
            self.events.log(
                phase,
                "PHASE_END",
                {
                    "max_observed_qwen_kv": round(max_observed_kv[0], 4)
                    if max_observed_kv[0] >= 0
                    else None,
                    "escalated_to_16k": escalated[0],
                    "counters": {m: c.to_dict() for m, c in counters.items()},
                },
            )

    async def run_phase_3a(self) -> None:
        phase = "3a"
        duration_s = 180.0
        writer = JsonlWriter(self.artifacts_dir / f"requests_{phase}.jsonl", truncate=True)
        counters: dict[str, PhaseCounters] = {}
        stop_event = asyncio.Event()
        self.events.log(
            phase,
            "PHASE_START",
            {
                "duration_s": duration_s,
                "models": [MODEL_NEMOCHONK, MODEL_QWEN4],
                "concurrency_per_model": 16,
                "unique_input_tokens": 2048,
                "max_tokens": 512,
            },
        )
        try:
            tasks: list[asyncio.Task[Any]] = []
            for model in (MODEL_NEMOCHONK, MODEL_QWEN4):
                for w_idx in range(16):
                    tasks.append(
                        asyncio.create_task(
                            self._continuous_worker(
                                phase=phase,
                                model=model,
                                shared_prefix_tokens=0,
                                unique_suffix_tokens_fn=lambda: 2048,
                                max_tokens=512,
                                stop_event=stop_event,
                                writer=writer,
                                counters=counters,
                                stagger_s=0.04 * w_idx,
                            )
                        )
                    )
            await asyncio.sleep(duration_s)
            stop_event.set()
            await asyncio.gather(*tasks, return_exceptions=True)
        finally:
            writer.close()
            self.events.log(
                phase,
                "PHASE_END",
                {"counters": {m: c.to_dict() for m, c in counters.items()}},
            )

    async def run_phase_3b(self) -> None:
        phase = "3b"
        duration_s = 90.0
        writer = JsonlWriter(self.artifacts_dir / f"requests_{phase}.jsonl", truncate=True)
        counters: dict[str, PhaseCounters] = {}
        stop_event = asyncio.Event()
        self.events.log(
            phase,
            "PHASE_START",
            {
                "duration_s": duration_s,
                "nemochonk_concurrency": 8,
                "muse_concurrency": 16,
                "unique_input_tokens": 1024,
                "max_tokens": 256,
            },
        )
        try:
            tasks: list[asyncio.Task[Any]] = []
            for w_idx in range(8):
                tasks.append(
                    asyncio.create_task(
                        self._continuous_worker(
                            phase=phase,
                            model=MODEL_NEMOCHONK,
                            shared_prefix_tokens=0,
                            unique_suffix_tokens_fn=lambda: 1024,
                            max_tokens=256,
                            stop_event=stop_event,
                            writer=writer,
                            counters=counters,
                            stagger_s=0.05 * w_idx,
                        )
                    )
                )
            for w_idx in range(16):
                tasks.append(
                    asyncio.create_task(
                        self._continuous_worker(
                            phase=phase,
                            model=MODEL_MUSE,
                            shared_prefix_tokens=0,
                            unique_suffix_tokens_fn=lambda: 1024,
                            max_tokens=256,
                            stop_event=stop_event,
                            writer=writer,
                            counters=counters,
                            stagger_s=0.04 * w_idx,
                        )
                    )
                )
            await asyncio.sleep(duration_s)
            stop_event.set()
            await asyncio.gather(*tasks, return_exceptions=True)
        finally:
            writer.close()
            self.events.log(
                phase,
                "PHASE_END",
                {"counters": {m: c.to_dict() for m, c in counters.items()}},
            )

    async def run_phase_4a(self) -> None:
        phase = "4a"
        base_duration_s = 240.0
        max_duration_s = 300.0
        writer = JsonlWriter(self.artifacts_dir / f"requests_{phase}.jsonl", truncate=True)
        counters: dict[str, PhaseCounters] = {}
        stop_event = asyncio.Event()
        healthy_at_mono: list[Optional[float]] = [None]
        breaker_closed_after_restart_at: list[Optional[float]] = [None]

        self.set_monitor_interval_ms(phase, 250)
        self.events.log(
            phase,
            "PHASE_START",
            {
                "base_duration_s": base_duration_s,
                "max_duration_s": max_duration_s,
                "kill_at_s": 30.0,
                "restart_at_s": 90.0,
                "models": list(MODELS_ALL),
                "concurrency_per_model": 4,
                "shared_prefix_tokens": 384,
                "unique_suffix_tokens": 128,
                "max_tokens": 128,
            },
        )
        t0 = time.monotonic()
        restart_proc: Optional[asyncio.subprocess.Process] = None
        try:
            worker_tasks: list[asyncio.Task[Any]] = []
            for m_idx, model in enumerate(MODELS_ALL):
                for w_idx in range(4):
                    worker_tasks.append(
                        asyncio.create_task(
                            self._continuous_worker(
                                phase=phase,
                                model=model,
                                shared_prefix_tokens=384,
                                unique_suffix_tokens_fn=lambda: 128,
                                max_tokens=128,
                                stop_event=stop_event,
                                writer=writer,
                                counters=counters,
                                group_id="chaos_4a",
                                stagger_s=0.05 * (m_idx * 4 + w_idx),
                            )
                        )
                    )

            async def _chaos_timeline() -> None:
                nonlocal restart_proc
                await asyncio.sleep(max(0.0, 30.0 - (time.monotonic() - t0)))
                await self.run_helper_script(phase, "kill_port_30003.sh", "HARD_KILL_30003", background=False)

                await asyncio.sleep(max(0.0, 90.0 - (time.monotonic() - t0)))
                restart_t0 = time.monotonic()
                restart_proc = await self.run_helper_script(
                    phase, "restart_port_30003.sh", "RESTART_30003", background=True
                )

                # Monitor /health on port 30003 until HTTP 200.
                while not stop_event.is_set() and (time.monotonic() - t0) < max_duration_s:
                    status, _, _ = await self.http.request_simple(
                        "GET", self.port_30003_health_url, timeout_sec=3.0
                    )
                    if status == 200:
                        now_m = time.monotonic()
                        healthy_at_mono[0] = now_m
                        self.events.log(
                            phase,
                            "PORT_30003_HEALTHY",
                            {
                                "health_url": self.port_30003_health_url,
                                "elapsed_since_restart_s": round(now_m - restart_t0, 2),
                                "elapsed_since_phase_start_s": round(now_m - t0, 2),
                            },
                        )
                        break
                    await asyncio.sleep(1.0)

                # Track post-recovery CLOSED confirmation so steady state is captured.
                while not stop_event.is_set() and (time.monotonic() - t0) < max_duration_s:
                    state = await self.get_admin_state()
                    if state is not None:
                        breakers = state.get("breakers") if isinstance(state.get("breakers"), dict) else {}
                        sids = self._resolve_slice_ids(state, MODEL_MUSE)
                        if sids and all(
                            isinstance(breakers.get(sid), dict) and breakers[sid].get("state") == "CLOSED"
                            for sid in sids
                        ):
                            breaker_closed_after_restart_at[0] = time.monotonic()
                            self.events.log(
                                phase,
                                "PORT_30003_BREAKER_RECOVERED",
                                {
                                    "slices": sids,
                                    "elapsed_since_restart_s": round(time.monotonic() - restart_t0, 2),
                                    "elapsed_since_healthy_s": round(
                                        time.monotonic() - healthy_at_mono[0], 2
                                    )
                                    if healthy_at_mono[0] is not None
                                    else None,
                                },
                            )
                            break
                    await asyncio.sleep(1.0)

            chaos_task = asyncio.create_task(_chaos_timeline())

            # Wait at least base_duration_s (240s), extending up to max_duration_s (300s)
            # if recovery completed late so post-recovery steady state is captured.
            while True:
                elapsed = time.monotonic() - t0
                if elapsed >= max_duration_s:
                    break
                if elapsed >= base_duration_s:
                    rec_t = breaker_closed_after_restart_at[0]
                    if rec_t is not None and (time.monotonic() - rec_t) >= 25.0:
                        break
                    if healthy_at_mono[0] is None and elapsed >= max_duration_s:
                        break
                await asyncio.sleep(1.0)

            stop_event.set()
            await asyncio.gather(*worker_tasks, chaos_task, return_exceptions=True)
        finally:
            writer.close()
            self.events.log(
                phase,
                "PHASE_END",
                {
                    "elapsed_s": round(time.monotonic() - t0, 2),
                    "port_30003_healthy": healthy_at_mono[0] is not None,
                    "breaker_recovered": breaker_closed_after_restart_at[0] is not None,
                    "counters": {m: c.to_dict() for m, c in counters.items()},
                },
            )

    async def run_phase_4b(self) -> None:
        phase = "4b"
        duration_s = 105.0
        writer = JsonlWriter(self.artifacts_dir / f"requests_{phase}.jsonl", truncate=True)
        counters: dict[str, PhaseCounters] = {}
        stop_event = asyncio.Event()
        frozen_active = False

        self.set_monitor_interval_ms(phase, 250)
        self.events.log(
            phase,
            "PHASE_START",
            {
                "duration_s": duration_s,
                "freeze_at_s": 15.0,
                "unfreeze_at_s": 55.0,
                "models": list(MODELS_ALL),
                "concurrency_per_model": 4,
                "shared_prefix_tokens": 384,
                "unique_suffix_tokens": 128,
                "max_tokens": 128,
            },
        )
        t0 = time.monotonic()
        try:
            await self.wait_for_breaker_closed(phase, MODEL_MUSE, timeout_s=120.0)
            t0 = time.monotonic()

            worker_tasks: list[asyncio.Task[Any]] = []
            for m_idx, model in enumerate(MODELS_ALL):
                for w_idx in range(4):
                    worker_tasks.append(
                        asyncio.create_task(
                            self._continuous_worker(
                                phase=phase,
                                model=model,
                                shared_prefix_tokens=384,
                                unique_suffix_tokens_fn=lambda: 128,
                                max_tokens=128,
                                stop_event=stop_event,
                                writer=writer,
                                counters=counters,
                                group_id="chaos_4b",
                                stagger_s=0.05 * (m_idx * 4 + w_idx),
                            )
                        )
                    )

            async def _freeze_timeline() -> None:
                nonlocal frozen_active
                await asyncio.sleep(max(0.0, 15.0 - (time.monotonic() - t0)))
                frozen_active = True
                await self.run_helper_script(phase, "freeze_port_30003.sh", "SIGSTOP_30003", background=False)

                await asyncio.sleep(max(0.0, 55.0 - (time.monotonic() - t0)))
                await self.run_helper_script(phase, "unfreeze_port_30003.sh", "SIGCONT_30003", background=False)
                frozen_active = False

            freeze_task = asyncio.create_task(_freeze_timeline())
            await asyncio.sleep(duration_s)
            stop_event.set()
            await asyncio.gather(*worker_tasks, freeze_task, return_exceptions=True)
        finally:
            if frozen_active:
                try:
                    await self.run_helper_script(
                        phase, "unfreeze_port_30003.sh", "SIGCONT_30003_SAFETY_UNFREEZE", background=False
                    )
                except Exception:
                    pass
            self.set_monitor_interval_ms(phase, 1000)
            writer.close()
            self.events.log(
                phase,
                "PHASE_END",
                {
                    "elapsed_s": round(time.monotonic() - t0, 2),
                    "counters": {m: c.to_dict() for m, c in counters.items()},
                },
            )

    async def run(self, phase_arg: str) -> None:
        phase_map: dict[str, Callable[[], Any]] = {
            "1a": self.run_phase_1a,
            "2a": self.run_phase_2a,
            "2b": self.run_phase_2b,
            "3a": self.run_phase_3a,
            "3b": self.run_phase_3b,
            "4a": self.run_phase_4a,
            "4b": self.run_phase_4b,
        }
        phases = ["1a", "2a", "2b", "3a", "3b", "4a", "4b"] if phase_arg == "all" else [phase_arg]

        async with self.http:
            try:
                for p in phases:
                    await phase_map[p]()
            finally:
                self.events.close()


def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Async chaos load generator for 2x H100 NVL cuda-magic-box + magic-box-mesh."
    )
    parser.add_argument("--base-url", default="http://127.0.0.1:8080", help="Mesh data plane base URL.")
    parser.add_argument("--admin-url", default="http://127.0.0.1:9090", help="Mesh admin plane base URL.")
    parser.add_argument("--artifacts-dir", default="./artifacts", help="Directory for telemetry JSONL and helper scripts.")
    parser.add_argument(
        "--mesh-default-yaml",
        default="./mesh_runtime_default_shed.yaml",
        help="Path to mesh YAML with fail_fast_on_all_saturated: false (Phase 2a).",
    )
    parser.add_argument(
        "--mesh-shed-yaml",
        default="./mesh_runtime.yaml",
        help="Path to mesh YAML with fail_fast_on_all_saturated: true (Phase 2b).",
    )
    parser.add_argument(
        "--phase",
        choices=["1a", "2a", "2b", "3a", "3b", "4a", "4b", "all"],
        default="all",
        help="Chaos phase to execute.",
    )
    parser.add_argument(
        "--port-30003-health-url",
        default="http://127.0.0.1:30003/health",
        help="Direct health URL polled after restarting port 30003 in Phase 4a.",
    )
    return parser.parse_args(argv)


def main(argv: Optional[list[str]] = None) -> int:
    args = parse_args(argv)
    runner = ChaosRunner(args)
    try:
        asyncio.run(runner.run(args.phase))
    except KeyboardInterrupt:
        print("\nInterrupted by user; exiting cleanly.", file=sys.stderr)
        return 130
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
