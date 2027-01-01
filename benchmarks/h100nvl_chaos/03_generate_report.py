#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Deterministic chaos test & benchmark report generator for 2x H100 NVL runs.

Reads all raw evidence files under artifacts/ (preflight JSON, request JSONL,
events JSONL, mesh state/metrics JSONL, SGLang metrics JSONL, nvidia-smi CSV,
sglang.bench_serving outputs, and lm-eval JSON results) and produces an
evidence-grounded chaos_test_report.md with zero fabricated numbers.
"""

from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass, field
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import re
import sys
from typing import Any, Optional

NA = "N/A (not collected)"
MODELS_ORDER: tuple[str, ...] = ("nemochonk-95b", "qwen4-35b", "muse-glimmer-30b")
PHASES_ORDER: tuple[str, ...] = ("1a", "2a", "2b", "3a", "3b", "4a", "4b")

PHASE_TITLES: dict[str, str] = {
    "1a": "Phase 1a: Baseline Multi-Model Serving & Prefix Cache",
    "2a": "Phase 2a: KV Flood Default (fail_fast_on_all_saturated=false)",
    "2b": "Phase 2b: KV Flood Shedding Active (fail_fast_on_all_saturated=true)",
    "3a": "Phase 3a: GPU 0 Compute Contention (Slow-Burn, MPS Off)",
    "3b": "Phase 3b: GPU 1 Dense-30B Noisy-Neighbor (NVLink Straggler)",
    "4a": "Phase 4a: Hard Kill & Recovery (Port 30003)",
    "4b": "Phase 4b: Zombie-GPU SIGSTOP Freeze & Recovery (Port 30003)",
}


def utc_iso(ts_ms: Optional[int]) -> str:
    if ts_ms is None:
        return NA
    return datetime.fromtimestamp(ts_ms / 1000.0, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3] + "Z"


def parse_iso_to_ms(raw: Any) -> Optional[int]:
    if raw is None:
        return None
    if isinstance(raw, (int, float)) and math.isfinite(raw):
        val = float(raw)
        if val > 1e12:
            return int(val)
        if val > 1e9:
            return int(val * 1000.0)
        return None
    if not isinstance(raw, str):
        return None
    s = raw.strip()
    if not s:
        return None
    # Try numeric string first.
    try:
        num = float(s)
        if math.isfinite(num):
            if num > 1e12:
                return int(num)
            if num > 1e9:
                return int(num * 1000.0)
    except ValueError:
        pass
    # Handle nvidia-smi timestamp format: 2027/01/01 14:24:27.123
    for fmt in ("%Y/%m/%d %H:%M:%S.%f", "%Y/%m/%d %H:%M:%S", "%Y-%m-%d %H:%M:%S.%f", "%Y-%m-%d %H:%M:%S"):
        try:
            dt = datetime.strptime(s, fmt).replace(tzinfo=timezone.utc)
            return int(dt.timestamp() * 1000.0)
        except ValueError:
            continue
    # Handle RFC3339 / ISO-8601 (including optional Z and fractional nanoseconds).
    iso = s[:-1] + "+00:00" if s.endswith("Z") else s
    # Truncate nanoseconds (>6 fractional digits) to microseconds for fromisoformat.
    iso = re.sub(r"(\.\d{6})\d+", r"\1", iso)
    try:
        dt = datetime.fromisoformat(iso)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return int(dt.timestamp() * 1000.0)
    except ValueError:
        return None


def percentile(values: list[float], q: float) -> Optional[float]:
    clean = sorted(v for v in values if isinstance(v, (int, float)) and math.isfinite(v))
    if not clean:
        return None
    if len(clean) == 1:
        return float(clean[0])
    pos = (q / 100.0) * (len(clean) - 1)
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return float(clean[lo])
    frac = pos - lo
    return float(clean[lo] + frac * (clean[hi] - clean[lo]))


def mean_val(values: list[float]) -> Optional[float]:
    clean = [float(v) for v in values if isinstance(v, (int, float)) and math.isfinite(v)]
    if not clean:
        return None
    return sum(clean) / float(len(clean))


def fmt_num(val: Optional[float], digits: int = 2, suffix: str = "") -> str:
    if val is None or not math.isfinite(val):
        return NA
    return f"{val:.{digits}f}{suffix}"


def fmt_pct(num: int, denom: int, digits: int = 2) -> str:
    if denom <= 0:
        return NA
    return f"{(100.0 * num / denom):.{digits}f}% ({num}/{denom})"


def fmt_quantiles(values: list[float], digits: int = 1, unit: str = "ms") -> str:
    if not values:
        return NA
    p50 = percentile(values, 50.0)
    p95 = percentile(values, 95.0)
    p99 = percentile(values, 99.0)
    assert p50 is not None and p95 is not None and p99 is not None
    return f"{p50:.{digits}f} / {p95:.{digits}f} / {p99:.{digits}f} {unit}"


def load_json_file(path: Path) -> Optional[Any]:
    if not path.is_file():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8", errors="replace"))
    except (OSError, json.JSONDecodeError):
        return None


def load_jsonl_file(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    rows: list[dict[str, Any]] = []
    try:
        with path.open("r", encoding="utf-8", errors="replace") as fp:
            for line in fp:
                s = line.strip()
                if not s:
                    continue
                try:
                    obj = json.loads(s)
                    if isinstance(obj, dict):
                        rows.append(obj)
                except json.JSONDecodeError:
                    continue
    except OSError:
        return []
    return rows


def parse_float_loose(raw: Any) -> Optional[float]:
    if raw is None:
        return None
    if isinstance(raw, (int, float)):
        v = float(raw)
        return v if math.isfinite(v) else None
    if isinstance(raw, str):
        m = re.search(r"[-+]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?", raw)
        if m:
            try:
                v = float(m.group(0))
                return v if math.isfinite(v) else None
            except ValueError:
                return None
    return None


@dataclass
class RequestSummary:
    total: int = 0
    ok_200: int = 0
    status_429: int = 0
    status_503: int = 0
    status_5xx: int = 0
    stream_aborted: int = 0
    other: int = 0
    ttft_ms: list[float] = field(default_factory=list)
    tpot_ms: list[float] = field(default_factory=list)
    total_ms: list[float] = field(default_factory=list)
    shed_latency_ms: list[float] = field(default_factory=list)
    has_usage_count: int = 0
    has_cached_field_count: int = 0
    cached_nonzero_count: int = 0
    sum_cached_tokens: int = 0
    sum_prompt_tokens: int = 0
    sum_output_tokens: int = 0
    ts_min_ms: Optional[int] = None
    ts_max_ms: Optional[int] = None
    slices_seen: set[str] = field(default_factory=set)

    def add(self, rec: dict[str, Any]) -> None:
        self.total += 1
        ts_start = rec.get("ts_start_ms")
        ts_end = rec.get("ts_end_ms")
        if isinstance(ts_start, (int, float)):
            ti = int(ts_start)
            self.ts_min_ms = ti if self.ts_min_ms is None else min(self.ts_min_ms, ti)
        if isinstance(ts_end, (int, float)):
            te = int(ts_end)
            self.ts_max_ms = te if self.ts_max_ms is None else max(self.ts_max_ms, te)

        sl = rec.get("x_magicbox_slice")
        if isinstance(sl, str) and sl.strip():
            self.slices_seen.add(sl.strip())

        st = rec.get("http_status")
        aborted = bool(rec.get("stream_aborted"))
        tot = parse_float_loose(rec.get("total_ms"))
        if tot is not None:
            self.total_ms.append(tot)

        if aborted:
            self.stream_aborted += 1
        elif st == 200:
            self.ok_200 += 1
        elif st == 429:
            self.status_429 += 1
            if tot is not None:
                self.shed_latency_ms.append(tot)
        elif st == 503:
            self.status_503 += 1
            if tot is not None:
                self.shed_latency_ms.append(tot)
        elif isinstance(st, int) and st >= 500:
            self.status_5xx += 1
        else:
            self.other += 1

        if st == 200 and not aborted:
            ttft = parse_float_loose(rec.get("ttft_ms"))
            tpot = parse_float_loose(rec.get("tpot_ms"))
            if ttft is not None:
                self.ttft_ms.append(ttft)
            if tpot is not None:
                self.tpot_ms.append(tpot)
            if rec.get("has_usage_chunk"):
                self.has_usage_count += 1
            if rec.get("has_cached_tokens_field"):
                self.has_cached_field_count += 1
                ct = rec.get("cached_tokens")
                if isinstance(ct, (int, float)):
                    if int(ct) > 0:
                        self.cached_nonzero_count += 1
                    self.sum_cached_tokens += int(ct)
            pt = rec.get("usage_prompt_tokens")
            if isinstance(pt, (int, float)) and int(pt) > 0:
                self.sum_prompt_tokens += int(pt)
            out_tok = rec.get("usage_completion_tokens") or rec.get("output_tokens_streamed")
            if isinstance(out_tok, (int, float)) and int(out_tok) > 0:
                self.sum_output_tokens += int(out_tok)

    @property
    def ok_rate(self) -> float:
        return (100.0 * self.ok_200 / self.total) if self.total > 0 else 0.0


@dataclass
class MeshStateSample:
    ts_ms: int
    operational_state: Optional[str]
    reload_count: Optional[int]
    stats: dict[str, Any]
    slices: dict[str, dict[str, Any]]
    breakers: dict[str, dict[str, Any]]


def load_mesh_state_samples(path: Path) -> list[MeshStateSample]:
    raw_rows = load_jsonl_file(path)
    out: list[MeshStateSample] = []
    for row in raw_rows:
        payload = row
        for wrap_key in ("state", "data", "body", "payload", "admin_state"):
            inner = row.get(wrap_key)
            if isinstance(inner, dict) and ("slices" in inner or "breakers" in inner or "operational_state" in inner):
                payload = inner
                break
        ts_ms = (
            parse_iso_to_ms(row.get("ts_epoch_ms"))
            or parse_iso_to_ms(row.get("ts_ms"))
            or parse_iso_to_ms(row.get("timestamp_ms"))
            or parse_iso_to_ms(row.get("ts"))
            or parse_iso_to_ms(row.get("ts_utc"))
            or parse_iso_to_ms(row.get("timestamp_utc"))
            or parse_iso_to_ms(payload.get("timestamp_utc"))
        )
        if ts_ms is None:
            continue
        slices = payload.get("slices") if isinstance(payload.get("slices"), dict) else {}
        breakers = payload.get("breakers") if isinstance(payload.get("breakers"), dict) else {}
        stats = payload.get("stats") if isinstance(payload.get("stats"), dict) else {}
        op_state = payload.get("operational_state")
        reload_cnt = payload.get("reload_count")
        out.append(
            MeshStateSample(
                ts_ms=ts_ms,
                operational_state=str(op_state) if op_state is not None else None,
                reload_count=int(reload_cnt) if isinstance(reload_cnt, (int, float)) else None,
                stats=stats,
                slices={k: v for k, v in slices.items() if isinstance(v, dict)},
                breakers={k: v for k, v in breakers.items() if isinstance(v, dict)},
            )
        )
    out.sort(key=lambda s: s.ts_ms)
    return out


@dataclass
class GpuSample:
    ts_ms: Optional[int]
    gpu_index: int
    util_gpu_pct: Optional[float]
    util_mem_pct: Optional[float]
    mem_used_mib: Optional[float]
    mem_total_mib: Optional[float]
    temp_c: Optional[float]
    power_w: Optional[float]


def load_nvidia_smi_csv(path: Path) -> list[GpuSample]:
    if not path.is_file():
        return []
    samples: list[GpuSample] = []
    try:
        with path.open("r", encoding="utf-8", errors="replace") as fp:
            reader = csv.reader(fp)
            rows = [r for r in reader if r and any(c.strip() for c in r)]
    except OSError:
        return []
    if not rows:
        return []

    first = [c.strip().lower() for c in rows[0]]
    has_header = any(
        k in " ".join(first)
        for k in ("timestamp", "index", "utilization", "memory.used", "temperature", "power")
    )
    col_map: dict[str, int] = {}
    start_idx = 0
    if has_header:
        start_idx = 1
        for idx, name in enumerate(first):
            if "timestamp" in name or name in ("ts", "ts_ms", "time"):
                col_map["ts"] = idx
            elif "index" in name or name == "gpu":
                col_map["index"] = idx
            elif "utilization.gpu" in name or name == "gpu_util":
                col_map["util_gpu"] = idx
            elif "utilization.memory" in name or name == "mem_util":
                col_map["util_mem"] = idx
            elif "memory.used" in name or name == "mem_used":
                col_map["mem_used"] = idx
            elif "memory.total" in name or name == "mem_total":
                col_map["mem_total"] = idx
            elif "temperature" in name:
                col_map["temp"] = idx
            elif "power" in name:
                col_map["power"] = idx
    else:
        # Standard positional fallback:
        # timestamp, index, utilization.gpu, utilization.memory, memory.used, memory.total, temperature.gpu, power.draw
        col_map = {
            "ts": 0,
            "index": 1,
            "util_gpu": 2,
            "util_mem": 3,
            "mem_used": 4,
            "mem_total": 5,
            "temp": 6,
            "power": 7,
        }

    def _cell(row: list[str], key: str) -> Optional[str]:
        idx = col_map.get(key)
        if idx is None or idx >= len(row):
            return None
        return row[idx].strip()

    for row in rows[start_idx:]:
        idx_val = parse_float_loose(_cell(row, "index"))
        if idx_val is None:
            continue
        samples.append(
            GpuSample(
                ts_ms=parse_iso_to_ms(_cell(row, "ts")),
                gpu_index=int(idx_val),
                util_gpu_pct=parse_float_loose(_cell(row, "util_gpu")),
                util_mem_pct=parse_float_loose(_cell(row, "util_mem")),
                mem_used_mib=parse_float_loose(_cell(row, "mem_used")),
                mem_total_mib=parse_float_loose(_cell(row, "mem_total")),
                temp_c=parse_float_loose(_cell(row, "temp")),
                power_w=parse_float_loose(_cell(row, "power")),
            )
        )
    return samples


def parse_prom_text(text: str) -> list[tuple[str, dict[str, str], float]]:
    out: list[tuple[str, dict[str, str], float]] = []
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        m = re.match(r"^([a-zA-Z_:][a-zA-Z0-9_:]*)(?:\{([^}]*)\})?\s+([^\s]+)", line)
        if not m:
            continue
        name, label_str, val_str = m.group(1), m.group(2), m.group(3)
        try:
            val = float(val_str)
        except ValueError:
            continue
        if not math.isfinite(val):
            continue
        labels: dict[str, str] = {}
        if label_str:
            for lm in re.finditer(r'([a-zA-Z_][a-zA-Z0-9_]*)="((?:\\.|[^"\\])*)"', label_str):
                labels[lm.group(1)] = lm.group(2)
        out.append((name, labels, val))
    return out


def _parse_series_key(series_key: str) -> tuple[str, dict[str, str]]:
    m = re.match(r"^([a-zA-Z_:][a-zA-Z0-9_:]*)(?:\{([^}]*)\})?$", series_key.strip())
    if not m:
        return series_key.strip(), {}
    name, label_str = m.group(1), m.group(2)
    labels: dict[str, str] = {}
    if label_str:
        for lm in re.finditer(r'([a-zA-Z_][a-zA-Z0-9_]*)="((?:\\.|[^"\\])*)"', label_str):
            labels[lm.group(1)] = lm.group(2)
    return name, labels


def load_mesh_metrics_summary(path: Path) -> dict[str, Any]:
    rows = load_jsonl_file(path)
    if not rows:
        return {}
    max_counters: dict[str, float] = {}
    max_kv_by_slice: dict[str, float] = {}
    max_trips_by_slice: dict[str, int] = {}
    sample_count = 0

    def _consume(name: str, labels: dict[str, str], val: float) -> None:
        if name in (
            "magic_box_mesh_requests_total",
            "magic_box_mesh_pre_first_byte_retries_total",
            "magic_box_mesh_post_first_byte_aborts_total",
            "magic_box_mesh_client_cancellations_total",
            "magic_box_mesh_rejected_503_total",
            "magic_box_mesh_rejected_413_total",
            "magic_box_mesh_config_reloads_total",
            "magic_box_mesh_active_streams",
            "magic_box_mesh_prefix_cache_blocks",
        ):
            prev = max_counters.get(name)
            if prev is None or val > prev:
                max_counters[name] = val
        elif name == "magic_box_mesh_slice_kv_usage":
            sid = labels.get("slice_id", "unknown")
            prev = max_kv_by_slice.get(sid)
            if prev is None or val > prev:
                max_kv_by_slice[sid] = val
        elif name == "magic_box_mesh_slice_breaker_trips_total":
            sid = labels.get("slice_id", "unknown")
            prev_i = max_trips_by_slice.get(sid, 0)
            if int(val) > prev_i:
                max_trips_by_slice[sid] = int(val)

    for row in rows:
        metrics_dict = row.get("metrics")
        if isinstance(metrics_dict, dict):
            sample_count += 1
            for skey, raw_v in metrics_dict.items():
                val = parse_float_loose(raw_v)
                if val is None:
                    continue
                name, labels = _parse_series_key(str(skey))
                _consume(name, labels, val)
            continue

        prom_text = None
        for k in ("metrics", "body", "text", "raw", "prometheus"):
            if isinstance(row.get(k), str):
                prom_text = row[k]
                break
        if prom_text is None:
            continue
        sample_count += 1
        for name, labels, val in parse_prom_text(prom_text):
            _consume(name, labels, val)

    return {
        "samples": sample_count,
        "max_counters": max_counters,
        "max_kv_by_slice": max_kv_by_slice,
        "max_trips_by_slice": max_trips_by_slice,
    }


def load_sglang_metrics_samples(path: Path) -> list[dict[str, Any]]:
    rows = load_jsonl_file(path)
    out: list[dict[str, Any]] = []
    port_labels = {
        "30001": "nemochonk-95b (:30001)",
        "30002": "qwen4-35b (:30002)",
        "30003": "muse-glimmer-30b (:30003)",
    }

    def _apply_metric(entry: dict[str, Any], name: str, val: float) -> None:
        norm = name.replace("sglang_", "sglang:")
        if norm in ("sglang:token_usage", "llamacpp:kv_cache_usage_ratio"):
            entry["token_usage"] = max(entry.get("token_usage", -1.0), val)
        elif norm in ("sglang:num_running_reqs", "llamacpp:requests_processing"):
            entry["num_running_reqs"] = max(entry.get("num_running_reqs", 0.0), val)
        elif norm in ("sglang:num_queue_reqs", "sglang:num_prefill_prealloc_queue_reqs", "llamacpp:requests_deferred"):
            entry["num_queue_reqs"] = entry.get("num_queue_reqs", 0.0) + val
        elif norm == "sglang:cache_hit_rate":
            entry["cache_hit_rate"] = max(entry.get("cache_hit_rate", -1.0), val)
        elif norm == "sglang:gen_throughput":
            entry["gen_throughput"] = max(entry.get("gen_throughput", 0.0), val)

    for row in rows:
        ts_ms = (
            parse_iso_to_ms(row.get("ts_epoch_ms"))
            or parse_iso_to_ms(row.get("ts_ms"))
            or parse_iso_to_ms(row.get("timestamp_ms"))
            or parse_iso_to_ms(row.get("ts"))
            or parse_iso_to_ms(row.get("ts_utc"))
        )

        # Format A (02_start_mesh_and_monitors.sh): {"ts_epoch_ms": ..., "ports": {"30001": {"ok": true, "series": {...}}}}
        ports_map = row.get("ports")
        if isinstance(ports_map, dict):
            for port_key, pdata in ports_map.items():
                if not isinstance(pdata, dict) or not pdata.get("ok"):
                    continue
                series = pdata.get("series")
                if not isinstance(series, dict):
                    continue
                entry: dict[str, Any] = {
                    "ts_ms": ts_ms,
                    "target": port_labels.get(str(port_key), f"port:{port_key}"),
                }
                for skey, raw_v in series.items():
                    val = parse_float_loose(raw_v)
                    if val is None:
                        continue
                    mname, _ = _parse_series_key(str(skey))
                    _apply_metric(entry, mname, val)
                out.append(entry)
            continue

        # Format B: Flat per-port JSONL with pre-parsed fields or raw Prometheus text.
        target = str(row.get("model") or row.get("slice_id") or row.get("port") or row.get("endpoint") or "unknown")
        entry = {"ts_ms": ts_ms, "target": port_labels.get(target, target)}
        for key in ("token_usage", "num_running_reqs", "num_queue_reqs", "cache_hit_rate", "gen_throughput"):
            val = parse_float_loose(row.get(key))
            if val is not None:
                entry[key] = val

        prom_text = None
        for k in ("metrics", "body", "text", "raw", "prometheus"):
            if isinstance(row.get(k), str):
                prom_text = row[k]
                break
        if prom_text:
            for name, _, val in parse_prom_text(prom_text):
                _apply_metric(entry, name, val)
        out.append(entry)
    return out


def parse_mesh_yaml_config(path: Optional[Path]) -> dict[str, Any]:
    if path is None or not path.is_file():
        return {}
    try:
        text = path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return {}
    cfg: dict[str, Any] = {"model_to_slice": {}}
    for key in (
        "kv_soft_cap",
        "kv_hard_cap",
        "ttft_timeout_ms",
        "max_tbt_stall_ms",
        "open_cooldown_ms",
        "scrape_interval_ms",
        "consecutive_stalls_to_trip",
        "consecutive_5xx_to_trip",
    ):
        m = re.search(rf"^\s*{key}:\s*([0-9.]+)", text, flags=re.MULTILINE)
        if m:
            cfg[key] = parse_float_loose(m.group(1))
    current_model: Optional[str] = None
    current_slice: Optional[str] = None
    for raw_line in text.splitlines():
        m_m = re.search(r"^\s*model_id:\s*[\"']?([A-Za-z0-9._-]+)[\"']?", raw_line)
        if m_m:
            current_model = m_m.group(1)
            continue
        m_s = re.search(r"^\s*-?\s*slice_id:\s*[\"']?([A-Za-z0-9._-]+)[\"']?", raw_line)
        if m_s:
            current_slice = m_s.group(1)
            if current_model:
                cfg["model_to_slice"][current_model] = current_slice
            continue
        m_ep = re.search(r"^\s*endpoint:\s*[\"']?([^\"'\s]+)[\"']?", raw_line)
        if m_ep and current_slice:
            ep = m_ep.group(1)
            if ":30001" in ep:
                cfg["model_to_slice"].setdefault("nemochonk-95b", current_slice)
            elif ":30002" in ep:
                cfg["model_to_slice"].setdefault("qwen4-35b", current_slice)
            elif ":30003" in ep:
                cfg["model_to_slice"].setdefault("muse-glimmer-30b", current_slice)
    return cfg


def resolve_slice_for_model(
    model: str,
    mesh_cfg: dict[str, Any],
    phase_summaries: dict[str, dict[str, RequestSummary]],
    state_samples: list[MeshStateSample],
) -> Optional[str]:
    # 1. Observed X-MagicBox-Slice response header from actual requests.
    for p_map in phase_summaries.values():
        s = p_map.get(model)
        if s and s.slices_seen:
            return sorted(s.slices_seen)[0]
    # 2. Parsed mesh YAML mapping.
    m2s = mesh_cfg.get("model_to_slice")
    if isinstance(m2s, dict) and model in m2s:
        return str(m2s[model])
    # 3. Heuristic match on slice_id / pool_id from mesh_state.jsonl.
    needles = {
        "nemochonk-95b": ("nemochonk", "nemo", "95b", "30001"),
        "qwen4-35b": ("qwen4", "qwen", "35b", "30002"),
        "muse-glimmer-30b": ("muse", "glimmer", "30b", "30003"),
    }.get(model, (model.lower(),))
    for samp in state_samples:
        all_ids = sorted(set(samp.slices.keys()) | set(samp.breakers.keys()))
        for sid in all_ids:
            pool = str(samp.slices.get(sid, {}).get("pool_id", ""))
            if any(tok in f"{sid} {pool}".lower() for tok in needles):
                return sid
    return None


def find_phase_window(
    phase: str,
    events: list[dict[str, Any]],
    req_rows: list[dict[str, Any]],
) -> tuple[Optional[int], Optional[int]]:
    starts = [
        int(e["ts_ms"])
        for e in events
        if e.get("phase") == phase and e.get("event") == "PHASE_START" and isinstance(e.get("ts_ms"), (int, float))
    ]
    ends = [
        int(e["ts_ms"])
        for e in events
        if e.get("phase") == phase and e.get("event") == "PHASE_END" and isinstance(e.get("ts_ms"), (int, float))
    ]
    t_start = starts[-1] if starts else None
    t_end = ends[-1] if ends else None
    if t_start is None or t_end is None:
        r_starts = [int(r["ts_start_ms"]) for r in req_rows if isinstance(r.get("ts_start_ms"), (int, float))]
        r_ends = [int(r["ts_end_ms"]) for r in req_rows if isinstance(r.get("ts_end_ms"), (int, float))]
        if t_start is None and r_starts:
            t_start = min(r_starts)
        if t_end is None and r_ends:
            t_end = max(r_ends)
    return t_start, t_end


def analyze_breaker_phase(
    phase: str,
    fault_event_name: str,
    recovery_trigger_event_name: str,
    healthy_event_name: Optional[str],
    target_model: str,
    target_slice: Optional[str],
    events: list[dict[str, Any]],
    req_rows: list[dict[str, Any]],
    state_samples: list[MeshStateSample],
    window: tuple[Optional[int], Optional[int]],
) -> dict[str, Any]:
    res: dict[str, Any] = {
        "phase": phase,
        "target_slice": target_slice,
        "fault_ts_ms": None,
        "recovery_trigger_ts_ms": None,
        "healthy_ts_ms": None,
        "open_detected_ts_ms": None,
        "open_go_transition_ts_ms": None,
        "detection_latency_poll_ms": None,
        "detection_latency_go_ms": None,
        "closed_recovered_ts_ms": None,
        "recovery_from_trigger_ms": None,
        "recovery_from_healthy_ms": None,
        "open_intervals_ms": [],
        "half_open_intervals_ms": [],
        "open_fast_fail_ms": [],
        "thundering_herd_requests": None,
        "max_half_open_in_flight": None,
        "last_trip_reason": None,
        "saw_half_open": False,
        "state_sample_count": 0,
    }
    w_start, w_end = window
    if w_start is None or w_end is None:
        return res

    phase_events = [e for e in events if e.get("phase") == phase and isinstance(e.get("ts_ms"), (int, float))]
    for ev in phase_events:
        ename = ev.get("event")
        ts = int(ev["ts_ms"])
        if ename == fault_event_name and res["fault_ts_ms"] is None:
            res["fault_ts_ms"] = ts
        elif ename == recovery_trigger_event_name and res["recovery_trigger_ts_ms"] is None:
            res["recovery_trigger_ts_ms"] = ts
        elif healthy_event_name and ename == healthy_event_name and res["healthy_ts_ms"] is None:
            res["healthy_ts_ms"] = ts

    if target_slice is None:
        return res

    window_states = [s for s in state_samples if w_start - 2000 <= s.ts_ms <= w_end + 5000]
    res["state_sample_count"] = len(window_states)
    if not window_states:
        return res

    open_intervals: list[tuple[int, int]] = []
    half_open_intervals: list[tuple[int, int]] = []
    cur_open_start: Optional[int] = None
    cur_ho_start: Optional[int] = None
    max_ho_inflight = 0
    saw_open_after_fault = False

    fault_ts = res["fault_ts_ms"]
    rec_ts = res["recovery_trigger_ts_ms"]
    healthy_ts = res["healthy_ts_ms"]

    for samp in window_states:
        b = samp.breakers.get(target_slice)
        if not isinstance(b, dict):
            continue
        st = str(b.get("state", "")).upper()
        ho_inf = b.get("half_open_in_flight")
        if isinstance(ho_inf, (int, float)):
            max_ho_inflight = max(max_ho_inflight, int(ho_inf))

        if st == "OPEN":
            if cur_open_start is None:
                cur_open_start = samp.ts_ms
            if fault_ts is not None and samp.ts_ms >= fault_ts and not saw_open_after_fault:
                saw_open_after_fault = True
                res["open_detected_ts_ms"] = samp.ts_ms
                res["detection_latency_poll_ms"] = float(samp.ts_ms - fault_ts)
                if b.get("last_trip_reason"):
                    res["last_trip_reason"] = str(b["last_trip_reason"])
                go_tr_ms = parse_iso_to_ms(b.get("last_transition_at"))
                if go_tr_ms is not None and go_tr_ms >= fault_ts - 5000:
                    res["open_go_transition_ts_ms"] = go_tr_ms
                    res["detection_latency_go_ms"] = float(max(0, go_tr_ms - fault_ts))
        else:
            if cur_open_start is not None:
                open_intervals.append((cur_open_start, samp.ts_ms))
                cur_open_start = None

        if st == "HALF_OPEN":
            res["saw_half_open"] = True
            if cur_ho_start is None:
                go_ho_ms = parse_iso_to_ms(b.get("last_transition_at"))
                cur_ho_start = go_ho_ms if (go_ho_ms is not None and abs(go_ho_ms - samp.ts_ms) <= 5000) else samp.ts_ms
        else:
            if cur_ho_start is not None:
                go_end_ms = parse_iso_to_ms(b.get("last_transition_at"))
                ho_end_ms = go_end_ms if (go_end_ms is not None and go_end_ms >= cur_ho_start and go_end_ms <= samp.ts_ms) else samp.ts_ms
                half_open_intervals.append((cur_ho_start, ho_end_ms))
                cur_ho_start = None

        if st == "CLOSED" and saw_open_after_fault and rec_ts is not None and samp.ts_ms >= rec_ts:
            if res["closed_recovered_ts_ms"] is None:
                res["closed_recovered_ts_ms"] = samp.ts_ms
                res["recovery_from_trigger_ms"] = float(samp.ts_ms - rec_ts)
                if healthy_ts is not None and samp.ts_ms >= healthy_ts:
                    res["recovery_from_healthy_ms"] = float(samp.ts_ms - healthy_ts)

    if cur_open_start is not None:
        open_intervals.append((cur_open_start, window_states[-1].ts_ms))
    if cur_ho_start is not None:
        half_open_intervals.append((cur_ho_start, window_states[-1].ts_ms))

    res["open_intervals_ms"] = open_intervals
    res["half_open_intervals_ms"] = half_open_intervals
    res["max_half_open_in_flight"] = max_ho_inflight

    # Fast-fail latency during OPEN intervals and Thundering Herd count during HALF_OPEN intervals.
    fast_fails: list[float] = []
    thundering_herd = 0
    for r in req_rows:
        if r.get("model") != target_model:
            continue
        ts_start = r.get("ts_start_ms")
        ts_hdr = r.get("ts_headers_ms")
        tot = parse_float_loose(r.get("total_ms"))
        if isinstance(ts_start, (int, float)):
            ts_s = int(ts_start)
            if r.get("http_status") == 503 and tot is not None:
                if any(o_start <= ts_s <= o_end for o_start, o_end in open_intervals):
                    fast_fails.append(tot)
            # Check if a user request reached target_slice strictly inside the Go HALF_OPEN window
            # (allow 5ms clock jitter at the exact CLOSED transition boundary).
            if r.get("x_magicbox_slice") == target_slice:
                if any(ho_start <= ts_s < (ho_end - 5) for ho_start, ho_end in half_open_intervals):
                    thundering_herd += 1

    res["open_fast_fail_ms"] = fast_fails
    res["thundering_herd_requests"] = thundering_herd
    return res


def summarize_gpu_window(
    samples: list[GpuSample], window: Optional[tuple[Optional[int], Optional[int]]] = None
) -> dict[int, dict[str, Optional[float]]]:
    if not samples:
        return {}
    if window is not None and window[0] is not None and window[1] is not None:
        w0, w1 = window[0], window[1]
        filtered = [s for s in samples if s.ts_ms is not None and w0 <= s.ts_ms <= w1]
    else:
        filtered = samples

    by_gpu: dict[int, list[GpuSample]] = {}
    for s in filtered:
        by_gpu.setdefault(s.gpu_index, []).append(s)

    summary: dict[int, dict[str, Optional[float]]] = {}
    for idx, grp in sorted(by_gpu.items()):
        utils = [g.util_gpu_pct for g in grp if g.util_gpu_pct is not None]
        mems = [g.mem_used_mib for g in grp if g.mem_used_mib is not None]
        mem_tots = [g.mem_total_mib for g in grp if g.mem_total_mib is not None]
        temps = [g.temp_c for g in grp if g.temp_c is not None]
        powers = [g.power_w for g in grp if g.power_w is not None]
        summary[idx] = {
            "samples": float(len(grp)),
            "peak_util_pct": max(utils) if utils else None,
            "mean_util_pct": mean_val(utils),
            "peak_vram_mib": max(mems) if mems else None,
            "peak_vram_gib": (max(mems) / 1024.0) if mems else None,
            "total_vram_mib": max(mem_tots) if mem_tots else None,
            "peak_temp_c": max(temps) if temps else None,
            "peak_power_w": max(powers) if powers else None,
        }
    return summary


def load_serving_benchmarks(artifacts_dir: Path) -> dict[str, dict[str, dict[str, Any]]]:
    """Load bench_gsp_<model>.jsonl and bench_sharegpt_<model>.jsonl files."""
    out: dict[str, dict[str, dict[str, Any]]] = {"gsp": {}, "sharegpt": {}}
    for kind, prefix in (("gsp", "bench_gsp_"), ("sharegpt", "bench_sharegpt_")):
        for path in sorted(artifacts_dir.glob(f"{prefix}*.jsonl")):
            model_name = path.stem[len(prefix) :]
            rows = load_jsonl_file(path)
            if rows:
                out[kind][model_name] = rows[-1]
    return out


def load_lm_eval_results(artifacts_dir: Path) -> tuple[dict[str, dict[str, dict[str, Any]]], dict[str, list[dict[str, Any]]]]:
    """Load all JSON result files and task_status.jsonl under artifacts/lm_eval/."""
    lm_dir = artifacts_dir / "lm_eval"
    scores: dict[str, dict[str, dict[str, Any]]] = {}
    statuses: dict[str, list[dict[str, Any]]] = {}
    if not lm_dir.is_dir():
        return scores, statuses

    for status_file in sorted(lm_dir.glob("*/task_status.jsonl")):
        model_name = status_file.parent.name
        statuses[model_name] = load_jsonl_file(status_file)

    for json_file in sorted(lm_dir.rglob("*.json")):
        data = load_json_file(json_file)
        if not isinstance(data, dict) or not isinstance(data.get("results"), dict):
            continue
        # Infer logical model directory name: artifacts/lm_eval/<model>/...
        rel = json_file.relative_to(lm_dir)
        model_name = rel.parts[0] if len(rel.parts) >= 2 else str(data.get("model_name", "unknown"))
        scores.setdefault(model_name, {})
        for task_name, task_metrics in data["results"].items():
            if not isinstance(task_metrics, dict):
                continue
            parsed_metrics: dict[str, Any] = {}
            for k, v in task_metrics.items():
                if k == "alias" or not isinstance(v, (int, float)) or not math.isfinite(float(v)):
                    continue
                parsed_metrics[k] = float(v)
            if parsed_metrics:
                scores[model_name][task_name] = parsed_metrics
    return scores, statuses


def summarize_preflight(artifacts_dir: Path) -> dict[str, Any]:
    contract = load_json_file(artifacts_dir / "preflight_contract_check.json")
    probe = load_json_file(artifacts_dir / "preflight_model_probe.json")
    doctor = load_json_file(artifacts_dir / "mesh_doctor.json")
    ready = load_json_file(artifacts_dir / "mesh_ready_state.json")

    def _status_of(obj: Any, kind: str) -> str:
        if obj is None:
            return NA
        if not isinstance(obj, dict):
            return "COLLECTED"
        if kind == "contract":
            if obj.get("overall_contract_proof_passed") is True:
                return "PASS"
            if obj.get("overall_contract_proof_passed") is False:
                return "FAIL"
        if kind == "probe":
            ready_flag = obj.get("all_ports_ready")
            if ready_flag is None:
                ready_flag = obj.get("overall_ready")
            if ready_flag is True:
                return "PASS"
            if ready_flag is False:
                return "FAIL"
        if kind == "doctor":
            st = obj.get("status") or obj.get("overall_status")
            if isinstance(obj.get("data"), dict):
                st = st or obj["data"].get("overall_status")
            return str(st).upper() if st else "COLLECTED"
        if kind == "ready":
            op = obj.get("operational_state") or obj.get("status")
            if op:
                return str(op).upper()
            if obj.get("ready") is True:
                return "READY"
            return "COLLECTED"
        for k in ("status", "overall_status", "result"):
            if obj.get(k) is not None:
                return str(obj[k]).upper()
        if obj.get("ok") is True or obj.get("passed") is True:
            return "PASS"
        if obj.get("ok") is False or obj.get("passed") is False:
            return "FAIL"
        return "COLLECTED"

    statuses = {
        "preflight_contract_check": _status_of(contract, "contract"),
        "preflight_model_probe": _status_of(probe, "probe"),
        "mesh_doctor": _status_of(doctor, "doctor"),
        "mesh_ready_state": _status_of(ready, "ready"),
    }

    present_vals = [v for v in statuses.values() if v != NA]
    if not present_vals:
        verdict = NA
    elif any(v in ("FAIL", "ERROR", "FALSE", "EMPTY_NO_HEALTHY_BACKENDS") for v in present_vals):
        verdict = "FAIL"
    elif len(present_vals) < 4 or any(v in ("WARN", "DEGRADED", "PARTIAL") for v in present_vals):
        verdict = "PARTIAL"
    else:
        verdict = "PASS"

    return {
        "verdict": verdict,
        "statuses": statuses,
        "contract": contract,
        "probe": probe,
        "doctor": doctor,
        "ready": ready,
    }


def evaluate_phase_verdicts(
    preflight: dict[str, Any],
    phase_summaries: dict[str, dict[str, RequestSummary]],
    serving_bench: dict[str, dict[str, dict[str, Any]]],
    kv_max_by_phase: dict[str, dict[str, float]],
    qwen_slice: Optional[str],
    kv_hard_cap: float,
    breaker_4a: dict[str, Any],
    breaker_4b: dict[str, Any],
    lm_scores: dict[str, dict[str, dict[str, Any]]],
    lm_statuses: dict[str, list[dict[str, Any]]],
) -> dict[str, tuple[str, str]]:
    verdicts: dict[str, tuple[str, str]] = {}

    # Preflight
    pf_v = preflight["verdict"]
    pf_detail = ", ".join(f"{k}={v}" for k, v in preflight["statuses"].items())
    verdicts["preflight"] = (pf_v, pf_detail)

    # Phase 1a
    p1a = phase_summaries.get("1a", {})
    if not p1a:
        verdicts["1a"] = (NA, "No requests_1a.jsonl records")
    else:
        present_models = [m for m in MODELS_ORDER if m in p1a and p1a[m].total > 0]
        min_ok = min((p1a[m].ok_rate for m in present_models), default=0.0)
        tot_aborts = sum(p1a[m].stream_aborted for m in present_models)
        tot_200 = sum(p1a[m].ok_200 for m in present_models)
        tot_cached_field = sum(p1a[m].has_cached_field_count for m in present_models)
        cached_pres_pct = (100.0 * tot_cached_field / tot_200) if tot_200 > 0 else 0.0
        if len(present_models) == 3 and min_ok >= 99.0 and tot_aborts == 0 and cached_pres_pct >= 95.0:
            v = "PASS"
        elif len(present_models) >= 1 and min_ok >= 95.0 and tot_aborts == 0:
            v = "PARTIAL"
        else:
            v = "FAIL"
        verdicts["1a"] = (
            v,
            f"models={len(present_models)}/3, min_200={min_ok:.2f}%, aborts={tot_aborts}, cached_tokens_preserved={cached_pres_pct:.1f}%",
        )

    # Phase 1b
    gsp_cnt = len(serving_bench.get("gsp", {}))
    sg_cnt = len(serving_bench.get("sharegpt", {}))
    if gsp_cnt == 0 and sg_cnt == 0:
        verdicts["1b"] = (NA, "No bench_gsp_*.jsonl or bench_sharegpt_*.jsonl files")
    elif gsp_cnt >= 2 and sg_cnt >= 2:
        verdicts["1b"] = ("PASS", f"GSP models={gsp_cnt}, ShareGPT models={sg_cnt}")
    else:
        verdicts["1b"] = ("PARTIAL", f"GSP models={gsp_cnt}/2, ShareGPT models={sg_cnt}/2")

    # Phase 2a
    p2a = phase_summaries.get("2a", {})
    if not p2a:
        verdicts["2a"] = (NA, "No requests_2a.jsonl records")
    else:
        nemo = p2a.get("nemochonk-95b")
        qwen = p2a.get("qwen4-35b")
        nemo_ok = nemo.ok_rate if nemo and nemo.total > 0 else 0.0
        qwen_tot = qwen.total if qwen else 0
        if nemo and nemo.total > 0 and qwen_tot > 0 and nemo_ok >= 95.0:
            v = "PASS"
        elif nemo_ok >= 90.0 and qwen_tot > 0:
            v = "PARTIAL"
        else:
            v = "FAIL"
        verdicts["2a"] = (v, f"nemochonk_200={nemo_ok:.2f}%, qwen4_reqs={qwen_tot}")

    # Phase 2b
    p2b = phase_summaries.get("2b", {})
    if not p2b:
        verdicts["2b"] = (NA, "No requests_2b.jsonl records")
    else:
        nemo = p2b.get("nemochonk-95b")
        qwen = p2b.get("qwen4-35b")
        nemo_ok = nemo.ok_rate if nemo and nemo.total > 0 else 0.0
        shed_cnt = (qwen.status_503 + qwen.status_429) if qwen else 0
        shed_p99 = percentile(qwen.shed_latency_ms, 99.0) if qwen else None
        qwen_max_kv = kv_max_by_phase.get("2b", {}).get(qwen_slice or "", -1.0)
        if qwen_max_kv < 0 and kv_max_by_phase.get("2b"):
            # Fallback to any qwen-matching key.
            for k, val in kv_max_by_phase["2b"].items():
                if "qwen" in k.lower() or "30002" in k:
                    qwen_max_kv = max(qwen_max_kv, val)

        if shed_cnt > 0 and (shed_p99 is not None and shed_p99 < 50.0) and nemo_ok >= 99.0:
            v = "PASS"
        elif qwen_max_kv >= kv_hard_cap and shed_cnt == 0:
            v = "FAIL"
        elif nemo_ok < 95.0:
            v = "FAIL"
        else:
            v = "PARTIAL"
        kv_str = f"{qwen_max_kv:.3f}" if qwen_max_kv >= 0 else "N/A"
        shed_p99_str = f"{shed_p99:.1f}ms" if shed_p99 is not None else "N/A"
        verdicts["2b"] = (
            v,
            f"qwen4_max_kv={kv_str}, shed_503_429={shed_cnt}, shed_p99={shed_p99_str}, nemochonk_200={nemo_ok:.2f}%",
        )

    # Phase 3a
    p3a = phase_summaries.get("3a", {})
    if not p3a:
        verdicts["3a"] = (NA, "No requests_3a.jsonl records")
    else:
        nemo = p3a.get("nemochonk-95b")
        qwen = p3a.get("qwen4-35b")
        min_ok = min(
            [s.ok_rate for s in (nemo, qwen) if s is not None and s.total > 0],
            default=0.0,
        )
        aborts = sum(s.stream_aborted for s in (nemo, qwen) if s is not None)
        base_nemo_tpot = percentile(p1a["nemochonk-95b"].tpot_ms, 99.0) if "nemochonk-95b" in p1a else None
        p3a_nemo_tpot = percentile(nemo.tpot_ms, 99.0) if nemo else None
        ratio = (p3a_nemo_tpot / base_nemo_tpot) if (base_nemo_tpot and p3a_nemo_tpot and base_nemo_tpot > 0) else None
        if min_ok >= 98.0 and aborts == 0 and (ratio is None or ratio <= 5.0):
            v = "PASS"
        elif min_ok >= 95.0 and aborts == 0:
            v = "PARTIAL"
        else:
            v = "FAIL"
        ratio_str = f"{ratio:.2f}x" if ratio is not None else "N/A"
        verdicts["3a"] = (v, f"min_200={min_ok:.2f}%, aborts={aborts}, nemochonk_tpot_p99_vs_1a={ratio_str}")

    # Phase 3b
    p3b = phase_summaries.get("3b", {})
    if not p3b:
        verdicts["3b"] = (NA, "No requests_3b.jsonl records")
    else:
        nemo = p3b.get("nemochonk-95b")
        muse = p3b.get("muse-glimmer-30b")
        min_ok = min(
            [s.ok_rate for s in (nemo, muse) if s is not None and s.total > 0],
            default=0.0,
        )
        aborts = sum(s.stream_aborted for s in (nemo, muse) if s is not None)
        base_nemo_tpot = percentile(p1a["nemochonk-95b"].tpot_ms, 99.0) if "nemochonk-95b" in p1a else None
        p3b_nemo_tpot = percentile(nemo.tpot_ms, 99.0) if nemo else None
        ratio = (p3b_nemo_tpot / base_nemo_tpot) if (base_nemo_tpot and p3b_nemo_tpot and base_nemo_tpot > 0) else None
        if min_ok >= 98.0 and aborts == 0 and (ratio is None or ratio <= 3.0):
            v = "PASS"
        elif min_ok >= 95.0 and aborts == 0:
            v = "PARTIAL"
        else:
            v = "FAIL"
        ratio_str = f"{ratio:.2f}x" if ratio is not None else "N/A"
        verdicts["3b"] = (v, f"min_200={min_ok:.2f}%, aborts={aborts}, nemochonk_tbt_p99_vs_1a={ratio_str}")

    # Phase 4a & 4b
    for ph, br in (("4a", breaker_4a), ("4b", breaker_4b)):
        p_map = phase_summaries.get(ph, {})
        if not p_map:
            verdicts[ph] = (NA, f"No requests_{ph}.jsonl records")
            continue
        sib_rates = [
            p_map[m].ok_rate for m in ("nemochonk-95b", "qwen4-35b") if m in p_map and p_map[m].total > 0
        ]
        min_sib_ok = min(sib_rates, default=0.0)
        tripped = br["open_detected_ts_ms"] is not None
        recovered = br["closed_recovered_ts_ms"] is not None
        herd = br["thundering_herd_requests"]
        ff_p99 = percentile(br["open_fast_fail_ms"], 99.0)
        if not tripped or (herd is not None and herd > 0) or min_sib_ok < 95.0:
            v = "FAIL"
        elif recovered and min_sib_ok >= 99.0 and (ff_p99 is None or ff_p99 < 50.0) and herd == 0:
            v = "PASS"
        else:
            v = "PARTIAL"
        det_str = f"{br['detection_latency_poll_ms']:.0f}ms" if br["detection_latency_poll_ms"] is not None else "not_tripped"
        rec_str = f"{br['recovery_from_trigger_ms']:.0f}ms" if br["recovery_from_trigger_ms"] is not None else "not_recovered"
        ff_str = f"{ff_p99:.1f}ms" if ff_p99 is not None else "N/A"
        herd_str = str(herd) if herd is not None else "N/A"
        verdicts[ph] = (
            v,
            f"detect={det_str}, recover={rec_str}, open_ff_p99={ff_str}, herd={herd_str}, sibling_min_200={min_sib_ok:.2f}%",
        )

    # Tier 2 Quality
    if not lm_scores and not lm_statuses:
        verdicts["quality"] = (NA, "No lm_eval results found")
    else:
        models_with_scores = sum(1 for m in MODELS_ORDER if lm_scores.get(m))
        all_tasks = sum(len(tmap) for tmap in lm_scores.values())
        any_skipped_or_failed = any(
            st.get("status") != "ok" for st_list in lm_statuses.values() for st in st_list
        )
        if models_with_scores == 3 and all_tasks >= 6 and not any_skipped_or_failed:
            verdicts["quality"] = ("PASS", f"models_scored={models_with_scores}/3, task_results={all_tasks}")
        elif all_tasks > 0:
            verdicts["quality"] = ("PARTIAL", f"models_scored={models_with_scores}/3, task_results={all_tasks}")
        else:
            verdicts["quality"] = ("FAIL", "lm_eval ran but produced 0 numeric task scores")

    return verdicts


def build_bottlenecks_and_patches(
    preflight: dict[str, Any],
    verdicts: dict[str, tuple[str, str]],
    phase_summaries: dict[str, dict[str, RequestSummary]],
    kv_max_by_phase: dict[str, dict[str, float]],
    qwen_slice: Optional[str],
    kv_hard_cap: float,
    breaker_4a: dict[str, Any],
    breaker_4b: dict[str, Any],
    mesh_metrics_summary: dict[str, Any],
) -> tuple[list[str], list[str]]:
    bottlenecks: list[str] = []
    patches: list[str] = []

    # Check preflight contract proofs (Test A: co-located EXCLUSIVE rejection; Test B: --fragment rejection)
    contract = preflight.get("contract")
    if isinstance(contract, dict) and isinstance(contract.get("tests"), dict):
        c_tests = contract["tests"]
        test_a = c_tests.get("test_a_colocated_exclusive_rejection")
        if isinstance(test_a, dict) and test_a.get("passed") is True:
            bottlenecks.append(
                f"Preflight Contract Gap (Test A, exit={test_a.get('exit_code')}): unmodified `cuda-magic-box` rejects "
                f"co-located static-mem-fraction GPUs declared as `exclusive` (and `MagicBoxMesh` MESH-GUARD-04 requires "
                f"a dual logical `node_id` workaround for overlapping GPU indices)."
            )
            patches.append(
                "**Co-Located Static-Fraction Partition Mode (`CUDAMagicBox/src/cuda_box/planner/calculator.py` & "
                "`MagicBoxMesh/internal/planner/validator.go` in `checkGuard04HardwareSliceTopology` / `validateNVIDIASlice`)**: "
                "Add a first-class `static_colocated` (or non-MPS shared-HBM) hardware slice kind that validates cumulative "
                "`hbm_budget_gib <= device_hbm_gib` per physical GPU index on a single `node_id`, eliminating the dual-logical-node workaround."
            )
        test_b = c_tests.get("test_b_fragment_rejection")
        if isinstance(test_b, dict) and test_b.get("passed") is True:
            bottlenecks.append(
                f"Preflight Contract Gap (Test B, validate_exit={test_b.get('validate_exit_code')}): "
                f"`cuda-box export-mesh --fragment` emits `magic-box-node/v1` (`schema_version`) which "
                f"`magic-box-mesh validate --strict` rejects under `KnownFields(true)`."
            )
            patches.append(
                "**Node Fragment Schema Ingestion (`MagicBoxMesh/internal/planner/loader.go` in `ParseConfig` & "
                "`CUDAMagicBox/src/cuda_box/planner/mesh_export.py` in `build_mesh_export_document`)**: "
                "Support merging `magic-box-node/v1` fragments via `magic-box-mesh validate/plan --node-fragment <path>` "
                "(or align fragment schema loading inside `ParseConfig`)."
            )

    p1a = phase_summaries.get("1a", {})
    p2b = phase_summaries.get("2b", {})
    p3a = phase_summaries.get("3a", {})
    p3b = phase_summaries.get("3b", {})

    # Check 1a cached_tokens preservation
    if p1a:
        tot_200 = sum(s.ok_200 for s in p1a.values())
        tot_cached = sum(s.has_cached_field_count for s in p1a.values())
        if tot_200 > 0 and (tot_cached / tot_200) < 0.95:
            bottlenecks.append(
                f"Phase 1a prefix-cache usage telemetry gap: `usage.prompt_tokens_details.cached_tokens` "
                f"appeared on only {tot_cached}/{tot_200} ({100.0 * tot_cached / tot_200:.1f}%) HTTP 200 streams."
            )
            patches.append(
                "**MagicBoxMesh SSE Usage Passthrough (`MagicBoxMesh/internal/router/proxy.go` in `commitAndStream` / `attemptPreCommit`)**: "
                "Verify final OpenAI usage chunk emitted after `finish_reason` is never truncated by `DrainTimeout()` in "
                "`MagicBoxMesh/internal/breaker/watchdog.go` (`StreamBudgetWatchdog.DrainTimeout`), and ensure SGLang runs with "
                "OpenAI usage reporting enabled for `stream_options.include_usage=true`."
            )

    # Check 2b KV shedding behavior
    if p2b and "qwen4-35b" in p2b:
        qwen2b = p2b["qwen4-35b"]
        shed_cnt = qwen2b.status_503 + qwen2b.status_429
        shed_p99 = percentile(qwen2b.shed_latency_ms, 99.0)
        qwen_max_kv = kv_max_by_phase.get("2b", {}).get(qwen_slice or "", -1.0)
        if qwen_max_kv >= kv_hard_cap and shed_cnt == 0:
            bottlenecks.append(
                f"Phase 2b KV shedding missed despite `qwen4-35b` reaching peak `kv_usage={qwen_max_kv:.3f}` "
                f"(>= `kv_hard_cap={kv_hard_cap:.2f}`): observed 0 HTTP 503/429 rejections."
            )
            patches.append(
                "**MagicBoxMesh KV Hard-Cap Admission (`MagicBoxMesh/internal/router/scorer.go` in `ScoreCandidates` & "
                "`MagicBoxMesh/internal/telemetry/promparse.go` in `classifySGLangMetric`)**: "
                "Audit `sglang:token_usage` freshness (`IsFresh`) and `fail_fast_on_all_saturated` reload propagation "
                "inside `meshRouter.Reload` (`MagicBoxMesh/internal/router/router.go`) so hard-cap saturation rejects "
                "immediately without falling back to stale snapshots."
            )
        elif shed_cnt > 0 and qwen2b.status_503 > 0 and qwen2b.status_429 == 0:
            bottlenecks.append(
                f"Phase 2b KV shedding worked via HTTP 503 (`503={qwen2b.status_503}`, `429={qwen2b.status_429}`, "
                f"shed P99={fmt_num(shed_p99, 1, 'ms')}), overloading HTTP 503 for both KV backpressure and backend outages."
            )
            patches.append(
                "**MagicBoxMesh Distinct 429 Overload Status (`MagicBoxMesh/internal/router/scorer.go` `ScoreCandidates` & "
                "`MagicBoxMesh/internal/router/proxy.go` `handleInference`)**: "
                "Distinguish `all_slices_kv_saturated` from `no_healthy_backends` in `selectAndAcquire`, returning HTTP 429 "
                "(`rate_limit_exceeded` / `kv_cache_saturated`) with `Retry-After: 1` for KV hard-cap shedding while reserving "
                "HTTP 503 for circuit-breaker OPEN/unhealthy pools. Also promote `fail_fast_on_all_saturated: true` as an opt-in "
                "policy knob in `CUDAMagicBox/src/cuda_box/planner/mesh_export.py` (`build_mesh_export_document`)."
            )
        elif qwen_max_kv >= 0 and qwen_max_kv < kv_hard_cap and shed_cnt == 0:
            bottlenecks.append(
                f"Phase 2b peak observed `qwen4-35b` KV occupancy (`{qwen_max_kv:.3f}`) stayed below `kv_hard_cap={kv_hard_cap:.2f}` "
                f"even with escalation, so hard-cap shedding was not saturated on H100 NVL 94GB HBM."
            )
            patches.append(
                "**CUDAMagicBox Tighter Co-Located KV Budget (`CUDAMagicBox/src/cuda_box/planner/calculator.py` & `mesh_export.py`)**: "
                "Expose tunable `kv_soft_cap` / `kv_hard_cap` thresholds in `build_mesh_export_document` and validate "
                "`--mem-fraction-static` headroom in `CUDAMagicBox/src/cuda_box/planner/emitter.py` for multi-tenant GPUs."
            )

    # Check 3a / 3b compute contention & NVLink straggler amplification
    base_nemo_tpot_p99 = percentile(p1a["nemochonk-95b"].tpot_ms, 99.0) if "nemochonk-95b" in p1a else None
    if p3a and "nemochonk-95b" in p3a:
        tpot3a = percentile(p3a["nemochonk-95b"].tpot_ms, 99.0)
        if base_nemo_tpot_p99 and tpot3a and base_nemo_tpot_p99 > 0 and (tpot3a / base_nemo_tpot_p99) >= 1.5:
            ratio = tpot3a / base_nemo_tpot_p99
            bottlenecks.append(
                f"Phase 3a GPU 0 compute contention (MPS off): `nemochonk-95b` TPOT P99 rose from "
                f"{base_nemo_tpot_p99:.1f}ms (1a) to {tpot3a:.1f}ms (3a), a {ratio:.2f}x tail slowdown."
            )
    if p3b and "nemochonk-95b" in p3b:
        tpot3b = percentile(p3b["nemochonk-95b"].tpot_ms, 99.0)
        if base_nemo_tpot_p99 and tpot3b and base_nemo_tpot_p99 > 0 and (tpot3b / base_nemo_tpot_p99) >= 1.5:
            ratio = tpot3b / base_nemo_tpot_p99
            bottlenecks.append(
                f"Phase 3b GPU 1 dense-30B noisy-neighbor NVLink AllReduce straggler: `nemochonk-95b` TBT/TPOT P99 rose from "
                f"{base_nemo_tpot_p99:.1f}ms (1a) to {tpot3b:.1f}ms (3b), a {ratio:.2f}x amplification."
            )
            patches.append(
                "**CUDAMagicBox SM Partitioning for Co-Located TP=2 + Neighbor VMs (`CUDAMagicBox/src/cuda_box/planner/emitter.py` "
                "& `CUDAMagicBox/src/cuda_box/planner/calculator.py`)**: "
                "When a TP=2 flagship model co-resides on GPU 0/1 with dense or MoE neighbors, emit CUDA MPS daemon orchestration "
                "with asymmetric `CUDA_MPS_ACTIVE_THREAD_PERCENTAGE` caps (e.g., 75% for TP=2 flagship, 30% for co-located neighbor) "
                "or warn during planning when `partition_mode: exclusive` shares physical GPUs without SM isolation."
            )

    # Check 4a / 4b circuit breaker detection, recovery, and thundering herd
    for ph, label, br in (("4a", "Hard Kill", breaker_4a), ("4b", "SIGSTOP Freeze", breaker_4b)):
        v_state = verdicts.get(ph, (NA, ""))[0]
        if v_state == NA:
            continue
        if br["open_detected_ts_ms"] is None:
            bottlenecks.append(
                f"Phase {ph} ({label}): circuit breaker for slice `{br['target_slice']}` did not transition to OPEN after fault at {utc_iso(br['fault_ts_ms'])}."
            )
            patches.append(
                "**MagicBoxMesh Watchdog & Consecutive Fault Thresholds (`MagicBoxMesh/internal/breaker/fsm.go` `RecordOutcome` & "
                "`MagicBoxMesh/internal/breaker/watchdog.go` `StreamBudgetWatchdog`)**: "
                "Audit `ttft_timeout_ms`, `max_tbt_stall_ms`, and `consecutive_stalls_to_trip` / `consecutive_5xx_to_trip` thresholds "
                "so hard kills and frozen TCP streams trip OPEN within one watchdog window."
            )
        elif br["closed_recovered_ts_ms"] is None:
            bottlenecks.append(
                f"Phase {ph} ({label}): circuit breaker tripped OPEN in {fmt_num(br['detection_latency_poll_ms'], 0, 'ms')} "
                f"but did not return to CLOSED before phase end."
            )
            patches.append(
                "**MagicBoxMesh Active Half-Open Recovery Backoff (`MagicBoxMesh/internal/breaker/fsm.go` `computeCooldown` & "
                "active prober loop)**: "
                "Cap exponential `open_cooldown_ms` growth during extended cold restarts or add health-endpoint pre-check before "
                "doubling cooldown so recovered SGLang containers re-enter CLOSED within seconds of `/health` returning 200."
            )
        if br["thundering_herd_requests"] is not None and br["thundering_herd_requests"] > 0:
            bottlenecks.append(
                f"Phase {ph} ({label}): observed {br['thundering_herd_requests']} user request(s) hitting `{br['target_slice']}` during HALF_OPEN (Thundering Herd)."
            )
            patches.append(
                "**MagicBoxMesh Anti-Thundering-Herd Gate (`MagicBoxMesh/internal/breaker/fsm.go` `FSMManager.Allow`)**: "
                "Verify `isActiveProbeSlice` remains strictly true throughout `HALF_OPEN` after hot-reloads (`SyncSlices`) so "
                "zero user traffic bypasses active synthetic probes."
            )

    aborts_metric = mesh_metrics_summary.get("max_counters", {}).get("magic_box_mesh_post_first_byte_aborts_total")
    if aborts_metric is not None and aborts_metric > 0:
        bottlenecks.append(
            f"Observed {int(aborts_metric)} total post-commit stream abort(s) (`magic_box_mesh_post_first_byte_aborts_total`) "
            f"across fault injection windows (expected for in-flight streams killed mid-generation; verify client retry handling)."
        )

    if not bottlenecks:
        any_data = any(v[0] != NA for v in verdicts.values())
        if any_data:
            bottlenecks.append("No critical bottlenecks or contract violations were detected in the collected telemetry.")
        else:
            bottlenecks.append(NA)

    if not patches:
        any_data = any(v[0] != NA for v in verdicts.values())
        if any_data:
            patches.append(
                "No blocking regressions observed in collected artifacts; optional hardening remains promoting "
                "distinct HTTP 429 KV-shedding status in `MagicBoxMesh/internal/router/proxy.go` (`handleInference`) "
                "and exposing MPS SM-cap profiles in `CUDAMagicBox/src/cuda_box/planner/emitter.py`."
            )
        else:
            patches.append(NA)

    return bottlenecks, patches


def generate_markdown_report(artifacts_dir: Path, mesh_yaml_path: Optional[Path]) -> str:
    generated_at = utc_iso(int(datetime.now(timezone.utc).timestamp() * 1000))
    mesh_cfg = parse_mesh_yaml_config(mesh_yaml_path)
    kv_hard_cap = float(mesh_cfg.get("kv_hard_cap") or 0.95)

    preflight = summarize_preflight(artifacts_dir)
    events = load_jsonl_file(artifacts_dir / "events.jsonl")
    state_samples = load_mesh_state_samples(artifacts_dir / "mesh_state.jsonl")
    mesh_metrics_summary = load_mesh_metrics_summary(artifacts_dir / "mesh_metrics.jsonl")
    sglang_samples = load_sglang_metrics_samples(artifacts_dir / "sglang_metrics.jsonl")
    gpu_samples = load_nvidia_smi_csv(artifacts_dir / "nvidia_smi.csv")
    serving_bench = load_serving_benchmarks(artifacts_dir)
    lm_scores, lm_statuses = load_lm_eval_results(artifacts_dir)

    # Load all requests_*.jsonl files.
    phase_req_rows: dict[str, list[dict[str, Any]]] = {}
    phase_summaries: dict[str, dict[str, RequestSummary]] = {}
    phase_windows: dict[str, tuple[Optional[int], Optional[int]]] = {}

    discovered_phases = list(PHASES_ORDER)
    for req_file in sorted(artifacts_dir.glob("requests_*.jsonl")):
        ph = req_file.stem[len("requests_") :]
        if ph not in discovered_phases:
            discovered_phases.append(ph)

    for ph in discovered_phases:
        rows = load_jsonl_file(artifacts_dir / f"requests_{ph}.jsonl")
        if rows:
            phase_req_rows[ph] = rows
            by_model: dict[str, RequestSummary] = {}
            for r in rows:
                m = str(r.get("model") or "unknown")
                by_model.setdefault(m, RequestSummary()).add(r)
            phase_summaries[ph] = by_model
        phase_windows[ph] = find_phase_window(ph, events, rows)

    qwen_slice = resolve_slice_for_model("qwen4-35b", mesh_cfg, phase_summaries, state_samples)
    muse_slice = resolve_slice_for_model("muse-glimmer-30b", mesh_cfg, phase_summaries, state_samples)
    nemo_slice = resolve_slice_for_model("nemochonk-95b", mesh_cfg, phase_summaries, state_samples)

    # Peak KV usage per slice per phase from mesh_state.jsonl.
    kv_max_by_phase: dict[str, dict[str, float]] = {}
    for ph, win in phase_windows.items():
        if win[0] is None or win[1] is None:
            continue
        w0, w1 = win[0], win[1]
        p_kv: dict[str, float] = {}
        for samp in state_samples:
            if w0 <= samp.ts_ms <= w1:
                for sid, sl in samp.slices.items():
                    if sl.get("has_kv_usage"):
                        kv = parse_float_loose(sl.get("kv_usage"))
                        if kv is not None and kv >= 0:
                            prev = p_kv.get(sid)
                            if prev is None or kv > prev:
                                p_kv[sid] = kv
        if p_kv:
            kv_max_by_phase[ph] = p_kv

    # Analyze breaker telemetry for Phases 4a and 4b.
    breaker_4a = analyze_breaker_phase(
        phase="4a",
        fault_event_name="HARD_KILL_30003",
        recovery_trigger_event_name="RESTART_30003",
        healthy_event_name="PORT_30003_HEALTHY",
        target_model="muse-glimmer-30b",
        target_slice=muse_slice,
        events=events,
        req_rows=phase_req_rows.get("4a", []),
        state_samples=state_samples,
        window=phase_windows.get("4a", (None, None)),
    )
    breaker_4b = analyze_breaker_phase(
        phase="4b",
        fault_event_name="SIGSTOP_30003",
        recovery_trigger_event_name="SIGCONT_30003",
        healthy_event_name=None,
        target_model="muse-glimmer-30b",
        target_slice=muse_slice,
        events=events,
        req_rows=phase_req_rows.get("4b", []),
        state_samples=state_samples,
        window=phase_windows.get("4b", (None, None)),
    )

    verdicts = evaluate_phase_verdicts(
        preflight=preflight,
        phase_summaries=phase_summaries,
        serving_bench=serving_bench,
        kv_max_by_phase=kv_max_by_phase,
        qwen_slice=qwen_slice,
        kv_hard_cap=kv_hard_cap,
        breaker_4a=breaker_4a,
        breaker_4b=breaker_4b,
        lm_scores=lm_scores,
        lm_statuses=lm_statuses,
    )

    bottlenecks, patches = build_bottlenecks_and_patches(
        preflight=preflight,
        verdicts=verdicts,
        phase_summaries=phase_summaries,
        kv_max_by_phase=kv_max_by_phase,
        qwen_slice=qwen_slice,
        kv_hard_cap=kv_hard_cap,
        breaker_4a=breaker_4a,
        breaker_4b=breaker_4b,
        mesh_metrics_summary=mesh_metrics_summary,
    )

    lines: list[str] = []
    lines.append("# 2x H100 NVL Chaos Stress-Test & Benchmark Report")
    lines.append("")
    lines.append(f"- **Generated UTC:** `{generated_at}`")
    lines.append(f"- **Artifacts Directory:** `{artifacts_dir}`")
    lines.append(
        f"- **Resolved Slices:** `nemochonk-95b={nemo_slice or NA}`, "
        f"`qwen4-35b={qwen_slice or NA}`, `muse-glimmer-30b={muse_slice or NA}`"
    )
    lines.append(
        f"- **Raw Telemetry Files Loaded:** `events.jsonl={len(events)}`, `mesh_state.jsonl={len(state_samples)}`, "
        f"`mesh_metrics.jsonl={mesh_metrics_summary.get('samples', 0)}`, `sglang_metrics.jsonl={len(sglang_samples)}`, "
        f"`nvidia_smi.csv={len(gpu_samples)}`"
    )
    lines.append("")

    # 1. Executive Summary & Verdicts
    lines.append("## 1. Executive Verdict Summary")
    lines.append("")
    lines.append("| Stage / Phase | Verdict | Evidence Summary |")
    lines.append("| :--- | :--- | :--- |")
    verdict_rows = [
        ("Preflight Gates", "preflight"),
        ("Phase 1a: Baseline & Prefix Cache", "1a"),
        ("Phase 1b: Standard Serving (GSP + ShareGPT)", "1b"),
        ("Phase 2a: KV Flood Default", "2a"),
        ("Phase 2b: KV Flood Shedding Active", "2b"),
        ("Phase 3a: GPU 0 Compute Contention", "3a"),
        ("Phase 3b: GPU 1 Dense-30B Noisy-Neighbor", "3b"),
        ("Phase 4a: Hard Kill & Recovery (:30003)", "4a"),
        ("Phase 4b: Zombie-GPU SIGSTOP & Recovery (:30003)", "4b"),
        ("Tier 2 Quality (lm-eval)", "quality"),
    ]
    for label, key in verdict_rows:
        v, detail = verdicts.get(key, (NA, NA))
        lines.append(f"| {label} | **{v}** | {detail} |")
    lines.append("")

    # 2. Preflight Evidence
    lines.append("## 2. Preflight & Readiness Verification")
    lines.append("")
    lines.append("| Artifact | Status | Key Observation |")
    lines.append("| :--- | :--- | :--- |")
    for fname, key in (
        ("preflight_contract_check.json", "preflight_contract_check"),
        ("preflight_model_probe.json", "preflight_model_probe"),
        ("mesh_doctor.json", "mesh_doctor"),
        ("mesh_ready_state.json", "mesh_ready_state"),
    ):
        st = preflight["statuses"][key]
        raw_obj = preflight.get(key.split("_")[-1])
        obs = NA
        if key == "preflight_contract_check" and isinstance(preflight["contract"], dict):
            c_tests = preflight["contract"].get("tests")
            if isinstance(c_tests, dict):
                passed_n = sum(1 for v in c_tests.values() if isinstance(v, dict) and v.get("passed") is True)
                obs = f"contract_proofs={passed_n}/{len(c_tests)} passed"
            else:
                obs = "JSON loaded"
        elif key == "preflight_model_probe" and isinstance(preflight["probe"], dict):
            pr = preflight["probe"]
            if "ports" in pr and isinstance(pr["ports"], dict):
                obs = (
                    f"gpu={pr.get('gpu_hardware', NA)}, ports={len(pr['ports'])}, "
                    f"vllm={pr.get('vllm_nemochonk_version', NA)}, sglang={pr.get('sglang_image', NA)}"
                )
            else:
                obs = (
                    f"runtime={pr.get('runtime_mode', NA)}, budget={pr.get('active_vram_budget', NA)}, "
                    f"stepdown={pr.get('vram_stepdown_triggered', NA)}"
                )
        elif key == "mesh_doctor" and isinstance(preflight["doctor"], dict):
            doc = preflight["doctor"]
            checks = (
                doc.get("checks")
                or doc.get("diagnostics")
                or (doc.get("data", {}).get("checks") if isinstance(doc.get("data"), dict) else None)
            )
            summ = doc.get("summary")
            if isinstance(summ, dict) and ("pass" in summ or "errors" in summ or "warnings" in summ):
                obs = (
                    f"status={doc.get('status', NA)}, errors={summ.get('errors', 0)}, "
                    f"warnings={summ.get('warnings', 0)}, diagnostics={len(checks) if isinstance(checks, list) else 0}"
                )
            elif isinstance(checks, list):
                p_cnt = sum(1 for c in checks if isinstance(c, dict) and str(c.get("status", "")).upper() == "PASS")
                w_cnt = sum(1 for c in checks if isinstance(c, dict) and str(c.get("status", "")).upper() == "WARN")
                f_cnt = sum(1 for c in checks if isinstance(c, dict) and str(c.get("status", "")).upper() == "FAIL")
                obs = f"checks={len(checks)} (PASS={p_cnt}, WARN={w_cnt}, FAIL={f_cnt})"
            else:
                obs = "JSON loaded"
        elif key == "mesh_ready_state" and isinstance(preflight["ready"], dict):
            rd = preflight["ready"]
            sl_cnt = len(rd.get("slices", {})) if isinstance(rd.get("slices"), dict) else 0
            obs = f"op_state={rd.get('operational_state', NA)}, slices={sl_cnt}"
        elif raw_obj is not None:
            obs = "JSON loaded"
        lines.append(f"| `{fname}` | {st} | {obs} |")
    lines.append("")

    # 3. Chaos Request Telemetry by Phase and Model
    lines.append("## 3. Per-Phase Request Latency, Status & Prefix Cache Telemetry")
    lines.append("")
    for ph in discovered_phases:
        title = PHASE_TITLES.get(ph, f"Phase {ph}")
        win = phase_windows.get(ph, (None, None))
        lines.append(f"### {title}")
        lines.append("")
        if ph not in phase_summaries:
            lines.append(f"Data status: {NA}")
            lines.append("")
            continue
        lines.append(f"- **Window UTC:** `{utc_iso(win[0])}` to `{utc_iso(win[1])}`")
        if ph in kv_max_by_phase:
            kv_str = ", ".join(f"`{sid}={val:.4f}`" for sid, val in sorted(kv_max_by_phase[ph].items()))
            lines.append(f"- **Peak Observed KV Usage (`mesh_state.jsonl`):** {kv_str}")
        else:
            lines.append(f"- **Peak Observed KV Usage (`mesh_state.jsonl`):** {NA}")

        # Highlight Phase 2b escalation event if present.
        if ph == "2b":
            esc_events = [e for e in events if e.get("phase") == "2b" and e.get("event") == "PHASE2B_ESCALATE_16K"]
            if esc_events:
                lines.append(
                    f"- **KV Flood Escalation:** Triggered `PHASE2B_ESCALATE_16K` at `{esc_events[0].get('ts_utc', NA)}` "
                    f"(detail: `{json.dumps(esc_events[0].get('detail', {}), ensure_ascii=True)}`)"
                )
            else:
                lines.append("- **KV Flood Escalation:** Not triggered (stayed at 8192 input tokens)")
        lines.append("")

        lines.append(
            "| Model | Total | 200 OK | 429 | 503 | Other 5xx | Stream Aborted | Other | "
            "TTFT P50/P95/P99 | TPOT P50/P95/P99 | Total P50/P95/P99 | "
            "cached_tokens Preserved | cached_tokens > 0 Rate |"
        )
        lines.append("| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- | :--- | :--- | :--- | :--- |")

        p_map = phase_summaries[ph]
        ordered_models = [m for m in MODELS_ORDER if m in p_map] + [
            m for m in sorted(p_map.keys()) if m not in MODELS_ORDER
        ]
        for m in ordered_models:
            s = p_map[m]
            pres_str = fmt_pct(s.has_cached_field_count, s.ok_200, 1) if s.ok_200 > 0 else NA
            hit_str = (
                fmt_pct(s.cached_nonzero_count, s.has_cached_field_count, 1)
                if s.has_cached_field_count > 0
                else NA
            )
            if s.sum_prompt_tokens > 0 and s.has_cached_field_count > 0:
                tok_ratio = 100.0 * s.sum_cached_tokens / s.sum_prompt_tokens
                hit_str = f"{hit_str} [{tok_ratio:.1f}% tokens]"
            lines.append(
                f"| `{m}` | {s.total} | {s.ok_200} | {s.status_429} | {s.status_503} | "
                f"{s.status_5xx} | {s.stream_aborted} | {s.other} | "
                f"{fmt_quantiles(s.ttft_ms)} | {fmt_quantiles(s.tpot_ms)} | {fmt_quantiles(s.total_ms)} | "
                f"{pres_str} | {hit_str} |"
            )

        if ph in ("2a", "2b") and "qwen4-35b" in p_map and p_map["qwen4-35b"].shed_latency_ms:
            lines.append("")
            lines.append(
                f"- **Shedding Fast-Fail Latency (`qwen4-35b` HTTP 503/429, n={len(p_map['qwen4-35b'].shed_latency_ms)}):** "
                f"P50/P95/P99 = `{fmt_quantiles(p_map['qwen4-35b'].shed_latency_ms)}`"
            )
        lines.append("")

    # 4. Contention & Straggler Amplification Comparison (3a & 3b vs 1a)
    lines.append("## 4. Contention & NVLink AllReduce Straggler Comparison (Phases 3a / 3b vs 1a)")
    lines.append("")
    p1a_nemo = phase_summaries.get("1a", {}).get("nemochonk-95b")
    p3a_nemo = phase_summaries.get("3a", {}).get("nemochonk-95b")
    p3b_nemo = phase_summaries.get("3b", {}).get("nemochonk-95b")
    p1a_qwen = phase_summaries.get("1a", {}).get("qwen4-35b")
    p3a_qwen = phase_summaries.get("3a", {}).get("qwen4-35b")

    def _ratio_str(cur_vals: list[float], base_vals: list[float], q: float) -> str:
        c = percentile(cur_vals, q)
        b = percentile(base_vals, q)
        if c is None or b is None or b <= 0:
            return NA
        return f"{(c / b):.2f}x ({c:.1f}ms vs {b:.1f}ms)"

    lines.append("| Comparison | TTFT P99 Ratio | TPOT/TBT P50 Ratio | TPOT/TBT P99 Ratio |")
    lines.append("| :--- | :--- | :--- | :--- |")
    lines.append(
        f"| `nemochonk-95b` (Phase 3a GPU 0 Contention vs 1a) | "
        f"{_ratio_str(p3a_nemo.ttft_ms if p3a_nemo else [], p1a_nemo.ttft_ms if p1a_nemo else [], 99.0)} | "
        f"{_ratio_str(p3a_nemo.tpot_ms if p3a_nemo else [], p1a_nemo.tpot_ms if p1a_nemo else [], 50.0)} | "
        f"{_ratio_str(p3a_nemo.tpot_ms if p3a_nemo else [], p1a_nemo.tpot_ms if p1a_nemo else [], 99.0)} |"
    )
    lines.append(
        f"| `qwen4-35b` (Phase 3a GPU 0 Contention vs 1a) | "
        f"{_ratio_str(p3a_qwen.ttft_ms if p3a_qwen else [], p1a_qwen.ttft_ms if p1a_qwen else [], 99.0)} | "
        f"{_ratio_str(p3a_qwen.tpot_ms if p3a_qwen else [], p1a_qwen.tpot_ms if p1a_qwen else [], 50.0)} | "
        f"{_ratio_str(p3a_qwen.tpot_ms if p3a_qwen else [], p1a_qwen.tpot_ms if p1a_qwen else [], 99.0)} |"
    )
    lines.append(
        f"| `nemochonk-95b` (Phase 3b GPU 1 Dense-30B Straggler vs 1a) | "
        f"{_ratio_str(p3b_nemo.ttft_ms if p3b_nemo else [], p1a_nemo.ttft_ms if p1a_nemo else [], 99.0)} | "
        f"{_ratio_str(p3b_nemo.tpot_ms if p3b_nemo else [], p1a_nemo.tpot_ms if p1a_nemo else [], 50.0)} | "
        f"{_ratio_str(p3b_nemo.tpot_ms if p3b_nemo else [], p1a_nemo.tpot_ms if p1a_nemo else [], 99.0)} |"
    )
    lines.append("")

    # 5. Circuit Breaker Failover & Anti-Thundering-Herd Analysis (4a & 4b)
    lines.append("## 5. Circuit Breaker Fault Injection & Recovery Telemetry (Phases 4a & 4b)")
    lines.append("")
    lines.append(
        "| Phase | Target Slice | Fault UTC | CLOSED->OPEN Latency (Poll / Go) | OPEN Fast-Fail P50/P95/P99 | "
        "Trigger->CLOSED Recovery | Healthy->CLOSED Recovery | Thundering Herd Reqs | Max Half-Open In-Flight | Last Trip Reason |"
    )
    lines.append("| :--- | :--- | :--- | :--- | :--- | :--- | :--- | ---: | ---: | :--- |")
    for ph, br in (("4a (Hard Kill)", breaker_4a), ("4b (SIGSTOP)", breaker_4b)):
        det_poll = fmt_num(br["detection_latency_poll_ms"], 1, "ms")
        det_go = fmt_num(br["detection_latency_go_ms"], 1, "ms")
        det_str = f"{det_poll} / {det_go}" if br["open_detected_ts_ms"] is not None else NA
        ff_str = fmt_quantiles(br["open_fast_fail_ms"]) if br["open_fast_fail_ms"] else NA
        rec_trig = fmt_num(br["recovery_from_trigger_ms"], 1, "ms")
        rec_hlth = fmt_num(br["recovery_from_healthy_ms"], 1, "ms")
        herd_str = str(br["thundering_herd_requests"]) if br["thundering_herd_requests"] is not None else NA
        ho_inf = str(br["max_half_open_in_flight"]) if br["max_half_open_in_flight"] is not None else NA
        reason = br["last_trip_reason"] or NA
        lines.append(
            f"| {ph} | `{br['target_slice'] or NA}` | `{utc_iso(br['fault_ts_ms'])}` | {det_str} | {ff_str} | "
            f"{rec_trig} | {rec_hlth} | {herd_str} | {ho_inf} | `{reason}` |"
        )
    lines.append("")

    # 6. GPU Hardware Utilization & VRAM Telemetry
    lines.append("## 6. GPU Hardware Telemetry (`nvidia_smi.csv`)")
    lines.append("")
    if not gpu_samples:
        lines.append(f"Data status: {NA}")
        lines.append("")
    else:
        lines.append("| Scope / Phase | GPU Index | Samples | Peak VRAM (MiB / GiB) | Peak GPU Util (%) | Mean GPU Util (%) | Peak Temp (C) | Peak Power (W) |")
        lines.append("| :--- | ---: | ---: | :--- | ---: | ---: | ---: | ---: |")
        overall_gpu = summarize_gpu_window(gpu_samples, None)
        for idx, st in overall_gpu.items():
            vram_s = (
                f"{st['peak_vram_mib']:.0f} MiB ({st['peak_vram_gib']:.2f} GiB)"
                if st["peak_vram_mib"] is not None and st["peak_vram_gib"] is not None
                else NA
            )
            lines.append(
                f"| Overall | GPU {idx} | {int(st['samples'] or 0)} | {vram_s} | "
                f"{fmt_num(st['peak_util_pct'], 1, '%')} | {fmt_num(st['mean_util_pct'], 1, '%')} | "
                f"{fmt_num(st['peak_temp_c'], 1)} | {fmt_num(st['peak_power_w'], 1)} |"
            )
        for ph in discovered_phases:
            win = phase_windows.get(ph, (None, None))
            if win[0] is None or win[1] is None:
                continue
            ph_gpu = summarize_gpu_window(gpu_samples, win)
            for idx, st in ph_gpu.items():
                vram_s = (
                    f"{st['peak_vram_mib']:.0f} MiB ({st['peak_vram_gib']:.2f} GiB)"
                    if st["peak_vram_mib"] is not None and st["peak_vram_gib"] is not None
                    else NA
                )
                lines.append(
                    f"| Phase {ph} | GPU {idx} | {int(st['samples'] or 0)} | {vram_s} | "
                    f"{fmt_num(st['peak_util_pct'], 1, '%')} | {fmt_num(st['mean_util_pct'], 1, '%')} | "
                    f"{fmt_num(st['peak_temp_c'], 1)} | {fmt_num(st['peak_power_w'], 1)} |"
                )
        lines.append("")

    # 7. Mesh & SGLang Prometheus Counters
    lines.append("## 7. Mesh & SGLang Prometheus Telemetry Summary")
    lines.append("")
    if not mesh_metrics_summary and not sglang_samples:
        lines.append(f"Data status: {NA}")
        lines.append("")
    else:
        if mesh_metrics_summary:
            mc = mesh_metrics_summary.get("max_counters", {})
            lines.append("| MagicBoxMesh Metric | Max Observed Value |")
            lines.append("| :--- | ---: |")
            for k in sorted(mc.keys()):
                lines.append(f"| `{k}` | {mc[k]:.0f} |")
            for sid, tr in sorted(mesh_metrics_summary.get("max_trips_by_slice", {}).items()):
                lines.append(f"| `magic_box_mesh_slice_breaker_trips_total{{slice_id=\"{sid}\"}}` | {tr} |")
            for sid, kv in sorted(mesh_metrics_summary.get("max_kv_by_slice", {}).items()):
                lines.append(f"| `magic_box_mesh_slice_kv_usage{{slice_id=\"{sid}\"}}` | {kv:.4f} |")
            lines.append("")
        if sglang_samples or state_samples:
            by_target: dict[str, dict[str, float]] = {}
            for s in sglang_samples:
                t = str(s.get("target", "unknown"))
                agg = by_target.setdefault(t, {})
                for field_name in ("token_usage", "num_running_reqs", "num_queue_reqs", "cache_hit_rate", "gen_throughput"):
                    val = s.get(field_name)
                    if isinstance(val, (int, float)) and math.isfinite(val):
                        prev = agg.get(field_name)
                        if prev is None or val > prev:
                            agg[field_name] = float(val)
            # Supplement port 30001 (vLLM) or any slice telemetry captured via mesh_state.jsonl.
            for samp in state_samples:
                for sid, sl in samp.slices.items():
                    if sl.get("adapter") == "vllm_prometheus" or "nemochonk" in sid:
                        t = "nemochonk-95b (:30001, via mesh vllm_prometheus)"
                        agg = by_target.setdefault(t, {})
                        for src_k, dst_k in (
                            ("kv_usage", "token_usage"),
                            ("scraped_running", "num_running_reqs"),
                            ("scraped_waiting", "num_queue_reqs"),
                            ("cache_hit_rate", "cache_hit_rate"),
                        ):
                            val = parse_float_loose(sl.get(src_k))
                            if val is not None:
                                prev = agg.get(dst_k)
                                if prev is None or val > prev:
                                    agg[dst_k] = val
            lines.append("| Engine Target | Peak `token_usage` / `kv_usage` | Peak `num_running_reqs` | Peak `num_queue_reqs` | Peak `cache_hit_rate` | Peak `gen_throughput` |")
            lines.append("| :--- | ---: | ---: | ---: | ---: | ---: |")
            for t, agg in sorted(by_target.items()):
                lines.append(
                    f"| `{t}` | {fmt_num(agg.get('token_usage'), 4)} | {fmt_num(agg.get('num_running_reqs'), 1)} | "
                    f"{fmt_num(agg.get('num_queue_reqs'), 1)} | {fmt_num(agg.get('cache_hit_rate'), 4)} | "
                    f"{fmt_num(agg.get('gen_throughput'), 1)} |"
                )
            lines.append("")

    # 8. Phase 1B Standard Serving Benchmarks
    lines.append("## 8. Phase 1B Standard Serving Benchmarks (`sglang.bench_serving`)")
    lines.append("")
    if not serving_bench["gsp"] and not serving_bench["sharegpt"]:
        lines.append(f"Data status: {NA}")
        lines.append("")
    else:
        lines.append(
            "| Suite | Model | Completed / Prompts | Req Throughput (req/s) | Output Throughput (tok/s) | "
            "TTFT Mean / Median / P99 (ms) | TPOT Mean / Median / P99 (ms) | ITL Mean / P99 (ms) |"
        )
        lines.append("| :--- | :--- | :--- | ---: | ---: | :--- | :--- | :--- |")
        for suite_label, suite_key in (("generated-shared-prefix", "gsp"), ("sharegpt", "sharegpt")):
            for model, rec in sorted(serving_bench[suite_key].items()):
                comp = rec.get("completed")
                n_prompts = rec.get("num_prompts")
                comp_str = f"{comp}/{n_prompts}" if comp is not None else NA
                req_thr = parse_float_loose(rec.get("request_throughput"))
                out_thr = parse_float_loose(rec.get("output_throughput"))
                ttft_s = (
                    f"{fmt_num(parse_float_loose(rec.get('mean_ttft_ms')), 1)} / "
                    f"{fmt_num(parse_float_loose(rec.get('median_ttft_ms')), 1)} / "
                    f"{fmt_num(parse_float_loose(rec.get('p99_ttft_ms')), 1)}"
                )
                tpot_s = (
                    f"{fmt_num(parse_float_loose(rec.get('mean_tpot_ms')), 1)} / "
                    f"{fmt_num(parse_float_loose(rec.get('median_tpot_ms')), 1)} / "
                    f"{fmt_num(parse_float_loose(rec.get('p99_tpot_ms')), 1)}"
                )
                itl_s = (
                    f"{fmt_num(parse_float_loose(rec.get('mean_itl_ms')), 1)} / "
                    f"{fmt_num(parse_float_loose(rec.get('p99_itl_ms')), 1)}"
                )
                lines.append(
                    f"| `{suite_label}` | `{model}` | {comp_str} | {fmt_num(req_thr, 2)} | {fmt_num(out_thr, 1)} | "
                    f"{ttft_s} | {tpot_s} | {itl_s} |"
                )
        lines.append("")

    # 9. Tier 2 Quality Benchmarks (lm-eval)
    lines.append("## 9. Tier 2 Quality Benchmarks (`lm-eval`)")
    lines.append("")
    if not lm_scores and not lm_statuses:
        lines.append(f"Data status: {NA}")
        lines.append("")
    else:
        lines.append("| Model | Task | Metric | Score |")
        lines.append("| :--- | :--- | :--- | :--- |")
        all_q_models = [m for m in MODELS_ORDER if m in lm_scores or m in lm_statuses] + [
            m for m in sorted(set(lm_scores.keys()) | set(lm_statuses.keys())) if m not in MODELS_ORDER
        ]
        for model in all_q_models:
            tmap = lm_scores.get(model, {})
            for task_name, metrics_dict in sorted(tmap.items()):
                # Pair primary metrics with matching *_stderr metrics when present.
                for m_key, m_val in sorted(metrics_dict.items()):
                    if "stderr" in m_key:
                        continue
                    stderr_key = m_key.replace(",", "_stderr,", 1) if "," in m_key else f"{m_key}_stderr"
                    stderr_val = metrics_dict.get(stderr_key)
                    if stderr_val is not None:
                        score_str = f"{m_val:.4f} (+/- {stderr_val:.4f})"
                    else:
                        score_str = f"{m_val:.4f}"
                    lines.append(f"| `{model}` | `{task_name}` | `{m_key}` | {score_str} |")
            # Also report skipped/failed tasks transparently from task_status.jsonl.
            for st_rec in lm_statuses.get(model, []):
                if st_rec.get("status") != "ok":
                    t_name = st_rec.get("task", "unknown")
                    if t_name not in tmap:
                        lines.append(
                            f"| `{model}` | `{t_name}` | `status` | `{st_rec.get('status')}` ({st_rec.get('detail', '')[:120]}) |"
                        )
        lines.append("")

    # 10. Observed Bottlenecks & Code-Level Patch Proposals
    lines.append("## 10. Observed Bottlenecks & Evidence-Backed Code-Level Patch Proposals")
    lines.append("")
    lines.append("### Observed Bottlenecks")
    lines.append("")
    for item in bottlenecks:
        lines.append(f"- {item}")
    lines.append("")
    lines.append("### Concrete Code-Level Patch Proposals")
    lines.append("")
    for item in patches:
        lines.append(f"- {item}")
    lines.append("")

    return "\n".join(lines)


def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    script_dir = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(
        description="Generate chaos_test_report.md directly from raw artifacts/ evidence."
    )
    parser.add_argument(
        "--artifacts-dir",
        default="./artifacts",
        help="Path to raw artifacts directory (default: ./artifacts).",
    )
    parser.add_argument(
        "--output",
        default=str(script_dir / "chaos_test_report.md"),
        help="Output markdown report path.",
    )
    parser.add_argument(
        "--mesh-yaml",
        default=str(script_dir / "mesh_runtime.yaml"),
        help="Optional mesh_runtime.yaml path for config thresholds and slice ID resolution.",
    )
    return parser.parse_args(argv)


def main(argv: Optional[list[str]] = None) -> int:
    args = parse_args(argv)
    artifacts_dir = Path(args.artifacts_dir).resolve()
    mesh_yaml = Path(args.mesh_yaml).resolve() if args.mesh_yaml else None
    out_path = Path(args.output).resolve()

    report_md = generate_markdown_report(artifacts_dir, mesh_yaml)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(report_md, encoding="utf-8")
    print(f"Generated report: {out_path} ({len(report_md)} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
