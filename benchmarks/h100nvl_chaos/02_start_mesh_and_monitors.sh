#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Phase 2: Validate/doctor mesh config, launch magic-box-mesh (:8080 data / :9090 admin),
# verify 3/3 slices fresh+KV, and start 3 background telemetry daemons (with --stop support).
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ARTIFACTS_DIR="${ARTIFACTS_DIR:-${SCRIPT_DIR}/artifacts}"
mkdir -p "${ARTIFACTS_DIR}"
ARTIFACTS_DIR="$(cd "${ARTIFACTS_DIR}" && pwd)"

MAGIC_BOX_MESH_DIR="${MAGIC_BOX_MESH_DIR:-$(cd "${SCRIPT_DIR}/../.." && pwd)}"
MESH_CFG="${SCRIPT_DIR}/mesh_runtime.yaml"
NODE_FRAGMENT=""
STOP_ONLY="false"
ALLOW_MISSING_KV_FOR_GENERIC="${ALLOW_MISSING_KV_FOR_GENERIC:-0}"
SGLANG_SCRAPE_INTERVAL_MS="${SGLANG_SCRAPE_INTERVAL_MS:-1000}"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --stop)
      STOP_ONLY="true"
      shift
      ;;
    --mesh|-c)
      MESH_CFG="$2"
      shift 2
      ;;
    --node-fragment)
      NODE_FRAGMENT="$2"
      shift 2
      ;;
    --artifacts-dir)
      ARTIFACTS_DIR="$2"
      mkdir -p "${ARTIFACTS_DIR}"
      ARTIFACTS_DIR="$(cd "${ARTIFACTS_DIR}" && pwd)"
      shift 2
      ;;
    -h|--help)
      echo "Usage: $0 [--mesh <mesh.yaml>] [--artifacts-dir <dir>] [--stop]"
      exit 0
      ;;
    *)
      echo "[ERROR] Unknown argument: $1" >&2
      exit 1
      ;;
  esac
done

MESH_PID_FILE="${ARTIFACTS_DIR}/mesh.pid"
MONITORS_PIDS_FILE="${ARTIFACTS_DIR}/monitors.pids"
INTERVAL_FILE="${ARTIFACTS_DIR}/monitor_interval_ms"

stop_pid_gracefully() {
  local pid="$1"
  local label="$2"
  if [[ -z "${pid}" || ! "${pid}" =~ ^[0-9]+$ ]]; then
    return 0
  fi
  if ! kill -0 "${pid}" 2>/dev/null; then
    return 0
  fi
  echo "[INFO] Stopping ${label} (pid=${pid})..."
  kill -TERM "${pid}" 2>/dev/null || true
  local i
  for i in $(seq 1 20); do
    if ! kill -0 "${pid}" 2>/dev/null; then
      return 0
    fi
    sleep 0.25
  done
  kill -KILL "${pid}" 2>/dev/null || true
}

stop_all_services() {
  if [[ -f "${MONITORS_PIDS_FILE}" ]]; then
    while IFS= read -r line; do
      [[ -z "${line}" || "${line}" == \#* ]] && continue
      local name pid
      if [[ "${line}" == *:* ]]; then
        name="${line%%:*}"
        pid="${line#*:}"
      else
        name="monitor"
        pid="${line}"
      fi
      stop_pid_gracefully "${pid}" "${name}"
    done < "${MONITORS_PIDS_FILE}"
    rm -f "${MONITORS_PIDS_FILE}"
  fi

  if [[ -f "${MESH_PID_FILE}" ]]; then
    local mpid
    mpid="$(cat "${MESH_PID_FILE}" 2>/dev/null || true)"
    stop_pid_gracefully "${mpid}" "magic-box-mesh"
    rm -f "${MESH_PID_FILE}"
  fi
}

if [[ "${STOP_ONLY}" == "true" ]]; then
  stop_all_services
  echo "[OK] Stopped magic-box-mesh and all background monitors."
  exit 0
fi

resolve_mesh_bin() {
  if [[ -n "${MESH_BIN:-}" && -x "${MESH_BIN}" ]]; then
    echo "${MESH_BIN}"
    return 0
  fi
  local os arch
  os="$(uname -s)"
  arch="$(uname -m)"
  if [[ "${os}" == "Linux" ]]; then
    if [[ "${arch}" == "x86_64" || "${arch}" == "amd64" ]]; then
      if [[ -x "${MAGIC_BOX_MESH_DIR}/build/magic-box-mesh-linux-amd64" ]]; then
        echo "${MAGIC_BOX_MESH_DIR}/build/magic-box-mesh-linux-amd64"
        return 0
      fi
    elif [[ "${arch}" == "aarch64" || "${arch}" == "arm64" ]]; then
      if [[ -x "${MAGIC_BOX_MESH_DIR}/build/magic-box-mesh-linux-arm64" ]]; then
        echo "${MAGIC_BOX_MESH_DIR}/build/magic-box-mesh-linux-arm64"
        return 0
      fi
    fi
  fi
  if [[ -x "${MAGIC_BOX_MESH_DIR}/build/magic-box-mesh-host" ]]; then
    echo "${MAGIC_BOX_MESH_DIR}/build/magic-box-mesh-host"
    return 0
  fi
  if command -v magic-box-mesh >/dev/null 2>&1; then
    command -v magic-box-mesh
    return 0
  fi
  echo ""
}

MESH_BIN="$(resolve_mesh_bin)"
if [[ -z "${MESH_BIN}" ]]; then
  echo "[ERROR] magic-box-mesh binary not found. Set MESH_BIN or build under ${MAGIC_BOX_MESH_DIR}/build." >&2
  exit 1
fi

if [[ ! -f "${MESH_CFG}" ]]; then
  echo "[ERROR] Mesh config not found: ${MESH_CFG}" >&2
  exit 1
fi

# Ensure clean slate if re-invoked.
stop_all_services

# Raise RLIMIT_NOFILE so MESH-DOC-05 passes cleanly and SSE concurrency has headroom.
ulimit -n 65536 2>/dev/null || ulimit -n 16384 2>/dev/null || true

FRAGMENT_ARGS=()
if [[ -n "${NODE_FRAGMENT}" ]]; then
  if [[ ! -f "${NODE_FRAGMENT}" ]]; then
    echo "[ERROR] Node fragment not found: ${NODE_FRAGMENT}" >&2
    exit 1
  fi
  FRAGMENT_ARGS=(--node-fragment "${NODE_FRAGMENT}")
fi

echo "[INFO] Running magic-box-mesh validate --strict on ${MESH_CFG} ${FRAGMENT_ARGS[*]:-}..."
"${MESH_BIN}" validate --mesh "${MESH_CFG}" "${FRAGMENT_ARGS[@]}" --strict --json > "${ARTIFACTS_DIR}/mesh_validate.json"
echo "[OK] validate --strict passed (saved to ${ARTIFACTS_DIR}/mesh_validate.json)"

echo "[INFO] Running magic-box-mesh doctor --strict --json on ${MESH_CFG} ${FRAGMENT_ARGS[*]:-}..."
set +e
"${MESH_BIN}" doctor --mesh "${MESH_CFG}" "${FRAGMENT_ARGS[@]}" --strict --json > "${ARTIFACTS_DIR}/mesh_doctor.json"
DOCTOR_EXIT=$?
set -e
if [[ "${DOCTOR_EXIT}" -ne 0 ]]; then
  echo "[ERROR] magic-box-mesh doctor --strict exited ${DOCTOR_EXIT}. See ${ARTIFACTS_DIR}/mesh_doctor.json:" >&2
  cat "${ARTIFACTS_DIR}/mesh_doctor.json" >&2
  exit "${DOCTOR_EXIT}"
fi
echo "[OK] doctor --strict passed (saved to ${ARTIFACTS_DIR}/mesh_doctor.json)"

# Launch magic-box-mesh on isolated loopback Data Plane (:8080) and Admin Plane (:9090).
MESH_LOG="${ARTIFACTS_DIR}/mesh.log"
echo "[INFO] Starting magic-box-mesh serve (data=127.0.0.1:8080, admin=127.0.0.1:9090)..."
nohup "${MESH_BIN}" serve \
  --mesh "${MESH_CFG}" \
  "${FRAGMENT_ARGS[@]}" \
  --listen 127.0.0.1:8080 \
  --admin-listen 127.0.0.1:9090 \
  --log-format json \
  >> "${MESH_LOG}" 2>&1 < /dev/null &
MESH_PID=$!
echo "${MESH_PID}" > "${MESH_PID_FILE}"

# Wait for /readyz HTTP 200 (up to 30s).
READY_OK="false"
for _ in $(seq 1 60); do
  if ! kill -0 "${MESH_PID}" 2>/dev/null; then
    echo "[ERROR] magic-box-mesh exited prematurely. Tail of ${MESH_LOG}:" >&2
    tail -n 40 "${MESH_LOG}" >&2 || true
    exit 1
  fi
  CODE="$(curl -sS -o /dev/null -w "%{http_code}" --max-time 2 "http://127.0.0.1:9090/readyz" 2>/dev/null || echo "000")"
  if [[ "${CODE}" == "200" ]]; then
    READY_OK="true"
    break
  fi
  sleep 0.5
done

if [[ "${READY_OK}" != "true" ]]; then
  echo "[ERROR] Timed out waiting for http://127.0.0.1:9090/readyz HTTP 200." >&2
  tail -n 40 "${MESH_LOG}" >&2 || true
  exit 1
fi
echo "[OK] /readyz returned HTTP 200 (pid=${MESH_PID})"

# Verify /admin/v1/state reports 3/3 slices fresh=true, matched_series>0, has_kv_usage=true.
READY_STATE_JSON="${ARTIFACTS_DIR}/mesh_ready_state.json"
python3 - "${READY_STATE_JSON}" "${ALLOW_MISSING_KV_FOR_GENERIC}" <<'PYEOF'
import json
import sys
import time
import urllib.request
from pathlib import Path

out_path = Path(sys.argv[1])
allow_missing_kv_generic = sys.argv[2] == "1"

deadline = time.time() + 15.0
last_state = None
last_errors = []

while time.time() < deadline:
    try:
        with urllib.request.urlopen("http://127.0.0.1:9090/admin/v1/state", timeout=3) as resp:
            if resp.status == 200:
                state = json.loads(resp.read().decode("utf-8"))
                last_state = state
                slices = state.get("slices") or {}
                errs = []
                if len(slices) < 3:
                    errs.append(f"expected 3 slices, found {len(slices)}")
                for sid, sl in sorted(slices.items()):
                    fresh = bool(sl.get("fresh"))
                    matched = int(sl.get("matched_series") or 0)
                    has_kv = bool(sl.get("has_kv_usage"))
                    adapter = sl.get("adapter")
                    if not fresh:
                        errs.append(f"{sid}: fresh=false (last_error={sl.get('last_error')})")
                    if matched <= 0:
                        errs.append(f"{sid}: matched_series={matched}")
                    if not has_kv:
                        if not (allow_missing_kv_generic and adapter == "generic_prometheus"):
                            errs.append(f"{sid}: has_kv_usage=false (adapter={adapter})")
                last_errors = errs
                if not errs and len(slices) == 3:
                    out_path.write_text(json.dumps(state, indent=2) + "\n", encoding="utf-8")
                    summary = {
                        sid: {
                            "fresh": sl.get("fresh"),
                            "matched_series": sl.get("matched_series"),
                            "has_kv_usage": sl.get("has_kv_usage"),
                            "kv_usage": sl.get("kv_usage"),
                            "adapter": sl.get("adapter"),
                        }
                        for sid, sl in sorted(slices.items())
                    }
                    print("[OK] /admin/v1/state verified 3/3 slices fresh + KV:")
                    print(json.dumps(summary, indent=2))
                    sys.exit(0)
    except Exception as exc:
        last_errors = [str(exc)]
    time.sleep(0.5)

if last_state is not None:
    out_path.write_text(json.dumps(last_state, indent=2) + "\n", encoding="utf-8")
print(f"[ERROR] /admin/v1/state failed 3/3 slice verification: {last_errors}", file=sys.stderr)
sys.exit(1)
PYEOF

# Initialize dynamic polling interval control file (1000ms default; Phase 4 can write 250).
if [[ ! -f "${INTERVAL_FILE}" ]]; then
  echo "1000" > "${INTERVAL_FILE}"
fi

: > "${MONITORS_PIDS_FILE}"

# ---------------------------------------------------------------------------
# Daemon 1: nvidia-smi CSV monitor at 1s interval -> artifacts/nvidia_smi.csv
# ---------------------------------------------------------------------------
NVIDIA_CSV="${ARTIFACTS_DIR}/nvidia_smi.csv"
if command -v nvidia-smi >/dev/null 2>&1; then
  if command -v setsid >/dev/null 2>&1; then
    setsid nvidia-smi \
      --query-gpu=timestamp,index,name,utilization.gpu,utilization.memory,memory.used,memory.free,memory.total,temperature.gpu,power.draw,clocks.sm,pstate \
      --format=csv,nounits \
      -l 1 \
      >> "${NVIDIA_CSV}" 2>> "${ARTIFACTS_DIR}/monitor_nvidia_smi.err" < /dev/null &
  else
    nohup nvidia-smi \
      --query-gpu=timestamp,index,name,utilization.gpu,utilization.memory,memory.used,memory.free,memory.total,temperature.gpu,power.draw,clocks.sm,pstate \
      --format=csv,nounits \
      -l 1 \
      >> "${NVIDIA_CSV}" 2>> "${ARTIFACTS_DIR}/monitor_nvidia_smi.err" < /dev/null &
  fi
  NVIDIA_PID=$!
  echo "nvidia_smi:${NVIDIA_PID}" >> "${MONITORS_PIDS_FILE}"
  echo "[OK] Started nvidia-smi CSV daemon (pid=${NVIDIA_PID}) -> ${NVIDIA_CSV}"
else
  echo "[WARN] nvidia-smi not found; skipping GPU CSV daemon." >&2
fi

# ---------------------------------------------------------------------------
# Daemon 2: Mesh /admin/v1/state and /metrics poller (dynamic monitor_interval_ms)
#           -> artifacts/mesh_state.jsonl and artifacts/mesh_metrics.jsonl
# ---------------------------------------------------------------------------
MESH_STATE_JSONL="${ARTIFACTS_DIR}/mesh_state.jsonl"
MESH_METRICS_JSONL="${ARTIFACTS_DIR}/mesh_metrics.jsonl"

nohup python3 -u -c '
import json
import signal
import sys
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

state_out = Path(sys.argv[1])
metrics_out = Path(sys.argv[2])
interval_file = Path(sys.argv[3])

running = True
def handle_sig(_signum, _frame):
    global running
    running = False

signal.signal(signal.SIGTERM, handle_sig)
signal.signal(signal.SIGINT, handle_sig)

def read_interval_ms() -> int:
    try:
        raw = interval_file.read_text(encoding="utf-8").strip()
        val = int(raw)
        return max(100, min(10000, val))
    except Exception:
        return 1000

def parse_prom_lines(text: str) -> dict:
    parsed = {}
    for ln in text.splitlines():
        if not ln or ln.startswith("#"):
            continue
        parts = ln.rsplit(" ", 1)
        if len(parts) != 2:
            continue
        key, val_s = parts[0].strip(), parts[1].strip()
        try:
            parsed[key] = float(val_s)
        except ValueError:
            parsed[key] = val_s
    return parsed

with state_out.open("a", encoding="utf-8", buffering=1) as sf, \
     metrics_out.open("a", encoding="utf-8", buffering=1) as mf:
    while running:
        t0 = time.monotonic()
        interval_ms = read_interval_ms()
        now_dt = datetime.now(timezone.utc)
        ts_utc = now_dt.strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3] + "Z"
        ts_epoch_ms = int(now_dt.timestamp() * 1000)

        # Poll /admin/v1/state
        s_rec = {"ts_utc": ts_utc, "ts_epoch_ms": ts_epoch_ms, "interval_ms": interval_ms}
        try:
            with urllib.request.urlopen("http://127.0.0.1:9090/admin/v1/state", timeout=2.0) as resp:
                s_rec["http_status"] = resp.status
                s_rec["ok"] = (resp.status == 200)
                s_rec["state"] = json.loads(resp.read().decode("utf-8"))
        except Exception as exc:
            s_rec["http_status"] = 0
            s_rec["ok"] = False
            s_rec["error"] = str(exc)
        sf.write(json.dumps(s_rec, separators=(",", ":")) + "\n")
        sf.flush()

        # Poll /metrics
        m_rec = {"ts_utc": ts_utc, "ts_epoch_ms": ts_epoch_ms, "interval_ms": interval_ms}
        try:
            with urllib.request.urlopen("http://127.0.0.1:9090/metrics", timeout=2.0) as resp:
                body = resp.read().decode("utf-8", errors="replace")
                m_rec["http_status"] = resp.status
                m_rec["ok"] = (resp.status == 200)
                m_rec["metrics"] = parse_prom_lines(body)
        except Exception as exc:
            m_rec["http_status"] = 0
            m_rec["ok"] = False
            m_rec["error"] = str(exc)
        mf.write(json.dumps(m_rec, separators=(",", ":")) + "\n")
        mf.flush()

        elapsed = time.monotonic() - t0
        sleep_s = max(0.02, (interval_ms / 1000.0) - elapsed)
        deadline = time.monotonic() + sleep_s
        while running and time.monotonic() < deadline:
            time.sleep(min(0.05, max(0.0, deadline - time.monotonic())))
' "${MESH_STATE_JSONL}" "${MESH_METRICS_JSONL}" "${INTERVAL_FILE}" \
  >> "${ARTIFACTS_DIR}/monitor_mesh.err" 2>&1 < /dev/null &
MESH_MON_PID=$!
echo "mesh_poller:${MESH_MON_PID}" >> "${MONITORS_PIDS_FILE}"
echo "[OK] Started mesh state/metrics poller (pid=${MESH_MON_PID}, interval_file=${INTERVAL_FILE})"

# ---------------------------------------------------------------------------
# Daemon 3: SGLang / backend /metrics scraper (:30001, :30002, :30003) at 1s interval
#           -> artifacts/sglang_metrics.jsonl
# ---------------------------------------------------------------------------
SGLANG_METRICS_JSONL="${ARTIFACTS_DIR}/sglang_metrics.jsonl"

nohup python3 -u -c '
import json
import signal
import sys
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

out_file = Path(sys.argv[1])
interval_ms = max(200, int(sys.argv[2]))
ports = [30001, 30002, 30003]

KEY_PREFIXES = (
    "sglang:num_running_reqs",
    "sglang_num_running_reqs",
    "sglang:num_queue_reqs",
    "sglang_num_queue_reqs",
    "sglang:num_prefill_prealloc_queue_reqs",
    "sglang:token_usage",
    "sglang_token_usage",
    "sglang:cache_hit_rate",
    "sglang:gen_throughput",
    "sglang:cached_tokens",
    "sglang:prompt_tokens",
    "sglang:generation_tokens",
    "llamacpp:requests_processing",
    "llamacpp:requests_deferred",
    "llamacpp:kv_cache_usage_ratio",
    "llamacpp:prompt_tokens_total",
    "llamacpp:tokens_predicted_total",
    "vllm:num_requests_running",
    "vllm:num_requests_waiting",
    "vllm:kv_cache_usage_perc",
    "vllm:gpu_cache_usage_perc",
    "vllm:prefix_cache_hits",
    "vllm:prefix_cache_queries",
    "vllm:prompt_tokens_total",
    "vllm:generation_tokens_total",
)

running = True
def handle_sig(_signum, _frame):
    global running
    running = False

signal.signal(signal.SIGTERM, handle_sig)
signal.signal(signal.SIGINT, handle_sig)

def scrape_port(port: int) -> dict:
    t_start = time.monotonic()
    url = f"http://127.0.0.1:{port}/metrics"
    try:
        with urllib.request.urlopen(url, timeout=0.6) as resp:
            body = resp.read().decode("utf-8", errors="replace")
            elapsed_ms = round((time.monotonic() - t_start) * 1000.0, 2)
            series = {}
            for ln in body.splitlines():
                if not ln or ln.startswith("#"):
                    continue
                if not ln.startswith(KEY_PREFIXES):
                    continue
                parts = ln.rsplit(" ", 1)
                if len(parts) != 2:
                    continue
                k, v_s = parts[0].strip(), parts[1].strip()
                try:
                    series[k] = float(v_s)
                except ValueError:
                    series[k] = v_s
            return {
                "ok": (resp.status == 200),
                "http_status": resp.status,
                "scrape_ms": elapsed_ms,
                "series": series,
            }
    except Exception as exc:
        elapsed_ms = round((time.monotonic() - t_start) * 1000.0, 2)
        return {
            "ok": False,
            "http_status": 0,
            "scrape_ms": elapsed_ms,
            "error": str(exc),
        }

with out_file.open("a", encoding="utf-8", buffering=1) as fh:
    while running:
        t0 = time.monotonic()
        now_dt = datetime.now(timezone.utc)
        rec = {
            "ts_utc": now_dt.strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3] + "Z",
            "ts_epoch_ms": int(now_dt.timestamp() * 1000),
            "ports": {str(p): scrape_port(p) for p in ports},
        }
        fh.write(json.dumps(rec, separators=(",", ":")) + "\n")
        fh.flush()

        elapsed = time.monotonic() - t0
        sleep_s = max(0.05, (interval_ms / 1000.0) - elapsed)
        deadline = time.monotonic() + sleep_s
        while running and time.monotonic() < deadline:
            time.sleep(min(0.05, max(0.0, deadline - time.monotonic())))
' "${SGLANG_METRICS_JSONL}" "${SGLANG_SCRAPE_INTERVAL_MS}" \
  >> "${ARTIFACTS_DIR}/monitor_sglang.err" 2>&1 < /dev/null &
SGLANG_MON_PID=$!
echo "sglang_scraper:${SGLANG_MON_PID}" >> "${MONITORS_PIDS_FILE}"
echo "[OK] Started SGLang /metrics scraper (pid=${SGLANG_MON_PID}) -> ${SGLANG_METRICS_JSONL}"

# Brief liveness confirmation for all background daemons.
sleep 2
DEAD_COUNT=0
while IFS= read -r line; do
  [[ -z "${line}" ]] && continue
  name="${line%%:*}"
  pid="${line#*:}"
  if ! kill -0 "${pid}" 2>/dev/null; then
    echo "[ERROR] Monitor daemon ${name} (pid=${pid}) exited unexpectedly!" >&2
    DEAD_COUNT=$((DEAD_COUNT + 1))
  fi
done < "${MONITORS_PIDS_FILE}"

if [[ "${DEAD_COUNT}" -gt 0 ]]; then
  echo "[ERROR] ${DEAD_COUNT} monitor daemon(s) failed startup check. Inspect ${ARTIFACTS_DIR}/monitor_*.err." >&2
  exit 1
fi

echo "[OK] magic-box-mesh (pid=${MESH_PID}) and background monitors are live:"
echo "  - Mesh data plane:   http://127.0.0.1:8080"
echo "  - Mesh admin plane:  http://127.0.0.1:9090"
echo "  - Mesh PID file:     ${MESH_PID_FILE}"
echo "  - Monitors PID file: ${MONITORS_PIDS_FILE}"
echo "  - Dynamic interval:  ${INTERVAL_FILE} (write 250 for Phase 4 high-rate polling)"
echo "  - Stop all cleanly:  $0 --stop"
