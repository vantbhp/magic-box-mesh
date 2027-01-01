#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Phase 1: Auto-select HF_HOME, probe SGLang PLE flags, launch 3 co-located models on 2x H100 NVL
# with 3-tier fallback ladder, VRAM step-down (0.92 -> 0.90), live smoke/metrics verification,
# and Port 30003 chaos control scripts (kill/freeze/unfreeze/restart).
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ARTIFACTS_DIR="${ARTIFACTS_DIR:-${SCRIPT_DIR}/artifacts}"
mkdir -p "${ARTIFACTS_DIR}"
ARTIFACTS_DIR="$(cd "${ARTIFACTS_DIR}" && pwd)"

MESH_RUNTIME_YAML="${MESH_RUNTIME_YAML:-${SCRIPT_DIR}/mesh_runtime.yaml}"
MESH_DEFAULT_SHED_YAML="${MESH_DEFAULT_SHED_YAML:-${SCRIPT_DIR}/mesh_runtime_default_shed.yaml}"

SGLANG_MODE="${SGLANG_MODE:-auto}" # auto | docker | host
SGLANG_IMAGE="${SGLANG_IMAGE:-lmsysorg/sglang:dev-cu13}"
SGLANG_PYTHON="${SGLANG_PYTHON:-python3}"
LLAMA_SERVER_BIN="${LLAMA_SERVER_BIN:-llama-server}"
LLAMA_IMAGE="${LLAMA_IMAGE:-ghcr.io/ggml-org/llama.cpp:server-cuda}"
HEALTH_TIMEOUT_SEC="${HEALTH_TIMEOUT_SEC:-600}"
HF_TOKEN="${HF_TOKEN:-}"

# Helper: stop a specific managed port process/container cleanly.
stop_port() {
  local port="$1"
  local meta="${ARTIFACTS_DIR}/port_${port}.meta.json"
  local cname="chaos-sglang-${port}"

  if command -v docker >/dev/null 2>&1; then
    if docker ps -a --format '{{.Names}}' 2>/dev/null | grep -qx "${cname}"; then
      docker unpause "${cname}" >/dev/null 2>&1 || true
      docker rm -f "${cname}" >/dev/null 2>&1 || true
    fi
  fi

  if [[ -f "${meta}" ]]; then
    local pid mode
    pid="$(python3 -c 'import json,sys; d=json.load(open(sys.argv[1])); print(d.get("pid") or "")' "${meta}" 2>/dev/null || true)"
    mode="$(python3 -c 'import json,sys; d=json.load(open(sys.argv[1])); print(d.get("mode") or "")' "${meta}" 2>/dev/null || true)"
    if [[ "${mode}" == "host" && -n "${pid}" && "${pid}" =~ ^[0-9]+$ ]]; then
      # Resume if frozen, then terminate process group and children.
      kill -CONT -- "-${pid}" 2>/dev/null || kill -CONT "${pid}" 2>/dev/null || true
      kill -TERM -- "-${pid}" 2>/dev/null || kill -TERM "${pid}" 2>/dev/null || true
      sleep 1
      kill -KILL -- "-${pid}" 2>/dev/null || kill -KILL "${pid}" 2>/dev/null || true
    fi
  fi

  if command -v fuser >/dev/null 2>&1; then
    fuser -k -9 "${port}/tcp" >/dev/null 2>&1 || true
  fi
}

stop_all_ports() {
  echo "[INFO] Stopping all managed model servers (30001, 30002, 30003)..."
  stop_port 30003
  stop_port 30002
  stop_port 30001
  echo "[OK] All managed model servers stopped."
}

if [[ "${1:-}" == "--stop-all" ]]; then
  stop_all_ports
  exit 0
fi

# ---------------------------------------------------------------------------
# Step 1: Select largest writable mount (>= 250 GB free) for HF_HOME
#         Fall back to /dev/shm/hf_cache ONLY if needed and RAM >= 700 GB free
# ---------------------------------------------------------------------------
select_hf_home() {
  if [[ -n "${HF_HOME:-}" ]]; then
    mkdir -p "${HF_HOME}"
    echo "${HF_HOME}"
    return 0
  fi

  python3 - <<'PYEOF'
import os
import shutil
import subprocess
import sys

MIN_DISK_BYTES = 250 * (1024 ** 3)  # 250 GiB
MIN_RAM_BYTES = 700 * (1024 ** 3)   # 700 GiB

candidates = []
seen_devs = set()

# Parse df mounts for real local storage filesystems.
try:
    out = subprocess.check_output(["df", "-PB1"], text=True, stderr=subprocess.DEVNULL)
    for line in out.splitlines()[1:]:
        parts = line.split()
        if len(parts) < 6:
            continue
        fs, _total, _used, avail_s, _pct, mnt = parts[0], parts[1], parts[2], parts[3], parts[4], parts[5]
        if mnt.startswith(("/proc", "/sys", "/dev", "/run", "/boot", "/snap")):
            continue
        if fs in ("tmpfs", "devtmpfs", "overlay", "squashfs"):
            continue
        try:
            avail = int(avail_s)
        except ValueError:
            continue
        candidates.append((avail, mnt))
except Exception:
    pass

# Also consider explicit well-known writable locations.
for mnt in ["/ephemeral", "/mnt", "/data", "/workspace", os.path.expanduser("~"), "/tmp"]:
    if os.path.isdir(mnt):
        try:
            usage = shutil.disk_usage(mnt)
            candidates.append((usage.free, mnt))
        except OSError:
            pass

candidates.sort(key=lambda x: x[0], reverse=True)

def pick_writable_dir(base_mnt: str) -> str | None:
    if base_mnt == "/":
        sub = os.path.join(os.path.expanduser("~"), ".cache", "huggingface")
    elif base_mnt == os.path.expanduser("~"):
        sub = os.path.join(base_mnt, ".cache", "huggingface")
    else:
        sub = os.path.join(base_mnt, "hf_cache")
    try:
        os.makedirs(sub, exist_ok=True)
        probe = os.path.join(sub, ".write_probe")
        with open(probe, "w", encoding="utf-8") as fh:
            fh.write("ok")
        os.remove(probe)
        return sub
    except OSError:
        return None

best_fallback = None
for avail, mnt in candidates:
    try:
        st = os.stat(mnt)
        if st.st_dev in seen_devs:
            continue
        seen_devs.add(st.st_dev)
    except OSError:
        continue
    chosen = pick_writable_dir(mnt)
    if not chosen:
        continue
    if best_fallback is None:
        best_fallback = (avail, chosen)
    if avail >= MIN_DISK_BYTES:
        print(chosen)
        sys.exit(0)

# Fallback to /dev/shm/hf_cache ONLY if host RAM has >= 700 GiB free and /dev/shm is writable.
ram_avail = 0
if os.path.exists("/proc/meminfo"):
    with open("/proc/meminfo", encoding="utf-8") as fh:
        for line in fh:
            if line.startswith("MemAvailable:"):
                ram_avail = int(line.split()[1]) * 1024
                break

if ram_avail >= MIN_RAM_BYTES and os.path.isdir("/dev/shm"):
    shm_dir = "/dev/shm/hf_cache"
    try:
        os.makedirs(shm_dir, exist_ok=True)
        shm_free = shutil.disk_usage(shm_dir).free
        if shm_free >= MIN_DISK_BYTES:
            print(shm_dir)
            sys.exit(0)
    except OSError:
        pass

if best_fallback is not None:
    print(f"[WARN] No mount has >= 250 GiB free; using largest writable mount ({best_fallback[0] / (1024**3):.1f} GiB free): {best_fallback[1]}", file=sys.stderr)
    print(best_fallback[1])
    sys.exit(0)

print("/tmp/hf_cache")
PYEOF
}

HF_HOME="$(select_hf_home)"
export HF_HOME
mkdir -p "${HF_HOME}"
HF_FREE_GIB="$(python3 -c 'import shutil,sys; print(f"{shutil.disk_usage(sys.argv[1]).free / (1024**3):.2f}")' "${HF_HOME}")"
echo "[INFO] Selected HF_HOME=${HF_HOME} (${HF_FREE_GIB} GiB free)"

# ---------------------------------------------------------------------------
# Step 2: Resolve runtime mode (host vs docker) & discover SGLang PLE CLI flags
# ---------------------------------------------------------------------------
resolve_sglang_mode() {
  if [[ "${SGLANG_MODE}" == "host" || "${SGLANG_MODE}" == "docker" ]]; then
    echo "${SGLANG_MODE}"
    return 0
  fi
  if "${SGLANG_PYTHON}" -c "import sglang" >/dev/null 2>&1; then
    echo "host"
    return 0
  fi
  if command -v docker >/dev/null 2>&1 && docker info >/dev/null 2>&1; then
    echo "docker"
    return 0
  fi
  echo "[ERROR] Neither host python sglang nor accessible docker daemon found. Set SGLANG_MODE=docker|host." >&2
  return 1
}

RUNTIME_MODE="$(resolve_sglang_mode)"
echo "[INFO] Active SGLang runtime mode: ${RUNTIME_MODE}"
if [[ "${RUNTIME_MODE}" == "docker" ]]; then
  echo "[INFO] Docker SGLang image: ${SGLANG_IMAGE}"
fi

SGLANG_HELP_FILE="${ARTIFACTS_DIR}/sglang_launch_help.txt"
echo "[INFO] Checking sglang.launch_server --help to confirm exact PLE and runtime flags..."
if [[ "${RUNTIME_MODE}" == "host" ]]; then
  "${SGLANG_PYTHON}" -m sglang.launch_server --help > "${SGLANG_HELP_FILE}" 2>&1 || true
else
  docker run --rm --entrypoint python3 "${SGLANG_IMAGE}" -m sglang.launch_server --help > "${SGLANG_HELP_FILE}" 2>&1 || true
fi

PLE_FLAGS=()
if grep -q -- "--ple-offload-embedding" "${SGLANG_HELP_FILE}"; then
  PLE_FLAGS+=(--ple-offload-embedding)
  if grep -q -- "--ple-offload-backend" "${SGLANG_HELP_FILE}"; then
    PLE_FLAGS+=(--ple-offload-backend pinned)
  fi
elif grep -q -- "--enable-ple-offload" "${SGLANG_HELP_FILE}"; then
  PLE_FLAGS+=(--enable-ple-offload)
fi
echo "[INFO] Verified PLE flags from sglang.launch_server --help: ${PLE_FLAGS[*]:-NONE_DETECTED}"

CUDA_GRAPH_BS_FLAGS=()
if grep -q -- "--cuda-graph-max-bs-decode" "${SGLANG_HELP_FILE}"; then
  CUDA_GRAPH_BS_FLAGS+=(--cuda-graph-max-bs-decode 16)
elif grep -qE -- "--cuda-graph-max-bs([[:space:]]|$)" "${SGLANG_HELP_FILE}"; then
  CUDA_GRAPH_BS_FLAGS+=(--cuda-graph-max-bs 16)
fi
echo "[INFO] Verified CUDA graph BS flags: ${CUDA_GRAPH_BS_FLAGS[*]:-NONE_DETECTED}"

JIT_CACHE_ROOT="${JIT_CACHE_ROOT:-/mnt/ramdisk/jit_cache}"
if [[ ! -d "$(dirname "${JIT_CACHE_ROOT}")" ]]; then
  JIT_CACHE_ROOT="/tmp/chaos_jit_cache"
fi
mkdir -p "${JIT_CACHE_ROOT}"

# Track probe events in JSONL, then compile into artifacts/preflight_model_probe.json at the end.
PROBE_EVENTS_FILE="${ARTIFACTS_DIR}/.probe_events.jsonl"
: > "${PROBE_EVENTS_FILE}"

record_probe_event() {
  python3 - "${PROBE_EVENTS_FILE}" "$@" <<'PYEOF'
import json, sys
from datetime import datetime, timezone
out_file, port, tier, engine, repo, status, detail = sys.argv[1:8]
rec = {
    "ts_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    "port": int(port),
    "tier": tier,
    "engine": engine,
    "repo": repo,
    "status": status,
    "detail": detail,
}
with open(out_file, "a", encoding="utf-8") as fh:
    fh.write(json.dumps(rec) + "\n")
PYEOF
}

# Detect CUDA graph / GPU OOM signatures in server log.
log_has_cuda_oom() {
  local log_file="$1"
  [[ -f "${log_file}" ]] && grep -Eiq "(CUDA out of memory|OutOfMemoryError|CUDAGraph.*out of memory|NVML_ERROR_MEMORY|out of memory.*capture)" "${log_file}"
}

# Patch mesh_runtime.yaml and mesh_runtime_default_shed.yaml if a port falls back to Tier 3 llama-server.
patch_mesh_yaml_for_generic() {
  local port="$1"
  local cfg_file
  for cfg_file in "${MESH_RUNTIME_YAML}" "${MESH_DEFAULT_SHED_YAML}"; do
    [[ -f "${cfg_file}" ]] || continue
    python3 - "${cfg_file}" "${port}" <<'PYEOF'
import re, sys
from pathlib import Path

cfg_path = Path(sys.argv[1])
port = sys.argv[2]
text = cfg_path.read_text(encoding="utf-8")

# Identify the pool containing http://127.0.0.1:<port> and update its engine and telemetry_adapter.
lines = text.splitlines(keepends=True)
pool_starts = [i for i, ln in enumerate(lines) if re.match(r"^\s*-\s+pool_id:", ln)]
pool_starts.append(len(lines))

patched = False
for idx in range(len(pool_starts) - 1):
    s, e = pool_starts[idx], pool_starts[idx + 1]
    block = "".join(lines[s:e])
    if f"http://127.0.0.1:{port}" in block:
        for k in range(s, e):
            if re.match(r"^\s+engine:\s*", lines[k]):
                lines[k] = re.sub(r"(^\s+engine:\s*).*$", r"\1generic", lines[k])
            elif re.match(r"^\s+telemetry_adapter:\s*", lines[k]):
                lines[k] = re.sub(r"(^\s+telemetry_adapter:\s*).*$", r"\1generic_prometheus", lines[k])
        patched = True
        break

if patched:
    cfg_path.write_text("".join(lines), encoding="utf-8")
    print(f"[INFO] Patched {cfg_path} port {port} -> engine=generic, telemetry_adapter=generic_prometheus")
PYEOF
  done
}

# Wait for /health 200 OK while failing fast if the launched PID/container dies.
wait_for_health() {
  local port="$1"
  local mode="$2"
  local pid_or_cname="$3"
  local log_file="$4"
  local timeout_sec="$5"
  local deadline=$(( $(date +%s) + timeout_sec ))

  while [[ "$(date +%s)" -lt "${deadline}" ]]; do
    local code
    code="$(curl -sS -o /dev/null -w "%{http_code}" --max-time 3 "http://127.0.0.1:${port}/health" 2>/dev/null || echo "000")"
    if [[ "${code}" == "200" ]]; then
      return 0
    fi

    if [[ "${mode}" == "host" ]]; then
      if ! kill -0 "${pid_or_cname}" 2>/dev/null; then
        echo "[WARN] Host PID ${pid_or_cname} for port ${port} exited before /health became 200." >&2
        return 2
      fi
    else
      local state
      state="$(docker inspect -f '{{.State.Running}}' "${pid_or_cname}" 2>/dev/null || echo "false")"
      if [[ "${state}" != "true" ]]; then
        echo "[WARN] Docker container ${pid_or_cname} for port ${port} stopped before /health became 200." >&2
        return 2
      fi
    fi

    sleep 3
  done

  echo "[WARN] Timed out after ${timeout_sec}s waiting for http://127.0.0.1:${port}/health" >&2
  return 1
}

# Live non-empty token smoke test against /v1/chat/completions.
run_smoke_test() {
  local port="$1"
  local served_model="$2"
  local out_file="${ARTIFACTS_DIR}/smoke_port_${port}.json"

  python3 - "${port}" "${served_model}" "${out_file}" <<'PYEOF'
import json
import sys
import urllib.request
from pathlib import Path

port, model, out_file = sys.argv[1], sys.argv[2], sys.argv[3]
url = f"http://127.0.0.1:{port}/v1/chat/completions"
payload = {
    "model": model,
    "messages": [{"role": "user", "content": "Reply with the single word READY."}],
    "max_tokens": 16,
    "temperature": 0.0,
    "stream": False,
}
req = urllib.request.Request(
    url,
    data=json.dumps(payload).encode("utf-8"),
    headers={"Content-Type": "application/json"},
    method="POST",
)
try:
    with urllib.request.urlopen(req, timeout=60) as resp:
        status = resp.status
        body = resp.read().decode("utf-8", errors="replace")
except Exception as exc:
    Path(out_file).write_text(json.dumps({"ok": False, "error": str(exc)}, indent=2) + "\n", encoding="utf-8")
    print(f"[ERROR] Smoke test HTTP failure on port {port}: {exc}", file=sys.stderr)
    sys.exit(1)

if status != 200:
    Path(out_file).write_text(json.dumps({"ok": False, "status": status, "body": body[:2000]}, indent=2) + "\n", encoding="utf-8")
    print(f"[ERROR] Smoke test non-200 ({status}) on port {port}", file=sys.stderr)
    sys.exit(1)

data = json.loads(body)
choices = data.get("choices") or []
msg = choices[0].get("message", {}) if choices else {}
content = (msg.get("content") or msg.get("reasoning_content") or "").strip()
ok = bool(content)
Path(out_file).write_text(json.dumps({
    "ok": ok,
    "status": status,
    "model": model,
    "reply_preview": content[:200],
    "usage": data.get("usage"),
}, indent=2) + "\n", encoding="utf-8")

if not ok:
    print(f"[ERROR] Smoke test returned empty token content on port {port}: {body[:500]}", file=sys.stderr)
    sys.exit(1)
print(content[:120].replace("\n", " "))
PYEOF
}

# Verify /metrics returns HTTP 200 and exposes required Prometheus series.
verify_metrics_endpoint() {
  local port="$1"
  local adapter="$2"
  local served_model="$3"
  local out_file="${ARTIFACTS_DIR}/metrics_probe_port_${port}.json"

  python3 - "${port}" "${adapter}" "${served_model}" "${out_file}" <<'PYEOF'
import json
import sys
import urllib.request
from pathlib import Path

port, adapter, model, out_file = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4]
url = f"http://127.0.0.1:{port}/metrics"
try:
    with urllib.request.urlopen(url, timeout=10) as resp:
        status = resp.status
        body = resp.read().decode("utf-8", errors="replace")
except Exception as exc:
    Path(out_file).write_text(json.dumps({"ok": False, "error": str(exc)}, indent=2) + "\n", encoding="utf-8")
    print(f"[ERROR] Metrics probe failed on port {port}: {exc}", file=sys.stderr)
    sys.exit(1)

if status != 200:
    Path(out_file).write_text(json.dumps({"ok": False, "status": status}, indent=2) + "\n", encoding="utf-8")
    sys.exit(1)

sample_lines = [ln for ln in body.splitlines() if ln and not ln.startswith("#")]

if adapter == "sglang_prometheus":
    has_running = any(ln.startswith(("sglang:num_running_reqs", "sglang_num_running_reqs")) for ln in sample_lines)
    has_queue = any(ln.startswith(("sglang:num_queue_reqs", "sglang_num_queue_reqs")) for ln in sample_lines)
    has_kv = any(ln.startswith(("sglang:token_usage", "sglang_token_usage")) for ln in sample_lines)
    has_model_label = any(f'model_name="{model}"' in ln for ln in sample_lines)
    ok = has_running and has_queue and has_kv
    result = {
        "ok": ok,
        "adapter": adapter,
        "status": status,
        "sample_lines": len(sample_lines),
        "has_running": has_running,
        "has_queue": has_queue,
        "has_kv_usage": has_kv,
        "has_expected_model_label": has_model_label,
    }
else:
    has_running = any(ln.startswith("llamacpp:requests_processing") for ln in sample_lines)
    has_waiting = any(ln.startswith("llamacpp:requests_deferred") for ln in sample_lines)
    has_kv = any(ln.startswith("llamacpp:kv_cache_usage_ratio") for ln in sample_lines)
    ok = has_running or has_waiting
    result = {
        "ok": ok,
        "adapter": adapter,
        "status": status,
        "sample_lines": len(sample_lines),
        "has_running": has_running,
        "has_waiting": has_waiting,
        "has_kv_usage": has_kv,
    }

Path(out_file).write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
if not ok:
    print(f"[ERROR] Required Prometheus series missing on port {port} ({adapter}): {result}", file=sys.stderr)
    sys.exit(1)
PYEOF
}

write_port_meta() {
  local port="$1"
  local model_id="$2"
  local tier="$3"
  local hf_repo="$4"
  local engine="$5"
  local adapter="$6"
  local mode="$7"
  local gpu_devices="$8"
  local tp_size="$9"
  local mem_frac="${10}"
  local pid="${11}"
  local container_name="${12}"
  local container_id="${13}"
  local log_path="${14}"
  local smoke_reply="${15}"
  local cmd_json="${16}"

  python3 - "${ARTIFACTS_DIR}/port_${port}.meta.json" \
    "${port}" "${model_id}" "${tier}" "${hf_repo}" "${engine}" "${adapter}" \
    "${mode}" "${gpu_devices}" "${tp_size}" "${mem_frac}" "${pid}" \
    "${container_name}" "${container_id}" "${log_path}" "${smoke_reply}" "${cmd_json}" <<'PYEOF'
import json, sys
from datetime import datetime, timezone
from pathlib import Path

(
    out_path, port, model_id, tier, hf_repo, engine, adapter,
    mode, gpu_devices, tp_size, mem_frac, pid,
    container_name, container_id, log_path, smoke_reply, cmd_json
) = sys.argv[1:]

payload = {
    "port": int(port),
    "model_id": model_id,
    "served_model_name": model_id,
    "tier": tier,
    "hf_repo": hf_repo,
    "engine": engine,
    "telemetry_adapter": adapter,
    "mode": mode,
    "gpu_devices": gpu_devices,
    "tp_size": int(tp_size),
    "mem_fraction_static": float(mem_frac) if mem_frac != "na" else None,
    "pid": int(pid) if pid.isdigit() else None,
    "container_name": container_name or None,
    "container_id": container_id or None,
    "log_path": log_path,
    "smoke_reply_preview": smoke_reply,
    "metrics_verified": True,
    "launch_cmd": json.loads(cmd_json),
    "started_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
}
Path(out_path).write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
PYEOF
}

# Launch a single SGLang attempt on a port and verify health + smoke + /metrics.
launch_sglang_attempt() {
  local port="$1"
  local served_model="$2"
  local tier="$3"
  local hf_repo="$4"
  local gpu_devices="$5"
  local tp_size="$6"
  local mem_frac="$7"
  local use_ple="$8"

  local log_file="${ARTIFACTS_DIR}/sglang_port_${port}_${tier}.log"
  local cname="chaos-sglang-${port}"
  stop_port "${port}"

  local sglang_args=(
    -m sglang.launch_server
    --model-path "${hf_repo}"
    --host 127.0.0.1
    --port "${port}"
    --tp-size "${tp_size}"
    --mem-fraction-static "${mem_frac}"
    --kv-cache-dtype fp8_e4m3
    --enable-metrics
    --served-model-name "${served_model}"
    --trust-remote-code
  )
  if [[ "${#CUDA_GRAPH_BS_FLAGS[@]}" -gt 0 ]]; then
    sglang_args+=("${CUDA_GRAPH_BS_FLAGS[@]}")
  fi
  if [[ "${use_ple}" == "yes" && "${#PLE_FLAGS[@]}" -gt 0 ]]; then
    sglang_args+=("${PLE_FLAGS[@]}")
  fi

  local pid="" cid="" launch_cmd_json="[]"
  echo "[INFO] Launching port ${port} (${served_model}, ${tier}) repo=${hf_repo} GPUs=${gpu_devices} TP=${tp_size} mem=${mem_frac} mode=${RUNTIME_MODE}"

  if [[ "${RUNTIME_MODE}" == "host" ]]; then
    launch_cmd_json="$(python3 -c 'import json,sys; print(json.dumps(sys.argv[1:]))' "${SGLANG_PYTHON}" "${sglang_args[@]}")"
    if command -v setsid >/dev/null 2>&1; then
      CUDA_VISIBLE_DEVICES="${gpu_devices}" \
      HF_HOME="${HF_HOME}" \
      HF_TOKEN="${HF_TOKEN}" \
      PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True" \
        setsid "${SGLANG_PYTHON}" "${sglang_args[@]}" > "${log_file}" 2>&1 < /dev/null &
    else
      CUDA_VISIBLE_DEVICES="${gpu_devices}" \
      HF_HOME="${HF_HOME}" \
      HF_TOKEN="${HF_TOKEN}" \
      PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True" \
        nohup "${SGLANG_PYTHON}" "${sglang_args[@]}" > "${log_file}" 2>&1 < /dev/null &
    fi
    pid="$!"
    cname=""
    cid=""
    if ! wait_for_health "${port}" "host" "${pid}" "${log_file}" "${HEALTH_TIMEOUT_SEC}"; then
      local tail_err
      tail_err="$(tail -n 20 "${log_file}" 2>/dev/null | tr '\n' ' ' | cut -c1-400 || true)"
      record_probe_event "${port}" "${tier}" "sglang" "${hf_repo}" "failed_health" "${tail_err}"
      stop_port "${port}"
      return 1
    fi
  else
    local port_jit="${JIT_CACHE_ROOT}/port_${port}"
    mkdir -p "${port_jit}/flashinfer" "${port_jit}/triton" "${port_jit}/deepgemm" "${port_jit}/cuda"
    local docker_cmd=(
      docker run -d
      --name "${cname}"
      --gpus all
      --network host
      --ipc host
      --shm-size 64g
      -v "${HF_HOME}:/root/.cache/huggingface"
      -v "${port_jit}:/root/.cache/jit"
      -e "CUDA_VISIBLE_DEVICES=${gpu_devices}"
      -e "HF_HOME=/root/.cache/huggingface"
      -e "FLASHINFER_WORKSPACE_BASE=/root/.cache/jit/flashinfer"
      -e "TRITON_CACHE_DIR=/root/.cache/jit/triton"
      -e "DG_JIT_CACHE_DIR=/root/.cache/jit/deepgemm"
      -e "CUDA_CACHE_PATH=/root/.cache/jit/cuda"
      -e "PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True"
    )
    if [[ -n "${HF_TOKEN}" ]]; then
      docker_cmd+=(-e "HF_TOKEN=${HF_TOKEN}")
    fi
    docker_cmd+=(--entrypoint python3 "${SGLANG_IMAGE}" "${sglang_args[@]}")
    launch_cmd_json="$(python3 -c 'import json,sys; print(json.dumps(sys.argv[1:]))' "${docker_cmd[@]}")"

    cid="$("${docker_cmd[@]}")"
    # Stream docker logs into log_file in background.
    docker logs -f "${cname}" > "${log_file}" 2>&1 &
    local log_pid="$!"
    if ! wait_for_health "${port}" "docker" "${cname}" "${log_file}" "${HEALTH_TIMEOUT_SEC}"; then
      kill "${log_pid}" 2>/dev/null || true
      local tail_err
      tail_err="$(tail -n 20 "${log_file}" 2>/dev/null | tr '\n' ' ' | cut -c1-400 || true)"
      record_probe_event "${port}" "${tier}" "sglang" "${hf_repo}" "failed_health" "${tail_err}"
      stop_port "${port}"
      return 1
    fi
    pid="$(docker inspect -f '{{.State.Pid}}' "${cname}" 2>/dev/null || echo "")"
  fi

  local smoke_reply
  if ! smoke_reply="$(run_smoke_test "${port}" "${served_model}")"; then
    record_probe_event "${port}" "${tier}" "sglang" "${hf_repo}" "failed_smoke" "empty or non-200 chat completion"
    stop_port "${port}"
    return 1
  fi

  if ! verify_metrics_endpoint "${port}" "sglang_prometheus" "${served_model}"; then
    record_probe_event "${port}" "${tier}" "sglang" "${hf_repo}" "failed_metrics" "missing required sglang prometheus series"
    stop_port "${port}"
    return 1
  fi

  write_port_meta \
    "${port}" "${served_model}" "${tier}" "${hf_repo}" "sglang" "sglang_prometheus" \
    "${RUNTIME_MODE}" "${gpu_devices}" "${tp_size}" "${mem_frac}" "${pid}" \
    "${cname}" "${cid}" "${log_file}" "${smoke_reply}" "${launch_cmd_json}"

  record_probe_event "${port}" "${tier}" "sglang" "${hf_repo}" "ready" "smoke=${smoke_reply}"
  echo "[OK] Port ${port} (${served_model}) ready via SGLang ${tier}: ${hf_repo} (pid=${pid:-docker})"
  return 0
}

# Tier 3 fallback: optimized llama-server on /dev/shm with GGUF + generic_prometheus.
launch_llama_tier3_fallback() {
  local port="$1"
  local served_model="$2"
  local gpu_devices="$3"
  local gguf_repo="$4"
  local gguf_pattern="$5"
  local extra_pattern="${6:-}"

  local gguf_dir="/dev/shm/gguf_cache/${served_model}"
  mkdir -p "${gguf_dir}"
  local log_file="${ARTIFACTS_DIR}/llama_port_${port}_tier3.log"
  local cname="chaos-sglang-${port}"
  stop_port "${port}"

  echo "[INFO] Port ${port}: attempting Tier 3 llama-server fallback (${gguf_repo} pattern=${gguf_pattern}) in ${gguf_dir}"

  local model_file
  model_file="$(python3 - "${gguf_repo}" "${gguf_pattern}" "${extra_pattern}" "${gguf_dir}" <<'PYEOF'
import fnmatch, os, sys
from pathlib import Path

repo, pattern, extra_pat, dest_dir = sys.argv[1:5]
dest = Path(dest_dir)

def find_local(pat: str):
    for p in sorted(dest.rglob("*.gguf")):
        if pat.lower() in p.name.lower():
            return str(p)
    return None

found = find_local(pattern)
if found:
    print(found)
    sys.exit(0)

try:
    from huggingface_hub import HfApi, hf_hub_download
except ImportError as exc:
    print(f"[ERROR] huggingface_hub not installed for Tier 3 GGUF download: {exc}", file=sys.stderr)
    sys.exit(1)

api = HfApi(token=os.environ.get("HF_TOKEN") or None)
files = api.list_repo_files(repo)
matches = [f for f in files if f.lower().endswith(".gguf") and pattern.lower() in f.lower()]
if not matches:
    print(f"[ERROR] No GGUF matching {pattern!r} in {repo}", file=sys.stderr)
    sys.exit(1)

# Download primary quant shards (sorted) and optional extra ngram file.
primary_paths = []
for f in sorted(matches):
    p = hf_hub_download(repo_id=repo, filename=f, local_dir=str(dest), token=os.environ.get("HF_TOKEN") or None)
    primary_paths.append(p)

if extra_pat:
    extra_matches = [f for f in files if f.lower().endswith(".gguf") and extra_pat.lower() in f.lower()]
    for f in sorted(extra_matches):
        hf_hub_download(repo_id=repo, filename=f, local_dir=str(dest), token=os.environ.get("HF_TOKEN") or None)

print(primary_paths[0])
PYEOF
  )" || {
    record_probe_event "${port}" "tier3_llamacpp" "generic" "${gguf_repo}" "failed_download" "unable to download GGUF ${gguf_pattern}"
    return 1
  }

  local llama_args=(
    --model "${model_file}"
    --alias "${served_model}"
    --host 127.0.0.1
    --port "${port}"
    --metrics
    -ngl 999
    -c 32768
    --parallel 8
    --flash-attn on
  )

  local mode_used="host" pid="" cid="" launch_cmd_json="[]"
  if command -v "${LLAMA_SERVER_BIN}" >/dev/null 2>&1; then
    mode_used="host"
    launch_cmd_json="$(python3 -c 'import json,sys; print(json.dumps(sys.argv[1:]))' "${LLAMA_SERVER_BIN}" "${llama_args[@]}")"
    if command -v setsid >/dev/null 2>&1; then
      CUDA_VISIBLE_DEVICES="${gpu_devices}" setsid "${LLAMA_SERVER_BIN}" "${llama_args[@]}" > "${log_file}" 2>&1 < /dev/null &
    else
      CUDA_VISIBLE_DEVICES="${gpu_devices}" nohup "${LLAMA_SERVER_BIN}" "${llama_args[@]}" > "${log_file}" 2>&1 < /dev/null &
    fi
    pid="$!"
    cname=""
    cid=""
    if ! wait_for_health "${port}" "host" "${pid}" "${log_file}" "${HEALTH_TIMEOUT_SEC}"; then
      record_probe_event "${port}" "tier3_llamacpp" "generic" "${gguf_repo}" "failed_health" "llama-server failed health"
      stop_port "${port}"
      return 1
    fi
  elif command -v docker >/dev/null 2>&1 && docker info >/dev/null 2>&1; then
    mode_used="docker"
    local docker_cmd=(
      docker run -d
      --name "${cname}"
      --gpus all
      --network host
      --ipc host
      --shm-size 64g
      -v "/dev/shm/gguf_cache:/dev/shm/gguf_cache"
      -e "CUDA_VISIBLE_DEVICES=${gpu_devices}"
      "${LLAMA_IMAGE}"
      "${llama_args[@]}"
    )
    launch_cmd_json="$(python3 -c 'import json,sys; print(json.dumps(sys.argv[1:]))' "${docker_cmd[@]}")"
    cid="$("${docker_cmd[@]}")"
    docker logs -f "${cname}" > "${log_file}" 2>&1 &
    if ! wait_for_health "${port}" "docker" "${cname}" "${log_file}" "${HEALTH_TIMEOUT_SEC}"; then
      record_probe_event "${port}" "tier3_llamacpp" "generic" "${gguf_repo}" "failed_health" "docker llama-server failed health"
      stop_port "${port}"
      return 1
    fi
    pid="$(docker inspect -f '{{.State.Pid}}' "${cname}" 2>/dev/null || echo "")"
  else
    record_probe_event "${port}" "tier3_llamacpp" "generic" "${gguf_repo}" "failed_missing_binary" "llama-server binary and docker unavailable"
    return 1
  fi

  local smoke_reply
  if ! smoke_reply="$(run_smoke_test "${port}" "${served_model}")"; then
    record_probe_event "${port}" "tier3_llamacpp" "generic" "${gguf_repo}" "failed_smoke" "llama-server smoke failed"
    stop_port "${port}"
    return 1
  fi

  if ! verify_metrics_endpoint "${port}" "generic_prometheus" "${served_model}"; then
    record_probe_event "${port}" "tier3_llamacpp" "generic" "${gguf_repo}" "failed_metrics" "llama-server metrics missing"
    stop_port "${port}"
    return 1
  fi

  patch_mesh_yaml_for_generic "${port}"
  write_port_meta \
    "${port}" "${served_model}" "tier3_llamacpp" "${gguf_repo}" "generic" "generic_prometheus" \
    "${mode_used}" "${gpu_devices}" "1" "na" "${pid}" \
    "${cname}" "${cid}" "${log_file}" "${smoke_reply}" "${launch_cmd_json}"
  record_probe_event "${port}" "tier3_llamacpp" "generic" "${gguf_repo}" "ready" "smoke=${smoke_reply}"
  echo "[OK] Port ${port} (${served_model}) ready via Tier 3 llama-server: ${gguf_repo}"
  return 0
}

# Launch all 3 models at a given static VRAM fraction for port 30001 (0.54 default, 0.52 step-down).
launch_full_stack_for_budget() {
  local mem_30001="$1"
  local mem_30002="$2"
  local mem_30003="$3"

  # 1. Port 30001: NemoChonk-Nano 95B FP8-E4M3 (TP=2 on GPUs 0,1)
  if ! launch_sglang_attempt \
    30001 "nemochonk-95b" "tier1_fp8" \
    "mistralai/NemoChonk-Nano-95B-A7B-Preview" \
    "0,1" 2 "${mem_30001}" "no"; then
    if log_has_cuda_oom "${ARTIFACTS_DIR}/sglang_port_30001_tier1_fp8.log"; then
      return 42
    fi
    return 1
  fi

  # 2. Port 30002: Qwen4-35B-A3B (TP=1 on GPU 0) with 3-tier ladder
  if ! launch_sglang_attempt \
    30002 "qwen4-35b" "tier1_nvfp4" \
    "RadixArk/Qwen4-35B-A3B-NVFP4" \
    "0" 1 "${mem_30002}" "yes"; then
    if log_has_cuda_oom "${ARTIFACTS_DIR}/sglang_port_30002_tier1_nvfp4.log"; then
      return 42
    fi
    echo "[WARN] Port 30002 Tier 1 (RadixArk/Qwen4-35B-A3B-NVFP4) failed; trying Tier 2 (Tech2wild/Qwen4-35B-A3B-W4A16-FP8PLE)..."
    if ! launch_sglang_attempt \
      30002 "qwen4-35b" "tier2_w4a16_fp8ple" \
      "Tech2wild/Qwen4-35B-A3B-W4A16-FP8PLE" \
      "0" 1 "${mem_30002}" "yes"; then
      if log_has_cuda_oom "${ARTIFACTS_DIR}/sglang_port_30002_tier2_w4a16_fp8ple.log"; then
        return 42
      fi
      echo "[WARN] Port 30002 Tier 2 failed; falling back to Tier 3 llama-server on /dev/shm..."
      if ! launch_llama_tier3_fallback \
        30002 "qwen4-35b" "0" \
        "ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF" "Q3_K" "ngram-Q8_0"; then
        return 1
      fi
    fi
  fi

  # 3. Port 30003: Muse-Glimmer-1.5 30B (TP=1 on GPU 1) with 3-tier ladder
  if ! launch_sglang_attempt \
    30003 "muse-glimmer-30b" "tier1_nvfp4" \
    "meta-models/Muse-Glimmer-1.5-30B-NVFP4" \
    "1" 1 "${mem_30003}" "no"; then
    if log_has_cuda_oom "${ARTIFACTS_DIR}/sglang_port_30003_tier1_nvfp4.log"; then
      return 42
    fi
    local tier2_ok="no"
    local repo
    for repo in \
      "diyarcelik/Muse-Glimmer-1.5-30B-GPTQ-Int4" \
      "stelterlab/Muse-Glimmer-1.5-30B-W4A16-AWQ" \
      "meta-models/Muse-Glimmer-1.5-30B-INT4"; do
      echo "[WARN] Port 30003 trying Tier 2 candidate: ${repo}"
      if launch_sglang_attempt 30003 "muse-glimmer-30b" "tier2_int4" "${repo}" "1" 1 "${mem_30003}" "no"; then
        tier2_ok="yes"
        break
      fi
      if log_has_cuda_oom "${ARTIFACTS_DIR}/sglang_port_30003_tier2_int4.log"; then
        return 42
      fi
    done
    if [[ "${tier2_ok}" != "yes" ]]; then
      echo "[WARN] Port 30003 all SGLang 4-bit tiers failed; falling back to Tier 3 llama-server on /dev/shm..."
      if ! launch_llama_tier3_fallback \
        30003 "muse-glimmer-30b" "1" \
        "ISTA-DASLab/Muse-Glimmer-1.5-30B-GSQ-RCO-GGUF" "IQ3_XXS" ""; then
        return 1
      fi
    fi
  fi

  return 0
}

# ---------------------------------------------------------------------------
# Step 3: Launch with 0.92 static VRAM budget (0.54/0.38/0.38), auto step-down to 0.90 (0.52/0.38/0.38)
# ---------------------------------------------------------------------------
VRAM_STEPDOWN_TRIGGERED="false"
ACTIVE_BUDGET_LABEL="0.92 (0.54 / 0.38 / 0.38)"

set +e
launch_full_stack_for_budget "0.54" "0.38" "0.38"
LAUNCH_RC=$?
set -e

if [[ "${LAUNCH_RC}" -eq 42 ]]; then
  echo "[WARN] CUDA graph / VRAM OOM detected at 0.92 budget (0.54/0.38/0.38). Stepping down to 0.90 (0.52/0.38/0.38)..."
  VRAM_STEPDOWN_TRIGGERED="true"
  ACTIVE_BUDGET_LABEL="0.90 (0.52 / 0.38 / 0.38)"
  stop_all_ports
  sleep 3
  launch_full_stack_for_budget "0.52" "0.38" "0.38"
elif [[ "${LAUNCH_RC}" -ne 0 ]]; then
  echo "[ERROR] Failed to bring up all 3 model endpoints (rc=${LAUNCH_RC}). Inspect logs in ${ARTIFACTS_DIR}." >&2
  exit "${LAUNCH_RC}"
fi

# ---------------------------------------------------------------------------
# Step 4: Emit executable Port 30003 Chaos Control Scripts (Phase 4A kill -9, Phase 4B SIGSTOP/SIGCONT)
# ---------------------------------------------------------------------------
generate_port_30003_control_scripts() {
  local meta_file="${ARTIFACTS_DIR}/port_30003.meta.json"
  local kill_sh="${ARTIFACTS_DIR}/kill_port_30003.sh"
  local freeze_sh="${ARTIFACTS_DIR}/freeze_port_30003.sh"
  local unfreeze_sh="${ARTIFACTS_DIR}/unfreeze_port_30003.sh"
  local restart_sh="${ARTIFACTS_DIR}/restart_port_30003.sh"

  cat > "${kill_sh}" <<EOF
#!/usr/bin/env bash
# Auto-generated Phase 4A hard-kill (SIGKILL) helper for Port 30003.
set -euo pipefail
META_FILE="${meta_file}"
MODE="\$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1])).get("mode",""))' "\${META_FILE}")"
PID="\$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1])).get("pid") or "")' "\${META_FILE}")"
CNAME="\$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1])).get("container_name") or "")' "\${META_FILE}")"

if [[ "\${MODE}" == "docker" && -n "\${CNAME}" ]]; then
  echo "[CHAOS-4A] Hard-killing Docker container \${CNAME} with SIGKILL at \$(date -u +%Y-%m-%dT%H:%M:%SZ)"
  docker unpause "\${CNAME}" >/dev/null 2>&1 || true
  docker kill --signal=SIGKILL "\${CNAME}"
  exit 0
fi

if [[ -n "\${PID}" && "\${PID}" =~ ^[0-9]+$ ]]; then
  echo "[CHAOS-4A] Hard-killing host process tree root PID=\${PID} with SIGKILL at \$(date -u +%Y-%m-%dT%H:%M:%SZ)"
  collect_descendants() {
    local p="\$1"
    echo "\${p}"
    local child
    for child in \$(pgrep -P "\${p}" 2>/dev/null || true); do
      collect_descendants "\${child}"
    done
  }
  PIDS="\$(collect_descendants "\${PID}" | sort -u)"
  for target in \${PIDS}; do
    kill -9 "\${target}" 2>/dev/null || true
  done
  kill -9 -- "-\${PID}" 2>/dev/null || true
  exit 0
fi

echo "[ERROR] No valid PID or container_name found in \${META_FILE}" >&2
exit 1
EOF

  cat > "${freeze_sh}" <<EOF
#!/usr/bin/env bash
# Auto-generated Phase 4B zombie-stall freeze (SIGSTOP / docker pause) helper for Port 30003.
set -euo pipefail
META_FILE="${meta_file}"
FROZEN_STATE="${ARTIFACTS_DIR}/port_30003.frozen_state"
MODE="\$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1])).get("mode",""))' "\${META_FILE}")"
PID="\$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1])).get("pid") or "")' "\${META_FILE}")"
CNAME="\$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1])).get("container_name") or "")' "\${META_FILE}")"

if [[ "\${MODE}" == "docker" && -n "\${CNAME}" ]]; then
  echo "[CHAOS-4B] Freezing Docker container \${CNAME} at \$(date -u +%Y-%m-%dT%H:%M:%SZ)"
  if docker pause "\${CNAME}" >/dev/null 2>&1; then
    echo "docker_pause:\${CNAME}" > "\${FROZEN_STATE}"
    exit 0
  fi
  # Fallback when cgroup freezer is unavailable: SIGSTOP all host-visible PIDs in container.
  CPIDS="\$(docker top "\${CNAME}" -eo pid | tail -n +2 | tr -d ' ' | grep -E '^[0-9]+$' || true)"
  if [[ -n "\${CPIDS}" ]]; then
    for target in \${CPIDS}; do
      kill -STOP "\${target}" 2>/dev/null || true
    done
    printf 'sigstop:%s\n' "\$(echo "\${CPIDS}" | tr '\n' ' ')" > "\${FROZEN_STATE}"
    exit 0
  fi
  echo "[ERROR] Unable to freeze container \${CNAME}" >&2
  exit 1
fi

if [[ -n "\${PID}" && "\${PID}" =~ ^[0-9]+$ ]]; then
  echo "[CHAOS-4B] Freezing host process tree root PID=\${PID} via SIGSTOP at \$(date -u +%Y-%m-%dT%H:%M:%SZ)"
  collect_descendants() {
    local p="\$1"
    echo "\${p}"
    local child
    for child in \$(pgrep -P "\${p}" 2>/dev/null || true); do
      collect_descendants "\${child}"
    done
  }
  PIDS="\$(collect_descendants "\${PID}" | sort -u)"
  for target in \${PIDS}; do
    kill -STOP "\${target}" 2>/dev/null || true
  done
  printf 'sigstop:%s\n' "\$(echo "\${PIDS}" | tr '\n' ' ')" > "\${FROZEN_STATE}"
  exit 0
fi

echo "[ERROR] No valid PID or container_name found in \${META_FILE}" >&2
exit 1
EOF

  cat > "${unfreeze_sh}" <<EOF
#!/usr/bin/env bash
# Auto-generated Phase 4B unfreeze (SIGCONT / docker unpause) helper for Port 30003.
set -euo pipefail
META_FILE="${meta_file}"
FROZEN_STATE="${ARTIFACTS_DIR}/port_30003.frozen_state"
MODE="\$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1])).get("mode",""))' "\${META_FILE}")"
PID="\$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1])).get("pid") or "")' "\${META_FILE}")"
CNAME="\$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1])).get("container_name") or "")' "\${META_FILE}")"

if [[ -f "\${FROZEN_STATE}" ]]; then
  STATE_LINE="\$(cat "\${FROZEN_STATE}")"
  if [[ "\${STATE_LINE}" == docker_pause:* ]]; then
    TARGET_C="\${STATE_LINE#docker_pause:}"
    echo "[CHAOS-4B] Unpausing Docker container \${TARGET_C} at \$(date -u +%Y-%m-%dT%H:%M:%SZ)"
    docker unpause "\${TARGET_C}"
  elif [[ "\${STATE_LINE}" == sigstop:* ]]; then
    TARGET_PIDS="\${STATE_LINE#sigstop:}"
    echo "[CHAOS-4B] Sending SIGCONT to PIDs: \${TARGET_PIDS} at \$(date -u +%Y-%m-%dT%H:%M:%SZ)"
    for target in \${TARGET_PIDS}; do
      kill -CONT "\${target}" 2>/dev/null || true
    done
  fi
  rm -f "\${FROZEN_STATE}"
elif [[ "\${MODE}" == "docker" && -n "\${CNAME}" ]]; then
  docker unpause "\${CNAME}" >/dev/null 2>&1 || true
elif [[ -n "\${PID}" && "\${PID}" =~ ^[0-9]+$ ]]; then
  kill -CONT -- "-\${PID}" 2>/dev/null || kill -CONT "\${PID}" 2>/dev/null || true
fi

# Verify /health returns 200 within 15 seconds.
for _ in \$(seq 1 30); do
  CODE="\$(curl -sS -o /dev/null -w "%{http_code}" --max-time 2 "http://127.0.0.1:30003/health" 2>/dev/null || echo "000")"
  if [[ "\${CODE}" == "200" ]]; then
    echo "[OK] Port 30003 /health recovered (HTTP 200) at \$(date -u +%Y-%m-%dT%H:%M:%SZ)"
    exit 0
  fi
  sleep 0.5
done
echo "[WARN] Port 30003 /health did not return 200 within 15s after unfreeze." >&2
exit 1
EOF

  cat > "${restart_sh}" <<EOF
#!/usr/bin/env bash
# Auto-generated deterministic restart helper for Port 30003 using verified preflight command.
set -euo pipefail
META_FILE="${meta_file}"
HEALTH_TIMEOUT_SEC="\${HEALTH_TIMEOUT_SEC:-${HEALTH_TIMEOUT_SEC}}"
HF_HOME="${HF_HOME}"
export HF_HOME

python3 - "\${META_FILE}" "\${HEALTH_TIMEOUT_SEC}" <<'PYEOF'
import json
import os
import subprocess
import sys
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

meta_path = Path(sys.argv[1])
timeout_sec = int(sys.argv[2])
meta = json.loads(meta_path.read_text(encoding="utf-8"))
mode = meta["mode"]
cname = meta.get("container_name")
cmd = meta["launch_cmd"]
log_path = meta["log_path"]
gpu_devices = meta["gpu_devices"]

if mode == "docker" and cname:
    subprocess.run(["docker", "unpause", cname], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    subprocess.run(["docker", "rm", "-f", cname], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    cid = subprocess.check_output(cmd, text=True).strip()
    with open(log_path, "ab") as lf:
        subprocess.Popen(["docker", "logs", "-f", cname], stdout=lf, stderr=subprocess.STDOUT, start_new_session=True)
    pid_str = subprocess.check_output(["docker", "inspect", "-f", "{{.State.Pid}}", cname], text=True).strip()
    meta["container_id"] = cid
    meta["pid"] = int(pid_str) if pid_str.isdigit() else None
else:
    old_pid = meta.get("pid")
    if old_pid:
        for sig in ("-CONT", "-KILL"):
            subprocess.run(["kill", sig, str(old_pid)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = str(gpu_devices)
    env["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
    with open(log_path, "ab") as lf:
        proc = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT, env=env, start_new_session=True)
    meta["pid"] = proc.pid

deadline = time.time() + timeout_sec
healthy = False
while time.time() < deadline:
    try:
        with urllib.request.urlopen("http://127.0.0.1:30003/health", timeout=3) as resp:
            if resp.status == 200:
                healthy = True
                break
    except Exception:
        pass
    time.sleep(2)

if not healthy:
    print("[ERROR] Port 30003 did not become healthy within timeout after restart.", file=sys.stderr)
    sys.exit(1)

meta["restarted_at_utc"] = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
meta_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
print(f"[OK] Port 30003 restarted and healthy (mode={mode}, pid={meta.get('pid')})")
PYEOF
EOF

  chmod +x "${kill_sh}" "${freeze_sh}" "${unfreeze_sh}" "${restart_sh}"
  echo "[OK] Generated executable Port 30003 chaos controls:"
  echo "  - ${kill_sh}"
  echo "  - ${freeze_sh}"
  echo "  - ${unfreeze_sh}"
  echo "  - ${restart_sh}"
}

generate_port_30003_control_scripts

# ---------------------------------------------------------------------------
# Step 5: Write consolidated preflight_model_probe.json
# ---------------------------------------------------------------------------
PROBE_SUMMARY="${ARTIFACTS_DIR}/preflight_model_probe.json"
python3 - "${PROBE_SUMMARY}" "${ARTIFACTS_DIR}" "${PROBE_EVENTS_FILE}" \
  "${HF_HOME}" "${HF_FREE_GIB}" "${RUNTIME_MODE}" "${SGLANG_IMAGE}" \
  "${ACTIVE_BUDGET_LABEL}" "${VRAM_STEPDOWN_TRIGGERED}" "${PLE_FLAGS[*]:-}" <<'PYEOF'
import json, sys
from datetime import datetime, timezone
from pathlib import Path

(
    out_path, artifacts_dir, events_path,
    hf_home, hf_free_gib, runtime_mode, sglang_image,
    budget_label, stepdown_str, ple_flags_str
) = sys.argv[1:]

adir = Path(artifacts_dir)
events = []
if Path(events_path).exists():
    for ln in Path(events_path).read_text(encoding="utf-8").splitlines():
        if ln.strip():
            events.append(json.loads(ln))

ports = {}
for p in (30001, 30002, 30003):
    mp = adir / f"port_{p}.meta.json"
    ports[str(p)] = json.loads(mp.read_text(encoding="utf-8")) if mp.exists() else None

summary = {
    "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    "hf_home": hf_home,
    "hf_home_free_gib": float(hf_free_gib),
    "runtime_mode": runtime_mode,
    "sglang_image": sglang_image if runtime_mode == "docker" else None,
    "active_vram_budget": budget_label,
    "vram_stepdown_triggered": (stepdown_str == "true"),
    "verified_ple_flags": ple_flags_str.split() if ple_flags_str.strip() else [],
    "all_ports_ready": all(ports[str(p)] is not None for p in (30001, 30002, 30003)),
    "ports": ports,
    "probe_events": events,
    "port_30003_controls": {
        "kill": str(adir / "kill_port_30003.sh"),
        "freeze": str(adir / "freeze_port_30003.sh"),
        "unfreeze": str(adir / "unfreeze_port_30003.sh"),
        "restart": str(adir / "restart_port_30003.sh"),
    },
}
Path(out_path).write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
print(json.dumps({
    "all_ports_ready": summary["all_ports_ready"],
    "active_vram_budget": summary["active_vram_budget"],
    "vram_stepdown_triggered": summary["vram_stepdown_triggered"],
    "probe_summary": out_path,
}, indent=2))
PYEOF

rm -f "${PROBE_EVENTS_FILE}"
echo "[OK] Phase 1 complete. Full probe summary at ${PROBE_SUMMARY}"
