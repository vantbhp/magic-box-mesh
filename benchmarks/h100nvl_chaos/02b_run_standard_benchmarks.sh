#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Standard serving (Phase 1B: sglang.bench_serving GSP + ShareGPT) and Tier-2
# quality evaluation (lm-eval: ifeval, humaneval_plus/humaneval, gpqa_diamond)
# routed strictly through magic-box-mesh (/v1/chat/completions).

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

MODE="all"
QUALITY_TIER="full"
BASE_URL="http://127.0.0.1:8080"
ARTIFACTS_DIR="./artifacts"
SGLANG_IMAGE_OVERRIDE=""
CACHE_DIR=""

usage() {
  cat <<'EOF'
Usage: 02b_run_standard_benchmarks.sh [options]

Options:
  --mode serving|quality|all        Benchmark mode to execute (default: all)
  --quality-tier none|lite|full     Tier-2 lm-eval quality suite (default: full)
  --base-url URL                    Mesh data plane URL (default: http://127.0.0.1:8080)
  --artifacts-dir DIR               Artifacts output directory (default: ./artifacts)
  --sglang-image IMAGE              Optional SGLang Docker image override for bench_serving
  --cache-dir DIR                   Optional cache directory for ShareGPT dataset
  -h, --help                        Show this help message
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --mode)
      MODE="${2:?missing value for --mode}"
      shift 2
      ;;
    --quality-tier)
      QUALITY_TIER="${2:?missing value for --quality-tier}"
      shift 2
      ;;
    --base-url)
      BASE_URL="${2:?missing value for --base-url}"
      shift 2
      ;;
    --artifacts-dir)
      ARTIFACTS_DIR="${2:?missing value for --artifacts-dir}"
      shift 2
      ;;
    --sglang-image)
      SGLANG_IMAGE_OVERRIDE="${2:?missing value for --sglang-image}"
      shift 2
      ;;
    --cache-dir)
      CACHE_DIR="${2:?missing value for --cache-dir}"
      shift 2
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "[02b] ERROR: Unknown argument: $1" >&2
      usage >&2
      exit 2
      ;;
  esac
done

case "$MODE" in
  serving|quality|all) ;;
  *)
    echo "[02b] ERROR: Invalid --mode '${MODE}' (expected serving|quality|all)" >&2
    exit 2
    ;;
esac

case "$QUALITY_TIER" in
  none|lite|full) ;;
  *)
    echo "[02b] ERROR: Invalid --quality-tier '${QUALITY_TIER}' (expected none|lite|full)" >&2
    exit 2
    ;;
esac

BASE_URL="${BASE_URL%/}"
mkdir -p "$ARTIFACTS_DIR"
ABS_ARTIFACTS="$(cd "$ARTIFACTS_DIR" && pwd)"
BENCH_CACHE_DIR="${CACHE_DIR:-${ABS_ARTIFACTS}/.bench_cache}"
mkdir -p "$BENCH_CACHE_DIR"

SERVING_MODELS=("nemochonk-95b" "qwen4-35b")
QUALITY_MODELS=("nemochonk-95b" "qwen4-35b" "muse-glimmer-30b")

log_info() {
  printf '[%s] [02b] %s\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$*"
}

log_event() {
  local phase="$1"
  local event="$2"
  local detail_json="${3:-{}}"
  python3 - "$ABS_ARTIFACTS/events.jsonl" "$phase" "$event" "$detail_json" <<'PY'
import json, sys, time
from datetime import datetime, timezone

path, phase, event, detail_raw = sys.argv[1:5]
ts_ms = int(time.time() * 1000)
ts_utc = datetime.fromtimestamp(ts_ms / 1000.0, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3] + "Z"
try:
    detail = json.loads(detail_raw)
except Exception:
    detail = {"raw": detail_raw}
rec = {"ts_ms": ts_ms, "ts_utc": ts_utc, "phase": phase, "event": event, "detail": detail}
with open(path, "a", encoding="utf-8") as fp:
    fp.write(json.dumps(rec, ensure_ascii=True, separators=(",", ":")) + "\n")
PY
}

# Parse host and port from BASE_URL for fallback CLI flags if --base-url is not present.
parse_url_host_port() {
  python3 - "$BASE_URL" <<'PY'
import sys, urllib.parse
u = urllib.parse.urlparse(sys.argv[1])
host = u.hostname or "127.0.0.1"
port = u.port or (443 if u.scheme == "https" else 80)
print(f"{host} {port}")
PY
}

# Resolve real HuggingFace/local tokenizer path for logical mesh model IDs so
# sglang.bench_serving can tokenize prompts locally while sending logical model IDs to mesh.
resolve_tokenizer_for_model() {
  local model="$1"
  local direct_port=""
  case "$model" in
    nemochonk-95b)
      if [[ -n "${NEMOCHONK_TOKENIZER:-}" ]]; then
        printf '%s' "$NEMOCHONK_TOKENIZER"
        return 0
      fi
      direct_port="30001"
      ;;
    qwen4-35b)
      if [[ -n "${QWEN4_TOKENIZER:-}" ]]; then
        printf '%s' "$QWEN4_TOKENIZER"
        return 0
      fi
      direct_port="30002"
      ;;
    muse-glimmer-30b)
      if [[ -n "${MUSE_TOKENIZER:-}" ]]; then
        printf '%s' "$MUSE_TOKENIZER"
        return 0
      fi
      direct_port="30003"
      ;;
  esac

  python3 - "$model" "$direct_port" "$ABS_ARTIFACTS" "$SCRIPT_DIR" <<'PY'
import json, re, sys, urllib.request
from pathlib import Path

model, port, artifacts_dir, script_dir = sys.argv[1:5]

# 1. Query live SGLang /get_model_info for exact tokenizer_path / model_path.
if port:
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/get_model_info", timeout=3) as resp:
            info = json.loads(resp.read().decode("utf-8", errors="replace"))
            if isinstance(info, dict):
                tok = info.get("tokenizer_path") or info.get("model_path")
                if isinstance(tok, str) and tok.strip():
                    print(tok.strip())
                    sys.exit(0)
    except Exception:
        pass

# 2. Check preflight_model_probe.json if written by setup scripts.
probe_path = Path(artifacts_dir) / "preflight_model_probe.json"
if probe_path.is_file():
    try:
        data = json.loads(probe_path.read_text(encoding="utf-8"))
        # Support Worker 1 schema: {"ports": {"30001": {"hf_repo": ..., "tokenizer_path": ...}}}
        if isinstance(data, dict) and isinstance(data.get("ports"), dict) and port and isinstance(data["ports"].get(port), dict):
            p_ent = data["ports"][port]
            for k in ("tokenizer_path", "hf_repo", "resolved_repo", "model_path", "upstream_model_id"):
                val = p_ent.get(k)
                if isinstance(val, str) and val.strip():
                    print(val.strip())
                    sys.exit(0)
        entries = data.get("models", data) if isinstance(data, dict) else {}
        if isinstance(entries, dict) and isinstance(entries.get(model), dict):
            ent = entries[model]
            for k in ("tokenizer_path", "hf_repo", "model_path", "upstream_model_id"):
                val = ent.get(k)
                if isinstance(val, str) and val.strip():
                    print(val.strip())
                    sys.exit(0)
    except Exception:
        pass

# 3. Parse hf_repo from mesh_runtime.yaml or stack_config.yaml next to this script.
for cand_name in ("mesh_runtime.yaml", "mesh_runtime_default_shed.yaml", "stack_config.yaml"):
    cand = Path(script_dir) / cand_name
    if not cand.is_file():
        continue
    try:
        lines = cand.read_text(encoding="utf-8").splitlines()
    except OSError:
        continue
    in_match = False
    for raw in lines:
        m_mod = re.search(r"^\s*-?\s*model_id:\s*[\"']?([A-Za-z0-9._/-]+)[\"']?", raw)
        if m_mod:
            in_match = (m_mod.group(1) == model)
            continue
        if in_match:
            m_hf = re.search(r"^\s*hf_repo:\s*[\"']?([^\"'\s]+)[\"']?", raw)
            if m_hf:
                print(m_hf.group(1))
                sys.exit(0)
PY
}

# Detect how to execute python3 -m sglang.bench_serving (host python or Docker container).
BENCH_RUNNER_KIND=""
BENCH_DOCKER_IMAGE=""

detect_sglang_runner() {
  if python3 -c "import sglang.bench_serving" >/dev/null 2>&1; then
    BENCH_RUNNER_KIND="host"
    log_info "Using host python3 for sglang.bench_serving"
    return 0
  fi

  if command -v docker >/dev/null 2>&1; then
    if [[ -n "$SGLANG_IMAGE_OVERRIDE" ]]; then
      BENCH_DOCKER_IMAGE="$SGLANG_IMAGE_OVERRIDE"
    else
      if [[ -f "${ABS_ARTIFACTS}/preflight_model_probe.json" ]]; then
        BENCH_DOCKER_IMAGE="$(python3 - "${ABS_ARTIFACTS}/preflight_model_probe.json" <<'PY' 2>/dev/null || true
import json, sys
d = json.load(open(sys.argv[1], encoding="utf-8"))
img = d.get("sglang_image")
if isinstance(img, str) and img.strip():
    print(img.strip())
PY
)"
      fi
      if [[ -z "$BENCH_DOCKER_IMAGE" ]]; then
        BENCH_DOCKER_IMAGE="$(docker ps --format '{{.Image}}' 2>/dev/null | grep -i sglang | head -n 1 || true)"
      fi
      if [[ -z "$BENCH_DOCKER_IMAGE" ]]; then
        BENCH_DOCKER_IMAGE="$(docker images --format '{{.Repository}}:{{.Tag}}' 2>/dev/null | grep -i sglang | head -n 1 || true)"
      fi
    fi
    if [[ -n "$BENCH_DOCKER_IMAGE" ]]; then
      BENCH_RUNNER_KIND="docker"
      log_info "Using Docker image '${BENCH_DOCKER_IMAGE}' (--network host) for sglang.bench_serving"
      return 0
    fi
  fi

  BENCH_RUNNER_KIND="unavailable"
  return 1
}

exec_bench_serving() {
  if [[ "$BENCH_RUNNER_KIND" == "host" ]]; then
    OPENAI_API_KEY="${MESH_API_KEY:-EMPTY}" \
      HF_TOKEN="${HF_TOKEN:-}" \
      python3 -m sglang.bench_serving "$@"
    return $?
  fi

  local hf_cache_host="${HF_HOME:-${HOME}/.cache/huggingface}"
  mkdir -p "$hf_cache_host"
  local docker_args=(
    run --rm --network host
    -v "${ABS_ARTIFACTS}:${ABS_ARTIFACTS}"
    -v "${BENCH_CACHE_DIR}:${BENCH_CACHE_DIR}"
    -v "${hf_cache_host}:${hf_cache_host}"
    -e "HF_HOME=${hf_cache_host}"
    -e "HF_TOKEN=${HF_TOKEN:-}"
    -e "OPENAI_API_KEY=${MESH_API_KEY:-EMPTY}"
  )
  # Mount /Volumes or /data /mnt caches read-only if local model weights live there.
  for extra_dir in /data /mnt /var/cache/huggingface /root/.cache/huggingface; do
    if [[ -d "$extra_dir" && "$extra_dir" != "$hf_cache_host" ]]; then
      docker_args+=(-v "${extra_dir}:${extra_dir}:ro")
    fi
  done
  docker "${docker_args[@]}" "$BENCH_DOCKER_IMAGE" python3 -m sglang.bench_serving "$@"
}

help_has_flag() {
  local help_text="$1"
  local flag="$2"
  grep -Eq -- "(^|[[:space:],])${flag}([[:space:],=]|$)" <<< "$help_text"
}

run_serving_benchmarks() {
  log_info "Starting Phase 1B serving benchmarks against ${BASE_URL}"
  log_event "1b" "SERVING_BENCH_START" "{\"base_url\":\"${BASE_URL}\"}"

  if ! detect_sglang_runner; then
    log_info "WARN: Neither host sglang.bench_serving nor SGLang Docker image found; skipping Phase 1B."
    log_event "1b" "SERVING_BENCH_UNAVAILABLE" "{\"reason\":\"no_sglang_runner\"}"
    return 0
  fi

  local help_text
  help_text="$(exec_bench_serving --help 2>&1 || true)"
  if [[ -z "$help_text" ]]; then
    log_info "WARN: Failed to inspect sglang.bench_serving --help; aborting serving benchmarks."
    log_event "1b" "SERVING_BENCH_HELP_FAILED" "{\"runner\":\"${BENCH_RUNNER_KIND}\"}"
    return 1
  fi

  local parsed_hp mesh_host mesh_port
  parsed_hp="$(parse_url_host_port)"
  mesh_host="${parsed_hp%% *}"
  mesh_port="${parsed_hp##* }"

  local base_conn_args=()
  if help_has_flag "$help_text" "--base-url"; then
    base_conn_args+=(--base-url "$BASE_URL")
  else
    if help_has_flag "$help_text" "--host"; then
      base_conn_args+=(--host "$mesh_host")
    fi
    if help_has_flag "$help_text" "--port"; then
      base_conn_args+=(--port "$mesh_port")
    fi
  fi
  if help_has_flag "$help_text" "--backend"; then
    base_conn_args+=(--backend openai-chat)
  fi
  if help_has_flag "$help_text" "--endpoint"; then
    base_conn_args+=(--endpoint /v1/chat/completions)
  fi

  local extra_common_args=()
  if help_has_flag "$help_text" "--disable-tqdm"; then
    extra_common_args+=(--disable-tqdm)
  fi

  # 1. generated-shared-prefix on nemochonk-95b and qwen4-35b
  for model in "${SERVING_MODELS[@]}"; do
    local out_file="${ABS_ARTIFACTS}/bench_gsp_${model}.jsonl"
    local log_file="${ABS_ARTIFACTS}/bench_gsp_${model}.log"
    local tok_path
    tok_path="$(resolve_tokenizer_for_model "$model" || true)"

    local cmd_args=("${base_conn_args[@]}")
    if help_has_flag "$help_text" "--model"; then
      cmd_args+=(--model "$model")
    fi
    if [[ -n "$tok_path" ]] && help_has_flag "$help_text" "--tokenizer"; then
      cmd_args+=(--tokenizer "$tok_path")
    fi
    if help_has_flag "$help_text" "--dataset-name"; then
      cmd_args+=(--dataset-name generated-shared-prefix)
    fi
    if help_has_flag "$help_text" "--gsp-num-groups"; then
      cmd_args+=(--gsp-num-groups 10)
    fi
    if help_has_flag "$help_text" "--gsp-prompts-per-group"; then
      cmd_args+=(--gsp-prompts-per-group 8)
    fi
    if help_has_flag "$help_text" "--gsp-system-prompt-len"; then
      cmd_args+=(--gsp-system-prompt-len 1024)
    fi
    if help_has_flag "$help_text" "--gsp-question-len"; then
      cmd_args+=(--gsp-question-len 256)
    fi
    if help_has_flag "$help_text" "--gsp-output-len"; then
      cmd_args+=(--gsp-output-len 128)
    fi
    if help_has_flag "$help_text" "--request-rate"; then
      cmd_args+=(--request-rate 4)
    fi
    if help_has_flag "$help_text" "--output-file"; then
      cmd_args+=(--output-file "$out_file")
    fi
    if [[ ${#extra_common_args[@]} -gt 0 ]]; then
      cmd_args+=("${extra_common_args[@]}")
    fi

    log_info "Running generated-shared-prefix for model=${model} (tokenizer=${tok_path:-auto})"
    log_event "1b" "BENCH_GSP_START" "{\"model\":\"${model}\",\"tokenizer\":\"${tok_path:-auto}\",\"output_file\":\"${out_file}\"}"
    rm -f "$out_file"
    if exec_bench_serving "${cmd_args[@]}" >"$log_file" 2>&1; then
      log_info "Completed generated-shared-prefix for ${model} -> ${out_file}"
      log_event "1b" "BENCH_GSP_END" "{\"model\":\"${model}\",\"status\":\"ok\",\"output_file\":\"${out_file}\"}"
    else
      local rc=$?
      log_info "WARN: generated-shared-prefix failed for ${model} (rc=${rc}); inspect ${log_file}"
      log_event "1b" "BENCH_GSP_END" "{\"model\":\"${model}\",\"status\":\"failed\",\"rc\":${rc},\"log_file\":\"${log_file}\"}"
    fi
  done

  # 2. ShareGPT on nemochonk-95b and qwen4-35b
  local sharegpt_file="${BENCH_CACHE_DIR}/ShareGPT_V3_unfiltered_cleaned_split.json"
  local sharegpt_url="https://huggingface.co/datasets/anon8231489123/ShareGPT_Vicuna_unfiltered/resolve/main/ShareGPT_V3_unfiltered_cleaned_split.json"
  local sharegpt_ready=0

  if [[ -s "$sharegpt_file" ]] && python3 -c "import json,sys; d=json.load(open(sys.argv[1],'r',encoding='utf-8')); assert isinstance(d,list) and len(d)>=150" "$sharegpt_file" 2>/dev/null; then
    sharegpt_ready=1
    log_info "Using cached ShareGPT dataset at ${sharegpt_file}"
  else
    log_info "Downloading ShareGPT dataset to ${sharegpt_file}..."
    local tmp_sg="${sharegpt_file}.tmp.$$"
    if curl -fSL --connect-timeout 15 --max-time 180 -o "$tmp_sg" "$sharegpt_url" 2>"${ABS_ARTIFACTS}/sharegpt_download.log"; then
      if python3 -c "import json,sys; d=json.load(open(sys.argv[1],'r',encoding='utf-8')); assert isinstance(d,list) and len(d)>=150" "$tmp_sg" 2>/dev/null; then
        mv -f "$tmp_sg" "$sharegpt_file"
        sharegpt_ready=1
        log_info "ShareGPT dataset downloaded and verified (${sharegpt_file})"
      else
        rm -f "$tmp_sg"
        log_info "WARN: Downloaded ShareGPT file failed JSON validation; skipping ShareGPT."
        log_event "1b" "SHAREGPT_UNAVAILABLE" "{\"reason\":\"invalid_json_download\",\"url\":\"${sharegpt_url}\"}"
      fi
    else
      rm -f "$tmp_sg"
      log_info "WARN: ShareGPT dataset download failed/unreachable; skipping ShareGPT cleanly."
      log_event "1b" "SHAREGPT_UNAVAILABLE" "{\"reason\":\"download_failed\",\"url\":\"${sharegpt_url}\"}"
    fi
  fi

  if [[ "$sharegpt_ready" -eq 1 ]]; then
    for model in "${SERVING_MODELS[@]}"; do
      local out_file="${ABS_ARTIFACTS}/bench_sharegpt_${model}.jsonl"
      local log_file="${ABS_ARTIFACTS}/bench_sharegpt_${model}.log"
      local tok_path
      tok_path="$(resolve_tokenizer_for_model "$model" || true)"

      local cmd_args=("${base_conn_args[@]}")
      if help_has_flag "$help_text" "--model"; then
        cmd_args+=(--model "$model")
      fi
      if [[ -n "$tok_path" ]] && help_has_flag "$help_text" "--tokenizer"; then
        cmd_args+=(--tokenizer "$tok_path")
      fi
      if help_has_flag "$help_text" "--dataset-name"; then
        cmd_args+=(--dataset-name sharegpt)
      fi
      if help_has_flag "$help_text" "--dataset-path"; then
        cmd_args+=(--dataset-path "$sharegpt_file")
      fi
      if help_has_flag "$help_text" "--num-prompts"; then
        cmd_args+=(--num-prompts 150)
      fi
      if help_has_flag "$help_text" "--request-rate"; then
        cmd_args+=(--request-rate 4)
      fi
      if help_has_flag "$help_text" "--output-file"; then
        cmd_args+=(--output-file "$out_file")
      fi
      if [[ ${#extra_common_args[@]} -gt 0 ]]; then
        cmd_args+=("${extra_common_args[@]}")
      fi

      log_info "Running sharegpt (150 prompts) for model=${model} (tokenizer=${tok_path:-auto})"
      log_event "1b" "BENCH_SHAREGPT_START" "{\"model\":\"${model}\",\"tokenizer\":\"${tok_path:-auto}\",\"output_file\":\"${out_file}\"}"
      rm -f "$out_file"
      if exec_bench_serving "${cmd_args[@]}" >"$log_file" 2>&1; then
        log_info "Completed sharegpt for ${model} -> ${out_file}"
        log_event "1b" "BENCH_SHAREGPT_END" "{\"model\":\"${model}\",\"status\":\"ok\",\"output_file\":\"${out_file}\"}"
      else
        local rc=$?
        log_info "WARN: sharegpt failed for ${model} (rc=${rc}); inspect ${log_file}"
        log_event "1b" "BENCH_SHAREGPT_END" "{\"model\":\"${model}\",\"status\":\"failed\",\"rc\":${rc},\"log_file\":\"${log_file}\"}"
      fi
    done
  fi

  log_event "1b" "SERVING_BENCH_END" "{\"base_url\":\"${BASE_URL}\"}"
}

LMEVAL_PYTHON=""

ensure_lmeval_env() {
  local venv_dir="${ABS_ARTIFACTS}/.venv_lmeval"
  if python3 -c "import lm_eval, langdetect, immutabledict, nltk" >/dev/null 2>&1; then
    LMEVAL_PYTHON="$(command -v python3)"
    log_info "Using host python3 for lm_eval (${LMEVAL_PYTHON})"
  elif [[ -x "${venv_dir}/bin/python" ]] && "${venv_dir}/bin/python" -c "import lm_eval, langdetect, immutabledict, nltk" >/dev/null 2>&1; then
    LMEVAL_PYTHON="${venv_dir}/bin/python"
    log_info "Using existing isolated venv for lm_eval (${LMEVAL_PYTHON})"
  else
    log_info "Installing lm-eval and dependencies (langdetect, immutabledict, nltk, evalplus) in ${venv_dir}..."
    if python3 -m venv "$venv_dir" >/dev/null 2>&1; then
      LMEVAL_PYTHON="${venv_dir}/bin/python"
      "${LMEVAL_PYTHON}" -m pip install --upgrade pip >/dev/null 2>&1 || true
      "${LMEVAL_PYTHON}" -m pip install --quiet "lm-eval[api]" langdetect immutabledict nltk evalplus
    else
      log_info "WARN: python3 -m venv unavailable; attempting pip install --user"
      LMEVAL_PYTHON="$(command -v python3)"
      "${LMEVAL_PYTHON}" -m pip install --user --quiet "lm-eval[api]" langdetect immutabledict nltk evalplus
    fi
  fi

  # Ensure NLTK tokenizers required by ifeval are present.
  "${LMEVAL_PYTHON}" - <<'PY' >/dev/null 2>&1 || true
import nltk
for pkg in ("punkt", "punkt_tab"):
    try:
        nltk.data.find(f"tokenizers/{pkg}")
    except LookupError:
        nltk.download(pkg, quiet=True)
PY
}

write_quality_task_status() {
  local model="$1"
  local task="$2"
  local status="$3"
  local detail="$4"
  local status_file="${ABS_ARTIFACTS}/lm_eval/${model}/task_status.jsonl"
  mkdir -p "$(dirname "$status_file")"
  python3 - "$status_file" "$model" "$task" "$status" "$detail" <<'PY'
import json, sys, time
path, model, task, status, detail = sys.argv[1:6]
rec = {"ts_ms": int(time.time() * 1000), "model": model, "task": task, "status": status, "detail": detail[:500]}
with open(path, "a", encoding="utf-8") as fp:
    fp.write(json.dumps(rec, ensure_ascii=True) + "\n")
PY
}

run_one_lmeval_task() {
  local model="$1"
  local task="$2"
  local unsafe_code="$3"
  local out_dir="${ABS_ARTIFACTS}/lm_eval/${model}/${task}"
  local log_file="${ABS_ARTIFACTS}/lm_eval/${model}/${task}.log"
  mkdir -p "$out_dir"

  local model_args="model=${model},base_url=${BASE_URL}/v1/chat/completions,num_concurrent=32,tokenized_requests=False"
  local cmd=("${LMEVAL_PYTHON}" -m lm_eval
    --model local-chat-completions
    --model_args "$model_args"
    --tasks "$task"
    --output_path "$out_dir"
  )
  local env_prefix=(
    "OPENAI_API_KEY=${MESH_API_KEY:-EMPTY}"
    "HF_TOKEN=${HF_TOKEN:-}"
  )
  if [[ "$unsafe_code" == "1" ]]; then
    env_prefix+=("HF_ALLOW_CODE_EVAL=1")
    cmd+=(--confirm_run_unsafe_code)
  fi

  log_info "Running lm_eval task=${task} model=${model} (unsafe_code=${unsafe_code})"
  log_event "quality" "LMEVAL_TASK_START" "{\"model\":\"${model}\",\"task\":\"${task}\"}"

  if env "${env_prefix[@]}" "${cmd[@]}" >"$log_file" 2>&1; then
    log_info "Completed lm_eval task=${task} model=${model}"
    write_quality_task_status "$model" "$task" "ok" "completed"
    log_event "quality" "LMEVAL_TASK_END" "{\"model\":\"${model}\",\"task\":\"${task}\",\"status\":\"ok\"}"
    return 0
  fi

  local rc=$?
  local tail_err
  tail_err="$(tail -n 25 "$log_file" 2>/dev/null | tr '\n' ' ' | cut -c1-400 || true)"
  if grep -Eqi "GatedRepoError|401 Client Error|403 Client Error|gated dataset|must be authenticated" "$log_file" 2>/dev/null; then
    log_info "WARN: lm_eval task=${task} model=${model} skipped (HF gated dataset). Set HF_TOKEN with access to enable."
    write_quality_task_status "$model" "$task" "skipped_hf_gated" "$tail_err"
    log_event "quality" "LMEVAL_TASK_SKIPPED_GATED" "{\"model\":\"${model}\",\"task\":\"${task}\"}"
    return 10
  fi

  if grep -Eqi "NotImplementedError|loglikelihood.*not.*support" "$log_file" 2>/dev/null; then
    log_info "WARN: lm_eval task=${task} model=${model} requires loglikelihood (unsupported by local-chat-completions)."
    write_quality_task_status "$model" "$task" "unsupported_loglikelihood" "$tail_err"
    return 11
  fi

  log_info "WARN: lm_eval task=${task} model=${model} failed (rc=${rc}); inspect ${log_file}"
  write_quality_task_status "$model" "$task" "failed" "rc=${rc}: ${tail_err}"
  log_event "quality" "LMEVAL_TASK_END" "{\"model\":\"${model}\",\"task\":\"${task}\",\"status\":\"failed\",\"rc\":${rc}}"
  return "$rc"
}

run_quality_benchmarks() {
  if [[ "$QUALITY_TIER" == "none" ]]; then
    log_info "Quality tier is 'none'; skipping Tier-2 lm-eval benchmarks."
    log_event "quality" "QUALITY_SKIPPED" "{\"tier\":\"none\"}"
    return 0
  fi

  log_info "Starting Tier-2 quality benchmarks (tier=${QUALITY_TIER}) against ${BASE_URL}"
  log_event "quality" "QUALITY_BENCH_START" "{\"tier\":\"${QUALITY_TIER}\",\"base_url\":\"${BASE_URL}\"}"

  if ! ensure_lmeval_env; then
    log_info "WARN: Failed to prepare lm-eval environment; skipping quality benchmarks."
    log_event "quality" "QUALITY_ENV_FAILED" "{}"
    return 1
  fi

  local tasks_list_file="${ABS_ARTIFACTS}/lm_eval_tasks_list.txt"
  log_info "Querying available lm_eval tasks..."
  "${LMEVAL_PYTHON}" -m lm_eval --tasks list >"$tasks_list_file" 2>&1 || true

  # Resolve exact task names from lm_eval --tasks list.
  local resolved_tasks_json
  resolved_tasks_json="$("${LMEVAL_PYTHON}" - "$tasks_list_file" "$QUALITY_TIER" <<'PY'
import json, re, sys
from pathlib import Path

raw = Path(sys.argv[1]).read_text(encoding="utf-8", errors="replace")
tier = sys.argv[2]

# Extract task tokens from table rows like "| task_name | ... |" or plain lines.
tasks = set()
for line in raw.splitlines():
    m = re.match(r"^\s*\|\s*([A-Za-z0-9_.-]+)\s*\|", line)
    if m:
        tasks.add(m.group(1))
    else:
        tok = line.strip()
        if re.match(r"^[a-z][a-z0-9_.-]{2,}$", tok):
            tasks.add(tok)

ifeval_task = "ifeval" if ("ifeval" in tasks or not tasks) else next((t for t in sorted(tasks) if "ifeval" in t), "ifeval")

if tier == "lite":
    code_task = "humaneval" if ("humaneval" in tasks or not tasks) else next((t for t in sorted(tasks) if t.startswith("humaneval")), "humaneval")
    gpqa_primary = None
    gpqa_fallback = None
else:
    if "humaneval_plus" in tasks:
        code_task = "humaneval_plus"
    elif "humaneval_instruct_plus" in tasks:
        code_task = "humaneval_instruct_plus"
    else:
        code_task = "humaneval"

    gpqa_cands = sorted(t for t in tasks if "gpqa" in t.lower() and "diamond" in t.lower())
    # local-chat-completions requires generative/CoT tasks; check generative variants first,
    # while keeping gpqa_diamond_n_shot as fallback or vice versa if explicitly listed.
    gen_pref = [
        "gpqa_diamond_cot_n_shot",
        "gpqa_diamond_generative_n_shot",
        "gpqa_diamond_cot_zeroshot",
        "gpqa_diamond_n_shot",
        "gpqa_diamond_zeroshot",
    ]
    gpqa_primary = next((c for c in gen_pref if c in tasks), gpqa_cands[0] if gpqa_cands else "gpqa_diamond_n_shot")
    gpqa_fallback = next((c for c in gen_pref if c in tasks and c != gpqa_primary), None)

print(json.dumps({
    "ifeval": ifeval_task,
    "code": code_task,
    "gpqa_primary": gpqa_primary,
    "gpqa_fallback": gpqa_fallback,
    "gpqa_candidates": sorted(t for t in tasks if "gpqa" in t.lower())[:20],
}))
PY
)"
  log_info "Resolved Tier-2 tasks: ${resolved_tasks_json}"
  log_event "quality" "LMEVAL_TASKS_RESOLVED" "$resolved_tasks_json"

  local ifeval_task code_task gpqa_primary gpqa_fallback
  ifeval_task="$(python3 -c "import json,sys; d=json.loads(sys.argv[1]); print(d.get('ifeval') or '')" "$resolved_tasks_json")"
  code_task="$(python3 -c "import json,sys; d=json.loads(sys.argv[1]); print(d.get('code') or '')" "$resolved_tasks_json")"
  gpqa_primary="$(python3 -c "import json,sys; d=json.loads(sys.argv[1]); print(d.get('gpqa_primary') or '')" "$resolved_tasks_json")"
  gpqa_fallback="$(python3 -c "import json,sys; d=json.loads(sys.argv[1]); print(d.get('gpqa_fallback') or '')" "$resolved_tasks_json")"

  for model in "${QUALITY_MODELS[@]}"; do
    mkdir -p "${ABS_ARTIFACTS}/lm_eval/${model}"
    rm -f "${ABS_ARTIFACTS}/lm_eval/${model}/task_status.jsonl"

    if [[ -n "$ifeval_task" ]]; then
      run_one_lmeval_task "$model" "$ifeval_task" "0" || true
    fi

    if [[ -n "$code_task" ]]; then
      if ! run_one_lmeval_task "$model" "$code_task" "1"; then
        if [[ "$code_task" != "humaneval" ]]; then
          log_info "Falling back from ${code_task} to humaneval for ${model}..."
          run_one_lmeval_task "$model" "humaneval" "1" || true
        fi
      fi
    fi

    if [[ "$QUALITY_TIER" == "full" && -n "$gpqa_primary" ]]; then
      local gpqa_rc=0
      run_one_lmeval_task "$model" "$gpqa_primary" "0" || gpqa_rc=$?
      if [[ "$gpqa_rc" -eq 11 && -n "$gpqa_fallback" ]]; then
        log_info "Retrying GPQA Diamond with generative task ${gpqa_fallback} for ${model}..."
        run_one_lmeval_task "$model" "$gpqa_fallback" "0" || true
      fi
    fi
  done

  log_event "quality" "QUALITY_BENCH_END" "{\"tier\":\"${QUALITY_TIER}\"}"
}

case "$MODE" in
  serving)
    run_serving_benchmarks
    ;;
  quality)
    run_quality_benchmarks
    ;;
  all)
    run_serving_benchmarks
    run_quality_benchmarks
    ;;
esac

log_info "Finished 02b_run_standard_benchmarks.sh (mode=${MODE}, quality_tier=${QUALITY_TIER})"
