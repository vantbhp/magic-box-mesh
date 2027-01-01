#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Phase 0 Pre-flight: Hardware/OS inventory and cuda-magic-box <-> magic-box-mesh contract checks.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ARTIFACTS_DIR="${ARTIFACTS_DIR:-${SCRIPT_DIR}/artifacts}"
mkdir -p "${ARTIFACTS_DIR}"
ARTIFACTS_DIR="$(cd "${ARTIFACTS_DIR}" && pwd)"

MAGIC_BOX_MESH_DIR="${MAGIC_BOX_MESH_DIR:-$(cd "${SCRIPT_DIR}/../.." && pwd)}"

resolve_cuda_magic_box_dir() {
  if [[ -n "${CUDA_MAGIC_BOX_DIR:-}" && -d "${CUDA_MAGIC_BOX_DIR}" ]]; then
    echo "${CUDA_MAGIC_BOX_DIR}"
    return 0
  fi
  local candidate
  for candidate in \
    "${MAGIC_BOX_MESH_DIR}/../CUDAMagicBox" \
    "${HOME}/Desktop/CUDAMagicBox" \
    "${HOME}/CUDAMagicBox" \
    "/workspace/CUDAMagicBox"; do
    if [[ -d "${candidate}" ]]; then
      (cd "${candidate}" && pwd)
      return 0
    fi
  done
  echo ""
}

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

CUDA_MAGIC_BOX_DIR="$(resolve_cuda_magic_box_dir)"
MESH_BIN="$(resolve_mesh_bin)"

if [[ -z "${MESH_BIN}" ]]; then
  echo "[ERROR] magic-box-mesh binary not found. Set MESH_BIN or build under ${MAGIC_BOX_MESH_DIR}/build." >&2
  exit 1
fi

CUDA_BOX_MODE=""
CUDA_BOX_BIN_RESOLVED=""
if [[ -n "${CUDA_BOX_BIN:-}" && -x "${CUDA_BOX_BIN}" ]]; then
  CUDA_BOX_MODE="bin"
  CUDA_BOX_BIN_RESOLVED="${CUDA_BOX_BIN}"
elif [[ -n "${CUDA_MAGIC_BOX_DIR}" && -x "${CUDA_MAGIC_BOX_DIR}/.venv/bin/cuda-box" ]]; then
  CUDA_BOX_MODE="bin"
  CUDA_BOX_BIN_RESOLVED="${CUDA_MAGIC_BOX_DIR}/.venv/bin/cuda-box"
elif command -v cuda-box >/dev/null 2>&1; then
  CUDA_BOX_MODE="bin"
  CUDA_BOX_BIN_RESOLVED="$(command -v cuda-box)"
elif [[ -n "${CUDA_MAGIC_BOX_DIR}" && -d "${CUDA_MAGIC_BOX_DIR}/src/cuda_box" ]]; then
  CUDA_BOX_MODE="python_module"
else
  echo "[ERROR] cuda-box CLI not found. Set CUDA_BOX_BIN or CUDA_MAGIC_BOX_DIR." >&2
  exit 1
fi

run_cuda_box() {
  if [[ "${CUDA_BOX_MODE}" == "bin" ]]; then
    "${CUDA_BOX_BIN_RESOLVED}" "$@"
  else
    PYTHONPATH="${CUDA_MAGIC_BOX_DIR}/src${PYTHONPATH:+:${PYTHONPATH}}" python3 -m cuda_box "$@"
  fi
}

ENV_REPORT="${ARTIFACTS_DIR}/preflight_env.txt"
CONTRACT_LOG="${ARTIFACTS_DIR}/preflight_contract_check.log"
CONTRACT_JSON="${ARTIFACTS_DIR}/preflight_contract_check.json"

echo "[INFO] Phase 0 preflight starting at $(date -u +%Y-%m-%dT%H:%M:%SZ)"
echo "[INFO] ARTIFACTS_DIR=${ARTIFACTS_DIR}"
echo "[INFO] MESH_BIN=${MESH_BIN}"
echo "[INFO] CUDA_BOX_MODE=${CUDA_BOX_MODE} (${CUDA_BOX_BIN_RESOLVED:-${CUDA_MAGIC_BOX_DIR}/src})"

{
  echo "=== PREFLIGHT ENVIRONMENT INVENTORY ==="
  echo "timestamp_utc: $(date -u +%Y-%m-%dT%H:%M:%SZ)"
  echo "hostname: $(hostname)"
  echo "uname: $(uname -a)"
  echo "ulimit_nofile: $(ulimit -n)"
  echo "mesh_bin: ${MESH_BIN}"
  echo "mesh_version: $("${MESH_BIN}" version 2>&1 || true)"
  echo "cuda_box_mode: ${CUDA_BOX_MODE}"
  echo "cuda_magic_box_dir: ${CUDA_MAGIC_BOX_DIR:-UNSET}"
  echo ""

  echo "=== nvidia-smi ==="
  if command -v nvidia-smi >/dev/null 2>&1; then
    nvidia-smi 2>&1 || true
  else
    echo "NVIDIA_SMI_UNAVAILABLE"
  fi
  echo ""

  echo "=== nvidia-smi topo -m ==="
  if command -v nvidia-smi >/dev/null 2>&1; then
    nvidia-smi topo -m 2>&1 || true
  else
    echo "NVIDIA_SMI_UNAVAILABLE"
  fi
  echo ""

  echo "=== nvidia-smi --query-gpu ==="
  if command -v nvidia-smi >/dev/null 2>&1; then
    nvidia-smi --query-gpu=index,name,driver_version,memory.total,compute_cap --format=csv 2>&1 || true
  else
    echo "NVIDIA_SMI_UNAVAILABLE"
  fi
  echo ""

  echo "=== free -h ==="
  if command -v free >/dev/null 2>&1; then
    free -h 2>&1 || true
  else
    echo "FREE_UNAVAILABLE (non-Linux host)"
    vm_stat 2>&1 || true
  fi
  echo ""

  echo "=== df -h ==="
  df -h 2>&1 || true
  echo ""

  echo "=== lscpu | head -n 25 ==="
  if command -v lscpu >/dev/null 2>&1; then
    lscpu 2>&1 | head -n 25 || true
  else
    echo "LSCPU_UNAVAILABLE (non-Linux host)"
    sysctl -n machdep.cpu.brand_string 2>/dev/null || true
  fi
  echo ""

  echo "=== docker --version ==="
  if command -v docker >/dev/null 2>&1; then
    docker --version 2>&1 || true
  else
    echo "DOCKER_UNAVAILABLE"
  fi
  echo ""

  echo "=== nvidia-cuda-mps status ==="
  if [[ "$(uname -s)" == "Linux" ]]; then
    pgrep -a nvidia-cuda-mps 2>&1 || echo "MPS_OFF"
  else
    pgrep -fl nvidia-cuda-mps 2>&1 || echo "MPS_OFF"
  fi
} > "${ENV_REPORT}"

echo "[INFO] Wrote environment inventory to ${ENV_REPORT}"

# Companion valid 1-model exportable H100 NVL stack YAML for Test B (--fragment rejection proof).
SINGLE_EXPORTABLE_YAML="${ARTIFACTS_DIR}/stack_single_h100nvl_exportable.yaml"
cat > "${SINGLE_EXPORTABLE_YAML}" <<'EOF'
# SPDX-License-Identifier: Apache-2.0
# Companion valid 1-model H100 NVL TP=2 stack fixture for Test B (--fragment export check).
stack_name: single-nemochonk-2x-h100nvl
sku: H100_NVL
node_gpu_count: 2
isolation_mode: hard
jit_cache_root: /var/cache/cuda_box
vms:
  - vm_id: nemochonk_95b
    name: NemoChonk-Nano 95B FP8-E4M3 (H100 NVL NVLink Pair [0,1] TP=2)
    sla_tier: realtime
    partition_mode: exclusive
    gpu_indices: [0, 1]
    numa_node: 0
    http_port: 30001
    master_port: 29501
    tp_size: 2
    ep_size: 1
    page_size: 16
    cuda_graph_max_bs: 16
    mem_fraction_static: 0.54
    min_kv_headroom_gib: 8.0
    workload:
      model_id: nemochonk-95b
      hf_repo: mistralai/NemoChonk-Nano-95B-A7B-Preview
      checkpoint_provenance: official
      backbone_params_b: 95.2
      weight_dtype: fp8_e4m3
      kv_bytes_per_token: 131072
      target_context_tokens: 65536
EOF

# Locate paired_2x_h100nvl_tp2.yaml for Test C (or materialize canonical copy if repo absent).
PAIRED_STACK_YAML=""
if [[ -n "${CUDA_MAGIC_BOX_DIR}" && -f "${CUDA_MAGIC_BOX_DIR}/configs/stacks/paired_2x_h100nvl_tp2.yaml" ]]; then
  PAIRED_STACK_YAML="${CUDA_MAGIC_BOX_DIR}/configs/stacks/paired_2x_h100nvl_tp2.yaml"
else
  PAIRED_STACK_YAML="${ARTIFACTS_DIR}/paired_2x_h100nvl_tp2_copy.yaml"
  cat > "${PAIRED_STACK_YAML}" <<'EOF'
# SPDX-License-Identifier: Apache-2.0
stack_name: paired-2x-h100nvl-tp2
sku: H100_NVL
node_gpu_count: 2
isolation_mode: hard
jit_cache_root: /var/cache/cuda_box
vms:
  - vm_id: agent_123b_fp8
    name: Flamo Agent Flagship 123B (FP8-E4M3 on H100 NVL Bridge Pair [0,1])
    sla_tier: realtime
    partition_mode: exclusive
    gpu_indices: [0, 1]
    numa_node: 0
    http_port: 8000
    master_port: 29500
    tp_size: 2
    ep_size: 1
    page_size: 16
    cuda_graph_max_bs: 64
    min_kv_headroom_gib: 8.0
    workload:
      model_id: flamo-agent-123b-fp8
      hf_repo: mistralai/Mistral-Large-Instruct-2411
      checkpoint_provenance: official
      backbone_params_b: 123.0
      weight_dtype: fp8_e4m3
      kv_bytes_per_token: 360448
      target_context_tokens: 65536
      hidden_size: 12288
      num_attention_heads: 96
EOF
fi

TMP_OUT_DIR="$(mktemp -d "${ARTIFACTS_DIR}/.contract_tmp.XXXXXX")"
trap 'rm -rf "${TMP_OUT_DIR}"' EXIT

: > "${CONTRACT_LOG}"

# --- Test A: cuda-box plan stack_colocated_contract_test.yaml --json (expect FAIL) ---
echo "=== TEST A: cuda-box plan stack_colocated_contract_test.yaml --json ===" >> "${CONTRACT_LOG}"
set +e
run_cuda_box plan "${SCRIPT_DIR}/stack_colocated_contract_test.yaml" --json \
  > "${TMP_OUT_DIR}/test_a.stdout" 2> "${TMP_OUT_DIR}/test_a.stderr"
TEST_A_EXIT=$?
set -e
{
  echo "exit_code=${TEST_A_EXIT}"
  echo "--- stdout ---"
  cat "${TMP_OUT_DIR}/test_a.stdout"
  echo "--- stderr ---"
  cat "${TMP_OUT_DIR}/test_a.stderr"
  echo ""
} >> "${CONTRACT_LOG}"

# --- Test B: cuda-box export-mesh --fragment -> magic-box-mesh validate (expect validate FAIL) ---
FRAG_YAML="${ARTIFACTS_DIR}/exported_single_fragment.yaml"
echo "=== TEST B: cuda-box export-mesh --fragment -> magic-box-mesh validate ===" >> "${CONTRACT_LOG}"
set +e
run_cuda_box export-mesh "${SINGLE_EXPORTABLE_YAML}" \
  --tailscale-ip 127.0.0.1 \
  --fragment \
  --output "${FRAG_YAML}" \
  > "${TMP_OUT_DIR}/test_b_export.stdout" 2> "${TMP_OUT_DIR}/test_b_export.stderr"
TEST_B_EXPORT_EXIT=$?
if [[ "${TEST_B_EXPORT_EXIT}" -eq 0 && -f "${FRAG_YAML}" ]]; then
  "${MESH_BIN}" validate --mesh "${FRAG_YAML}" --strict --json \
    > "${TMP_OUT_DIR}/test_b_validate.stdout" 2> "${TMP_OUT_DIR}/test_b_validate.stderr"
  TEST_B_VALIDATE_EXIT=$?
else
  echo "export-mesh failed before validate" > "${TMP_OUT_DIR}/test_b_validate.stderr"
  : > "${TMP_OUT_DIR}/test_b_validate.stdout"
  TEST_B_VALIDATE_EXIT=127
fi
set -e
{
  echo "export_exit_code=${TEST_B_EXPORT_EXIT}"
  cat "${TMP_OUT_DIR}/test_b_export.stdout" "${TMP_OUT_DIR}/test_b_export.stderr"
  echo "validate_exit_code=${TEST_B_VALIDATE_EXIT}"
  echo "--- validate stdout ---"
  cat "${TMP_OUT_DIR}/test_b_validate.stdout"
  echo "--- validate stderr ---"
  cat "${TMP_OUT_DIR}/test_b_validate.stderr"
  echo ""
} >> "${CONTRACT_LOG}"

# --- Test C: cuda-box export-mesh standalone on paired_2x_h100nvl_tp2.yaml -> validate ---
STANDALONE_YAML="${ARTIFACTS_DIR}/exported_paired_standalone.yaml"
echo "=== TEST C: cuda-box export-mesh standalone paired_2x_h100nvl_tp2.yaml -> validate ===" >> "${CONTRACT_LOG}"
set +e
run_cuda_box export-mesh "${PAIRED_STACK_YAML}" \
  --tailscale-ip 127.0.0.1 \
  --output "${STANDALONE_YAML}" \
  > "${TMP_OUT_DIR}/test_c_export.stdout" 2> "${TMP_OUT_DIR}/test_c_export.stderr"
TEST_C_EXPORT_EXIT=$?
if [[ "${TEST_C_EXPORT_EXIT}" -eq 0 && -f "${STANDALONE_YAML}" ]]; then
  "${MESH_BIN}" validate --mesh "${STANDALONE_YAML}" --strict --json \
    > "${TMP_OUT_DIR}/test_c_validate.stdout" 2> "${TMP_OUT_DIR}/test_c_validate.stderr"
  TEST_C_VALIDATE_EXIT=$?
else
  echo "export-mesh failed before validate" > "${TMP_OUT_DIR}/test_c_validate.stderr"
  : > "${TMP_OUT_DIR}/test_c_validate.stdout"
  TEST_C_VALIDATE_EXIT=127
fi
set -e
{
  echo "source_stack=${PAIRED_STACK_YAML}"
  echo "export_exit_code=${TEST_C_EXPORT_EXIT}"
  cat "${TMP_OUT_DIR}/test_c_export.stdout" "${TMP_OUT_DIR}/test_c_export.stderr"
  echo "validate_exit_code=${TEST_C_VALIDATE_EXIT}"
  echo "--- validate stdout ---"
  cat "${TMP_OUT_DIR}/test_c_validate.stdout"
  echo "--- validate stderr ---"
  cat "${TMP_OUT_DIR}/test_c_validate.stderr"
  echo ""
} >> "${CONTRACT_LOG}"

# --- Test D: magic-box-mesh validate --mesh mesh_runtime.yaml --strict (and default_shed) ---
echo "=== TEST D: magic-box-mesh validate --mesh mesh_runtime.yaml --strict ===" >> "${CONTRACT_LOG}"
set +e
"${MESH_BIN}" validate --mesh "${SCRIPT_DIR}/mesh_runtime.yaml" --strict --json \
  > "${TMP_OUT_DIR}/test_d1.stdout" 2> "${TMP_OUT_DIR}/test_d1.stderr"
TEST_D1_EXIT=$?
"${MESH_BIN}" validate --mesh "${SCRIPT_DIR}/mesh_runtime_default_shed.yaml" --strict --json \
  > "${TMP_OUT_DIR}/test_d2.stdout" 2> "${TMP_OUT_DIR}/test_d2.stderr"
TEST_D2_EXIT=$?
set -e
{
  echo "mesh_runtime_exit_code=${TEST_D1_EXIT}"
  cat "${TMP_OUT_DIR}/test_d1.stdout" "${TMP_OUT_DIR}/test_d1.stderr"
  echo "mesh_runtime_default_shed_exit_code=${TEST_D2_EXIT}"
  cat "${TMP_OUT_DIR}/test_d2.stdout" "${TMP_OUT_DIR}/test_d2.stderr"
  echo ""
} >> "${CONTRACT_LOG}"

# Assemble structured preflight_contract_check.json via Python 3.
python3 - "${CONTRACT_JSON}" "${TMP_OUT_DIR}" \
  "${TEST_A_EXIT}" "${TEST_B_EXPORT_EXIT}" "${TEST_B_VALIDATE_EXIT}" \
  "${TEST_C_EXPORT_EXIT}" "${TEST_C_VALIDATE_EXIT}" \
  "${TEST_D1_EXIT}" "${TEST_D2_EXIT}" \
  "${MESH_BIN}" "${PAIRED_STACK_YAML}" "${FRAG_YAML}" "${STANDALONE_YAML}" <<'PYEOF'
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

(
    out_json,
    tmp_dir,
    a_exit,
    b_exp_exit,
    b_val_exit,
    c_exp_exit,
    c_val_exit,
    d1_exit,
    d2_exit,
    mesh_bin,
    paired_stack,
    frag_yaml,
    standalone_yaml,
) = sys.argv[1:]

tmp = Path(tmp_dir)
def read_text(name: str) -> str:
    p = tmp / name
    return p.read_text(encoding="utf-8", errors="replace") if p.exists() else ""

a_exit_i = int(a_exit)
b_exp_i = int(b_exp_exit)
b_val_i = int(b_val_exit)
c_exp_i = int(c_exp_exit)
c_val_i = int(c_val_exit)
d1_i = int(d1_exit)
d2_i = int(d2_exit)

a_combined = read_text("test_a.stdout") + "\n" + read_text("test_a.stderr")
b_val_combined = read_text("test_b_validate.stdout") + "\n" + read_text("test_b_validate.stderr")

test_a_ok = (a_exit_i != 0) and ("Overlapping EXCLUSIVE GPU" in a_combined or "EXCLUSIVE" in a_combined)
test_b_ok = (b_exp_i == 0) and (b_val_i != 0) and ("schema_version" in b_val_combined or "KnownFields" in b_val_combined or "not found" in b_val_combined)
test_c_ok = (c_exp_i == 0) and (c_val_i == 0)
test_d_ok = (d1_i == 0) and (d2_i == 0)

report = {
    "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    "mesh_bin": mesh_bin,
    "overall_contract_proof_passed": bool(test_a_ok and test_b_ok and test_c_ok and test_d_ok),
    "tests": {
        "test_a_colocated_exclusive_rejection": {
            "description": "cuda-box plan stack_colocated_contract_test.yaml --json (expects non-zero on overlapping EXCLUSIVE GPUs)",
            "expected": "non_zero_exit_exclusive_overlap",
            "exit_code": a_exit_i,
            "passed": test_a_ok,
            "stdout": read_text("test_a.stdout"),
            "stderr": read_text("test_a.stderr"),
        },
        "test_b_fragment_rejection": {
            "description": "cuda-box export-mesh --fragment fed into magic-box-mesh validate --strict (expects rejection on schema_version / KnownFields)",
            "expected": "export_0_and_validate_non_zero_schema_version",
            "fragment_path": frag_yaml,
            "export_exit_code": b_exp_i,
            "validate_exit_code": b_val_i,
            "passed": test_b_ok,
            "export_stdout": read_text("test_b_export.stdout"),
            "export_stderr": read_text("test_b_export.stderr"),
            "validate_stdout": read_text("test_b_validate.stdout"),
            "validate_stderr": read_text("test_b_validate.stderr"),
        },
        "test_c_standalone_roundtrip": {
            "description": "cuda-box export-mesh standalone on paired_2x_h100nvl_tp2.yaml with --tailscale-ip 127.0.0.1 fed into magic-box-mesh validate --strict",
            "expected": "export_0_and_validate_0",
            "source_stack": paired_stack,
            "standalone_path": standalone_yaml,
            "export_exit_code": c_exp_i,
            "validate_exit_code": c_val_i,
            "passed": test_c_ok,
            "export_stdout": read_text("test_c_export.stdout"),
            "export_stderr": read_text("test_c_export.stderr"),
            "validate_stdout": read_text("test_c_validate.stdout"),
            "validate_stderr": read_text("test_c_validate.stderr"),
        },
        "test_d_runtime_mesh_strict": {
            "description": "magic-box-mesh validate --strict on mesh_runtime.yaml and mesh_runtime_default_shed.yaml",
            "expected": "both_exit_0",
            "mesh_runtime_exit_code": d1_i,
            "mesh_runtime_default_shed_exit_code": d2_i,
            "passed": test_d_ok,
            "mesh_runtime_stdout": read_text("test_d1.stdout"),
            "mesh_runtime_stderr": read_text("test_d1.stderr"),
            "mesh_runtime_default_shed_stdout": read_text("test_d2.stdout"),
            "mesh_runtime_default_shed_stderr": read_text("test_d2.stderr"),
        },
    },
}

Path(out_json).write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
print(json.dumps({
    "overall_contract_proof_passed": report["overall_contract_proof_passed"],
    "test_a_ok": test_a_ok,
    "test_b_ok": test_b_ok,
    "test_c_ok": test_c_ok,
    "test_d_ok": test_d_ok,
    "json_report": out_json,
}, indent=2))

if not report["overall_contract_proof_passed"]:
    sys.exit(1)
PYEOF

echo "[OK] Phase 0 preflight complete. Reports written to:"
echo "  - ${ENV_REPORT}"
echo "  - ${CONTRACT_LOG}"
echo "  - ${CONTRACT_JSON}"
