#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Gate-1 CPU-Only Pure Go Verification Runner for magic-box-mesh.
# Deliberately non-short-circuiting (`set -uo pipefail`) so Stage 6 ALWAYS emits
# reports/gate1_report.json and reports/gate1_summary.md before exiting with overall_rc.

set -uo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${REPO_ROOT}"

mkdir -p build reports

STAGE_LOG="reports/stage_results.jsonl"
PROVENANCE_JSON="reports/provenance.json"
BINARY_AUDIT_JSON="reports/binary_audit.json"
CLI_E2E_JSON="reports/cli_e2e_results.json"
GO_TEST_JSONL="reports/go_test.jsonl"
GO_TEST_STDERR="reports/go_test.stderr.log"

: > "${STAGE_LOG}"
printf '{"binaries": [], "sha256sums_verified": false, "all_static_verified": false}\n' > "${BINARY_AUDIT_JSON}"
printf '{"cases": [], "total": 0, "passed": 0, "failed": 0}\n' > "${CLI_E2E_JSON}"

VERSION="${MESH_VERSION:-v0.1.5-gate1}"
GIT_SHA="${GIT_SHA:-$(git rev-parse --short=12 HEAD 2>/dev/null || echo unknown)}"
BUILD_DATE="$(python3 - <<'PY'
import datetime as dt
import os

epoch = os.environ.get("SOURCE_DATE_EPOCH")
if epoch:
    ts = dt.datetime.fromtimestamp(int(epoch), tz=dt.timezone.utc)
else:
    ts = dt.datetime.now(dt.timezone.utc)
print(ts.strftime("%Y-%m-%dT%H:%M:%SZ"))
PY
)"
REQUIRE_GOLANGCI_LINT="${REQUIRE_GOLANGCI_LINT:-${CI:-false}}"

overall_rc=0

now_sec() {
    python3 -c 'import time; print(f"{time.monotonic():.3f}")'
}

elapsed_sec() {
    python3 - "$1" "$2" <<'PY'
import sys
start = float(sys.argv[1])
end = float(sys.argv[2])
print(f"{max(0.0, end - start):.3f}")
PY
}

record_stage() {
    local stage_id="$1"
    local stage_name="$2"
    local rc="$3"
    local dur="$4"
    local detail="$5"
    python3 - "${STAGE_LOG}" "${stage_id}" "${stage_name}" "${rc}" "${dur}" "${detail}" <<'PY'
import json
import sys
from pathlib import Path

log_path, stage_id, name, rc_s, dur_s, detail = sys.argv[1:7]
rc = int(rc_s)
entry = {
    "stage": stage_id,
    "name": name,
    "status": "PASS" if rc == 0 else "FAIL",
    "exit_code": rc,
    "duration_sec": float(dur_s),
    "detail": detail,
}
with Path(log_path).open("a", encoding="utf-8") as fh:
    fh.write(json.dumps(entry) + "\n")
PY
    if [ "${rc}" -ne 0 ]; then
        overall_rc=1
    fi
}

echo "=================================================================="
echo " magic-box-mesh Gate-1 CPU-Only Go Verification (${VERSION})"
echo "=================================================================="

# ------------------------------------------------------------------
# Stage 0: Toolchain Provenance, go mod verify & Package DAG Check
# ------------------------------------------------------------------
echo "[Stage 0] Recording Go toolchain provenance, verifying go.mod & package DAG..."
t0="$(now_sec)"
stage0_rc=0
stage0_failures=""

go_ver="$(go version 2>&1 || echo missing)"
host_goos="$(go env GOOS 2>/dev/null || echo unknown)"
host_goarch="$(go env GOARCH 2>/dev/null || echo unknown)"
go_toolchain="$(go env GOTOOLCHAIN 2>/dev/null || echo unknown)"
go_proxy="$(go env GOPROXY 2>/dev/null || echo unknown)"
python_ver="$(python3 --version 2>&1 || echo missing)"
golangci_ver="not_installed"
if command -v golangci-lint >/dev/null 2>&1; then
    golangci_ver="$(golangci-lint version --short 2>/dev/null || golangci-lint --version 2>/dev/null | head -n 1 || echo unknown)"
fi

detected_accel=""
for dev_glob in /dev/nvidia* /dev/kfd /dev/neuron* /dev/accel*; do
    if compgen -G "${dev_glob}" >/dev/null 2>&1; then
        detected_accel="${detected_accel} ${dev_glob}"
    fi
done
detected_accel="$(echo "${detected_accel}" | sed 's/^[[:space:]]*//')"
cpu_only_verified=true
if [ -n "${detected_accel}" ]; then
    cpu_only_verified=false
    if [ "${CI:-false}" = "true" ]; then
        stage0_rc=1
        stage0_failures="${stage0_failures} accel_detected(${detected_accel})"
    fi
fi

if [ ! -f go.mod ]; then
    stage0_rc=1
    stage0_failures="${stage0_failures} go_mod_missing"
else
    go mod verify
    mod_rc=$?
    if [ "${mod_rc}" -ne 0 ]; then
        stage0_rc=1
        stage0_failures="${stage0_failures} go_mod_verify(rc=${mod_rc})"
    fi
    go list -m all >/dev/null
    list_rc=$?
    if [ "${list_rc}" -ne 0 ]; then
        stage0_rc=1
        stage0_failures="${stage0_failures} go_list_m_all(rc=${list_rc})"
    fi
fi

dag_verified=false
dag_out="$(go list -f '{{.ImportPath}} -> {{.Imports}}' ./internal/... ./cmd/... 2>&1)"
dag_list_rc=$?
if [ "${dag_list_rc}" -ne 0 ]; then
    stage0_rc=1
    stage0_failures="${stage0_failures} dag_go_list(rc=${dag_list_rc})"
    printf '%s\n' "${dag_out}" >&2
else
    dag_check_msg="$(python3 - "${dag_out}" <<'PY'
import sys

raw = sys.argv[1]
MOD_PREFIX = "github.com/vantbhp/magic-box-mesh/"
INT_PREFIX = MOD_PREFIX + "internal/"
LAYER0 = frozenset({"planner", "version", "testutil"})
LAYER1 = frozenset({"telemetry", "breaker", "canary", "emitter", "recovery"})
LAYER2 = frozenset({"router", "doctor"})

violations = []
seen_pkgs = set()

for line in raw.splitlines():
    line = line.strip()
    if not line or " -> " not in line:
        continue
    pkg_path, rhs = line.split(" -> ", 1)
    seen_pkgs.add(pkg_path)
    imports = [tok for tok in rhs.strip("[]").split() if tok]
    internal_imports = []
    for imp in imports:
        if imp.startswith(INT_PREFIX):
            target = imp[len(INT_PREFIX):].split("/", 1)[0]
            internal_imports.append(target)
        elif imp.startswith(MOD_PREFIX + "cmd/"):
            internal_imports.append("cmd/" + imp[len(MOD_PREFIX + "cmd/"):])

    if not pkg_path.startswith(INT_PREFIX):
        continue
    cur_pkg = pkg_path[len(INT_PREFIX):].split("/", 1)[0]
    other_internal = [t for t in internal_imports if t != cur_pkg]

    if cur_pkg in LAYER0:
        if other_internal:
            violations.append(
                f"Layer-0 internal/{cur_pkg} has forbidden internal imports: {sorted(set(other_internal))}"
            )
    elif cur_pkg in LAYER1:
        forbidden = [t for t in other_internal if t not in LAYER0]
        if forbidden:
            violations.append(
                f"Layer-1 internal/{cur_pkg} has forbidden horizontal/upward imports: {sorted(set(forbidden))}"
            )
    elif cur_pkg in LAYER2:
        allowed_l2 = LAYER0 | {"telemetry", "breaker", "canary", "recovery"}
        forbidden = [t for t in other_internal if t not in allowed_l2]
        if forbidden:
            violations.append(
                f"Layer-2 internal/{cur_pkg} has forbidden imports: {sorted(set(forbidden))}"
            )

if not seen_pkgs:
    violations.append("no Go packages discovered by go list")

if violations:
    for v in violations:
        print(v)
    sys.exit(1)

print(f"DAG verified across {len(seen_pkgs)} package(s)")
sys.exit(0)
PY
)"
    dag_py_rc=$?
    if [ "${dag_py_rc}" -eq 0 ]; then
        dag_verified=true
        echo "  [ok] ${dag_check_msg}"
    else
        stage0_rc=1
        stage0_failures="${stage0_failures} dag_violation"
        printf 'DAG violations:\n%s\n' "${dag_check_msg}" >&2
    fi
fi

python3 - "${PROVENANCE_JSON}" "${VERSION}" "${GIT_SHA}" "${BUILD_DATE}" "${CI:-false}" \
    "${go_ver}" "${host_goos}" "${host_goarch}" "${go_toolchain}" "${go_proxy}" \
    "${golangci_ver}" "${python_ver}" "${cpu_only_verified}" "${detected_accel}" "${dag_verified}" <<'PY'
import datetime as dt
import json
import platform
import sys
from pathlib import Path

(
    out_path,
    version,
    git_sha,
    build_date,
    ci_s,
    go_ver,
    host_goos,
    host_goarch,
    go_toolchain,
    go_proxy,
    golangci_ver,
    python_ver,
    cpu_only_s,
    detected_accel_s,
    dag_verified_s,
) = sys.argv[1:16]

payload = {
    "timestamp_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
    "version": version,
    "git_sha": git_sha,
    "build_date": build_date,
    "ci": ci_s.lower() == "true",
    "go_version": go_ver,
    "host_goos": host_goos,
    "host_goarch": host_goarch,
    "gotoolchain": go_toolchain,
    "goproxy": go_proxy,
    "golangci_lint_version": golangci_ver,
    "golangci_lint_status": "pending",
    "python_version": python_ver,
    "platform": platform.platform(),
    "cpu_only_verified": cpu_only_s == "true",
    "detected_accelerators": [x for x in detected_accel_s.split() if x],
    "dag_verified": dag_verified_s == "true",
}
Path(out_path).write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
PY

if [ "${stage0_rc}" -eq 0 ]; then
    stage0_detail="Go toolchain provenance recorded, go mod verify passed, package DAG verified"
else
    stage0_detail="Stage 0 failures:${stage0_failures}"
fi
t1="$(now_sec)"
record_stage "stage_0" "Toolchain Provenance, go mod verify & Package DAG" "${stage0_rc}" "$(elapsed_sec "${t0}" "${t1}")" "${stage0_detail}"

# ------------------------------------------------------------------
# Stage 1: Format & Static Analysis (gofmt, go vet, golangci-lint)
# ------------------------------------------------------------------
echo "[Stage 1] Running gofmt, go vet, and golangci-lint..."
t0="$(now_sec)"
stage1_rc=0
stage1_failures=""
golangci_status="not_installed_local_skip"

unformatted="$(find . -name '*.go' \
    -not -path './.git/*' \
    -not -path './build/*' \
    -not -path './reports/*' \
    -not -path './vendor/*' \
    -exec gofmt -l {} + 2>/dev/null || true)"
if [ -n "${unformatted}" ]; then
    stage1_rc=1
    stage1_failures="${stage1_failures} gofmt(unformatted_files)"
    printf 'Unformatted Go files:\n%s\n' "${unformatted}" >&2
fi

go vet ./...
vet_rc=$?
if [ "${vet_rc}" -ne 0 ]; then
    stage1_rc=1
    stage1_failures="${stage1_failures} go_vet(rc=${vet_rc})"
fi

if command -v golangci-lint >/dev/null 2>&1; then
    gl_major="$(golangci-lint version --short 2>/dev/null | sed 's/^v//' | cut -d. -f1 || echo 0)"
    if [ "${gl_major}" = "2" ]; then
        golangci-lint run \
            --output.text.path=stdout \
            --output.json.path=reports/golangci_lint.json \
            ./...
        gl_rc=$?
        if [ "${gl_rc}" -eq 0 ]; then
            golangci_status="pass"
        else
            stage1_rc=1
            golangci_status="fail"
            stage1_failures="${stage1_failures} golangci-lint(rc=${gl_rc})"
        fi
    else
        stage1_rc=1
        golangci_status="unsupported_v${gl_major}"
        stage1_failures="${stage1_failures} golangci-lint(requires_v2_found_v${gl_major})"
        echo "ERROR: .golangci.yml requires golangci-lint v2.x (found major v${gl_major})" >&2
    fi
else
    if [ "${REQUIRE_GOLANGCI_LINT}" = "true" ]; then
        stage1_rc=1
        golangci_status="missing_required_in_ci"
        stage1_failures="${stage1_failures} golangci-lint(missing_in_ci)"
        echo "ERROR: golangci-lint is required when CI=true or REQUIRE_GOLANGCI_LINT=true" >&2
    else
        golangci_status="not_installed_local_skip"
        echo "  [info] golangci-lint not installed locally (skipped; strictly enforced in CI)"
    fi
fi

python3 - "${PROVENANCE_JSON}" "${golangci_status}" <<'PY'
import json
import sys
from pathlib import Path

p = Path(sys.argv[1])
if p.is_file():
    data = json.loads(p.read_text(encoding="utf-8"))
    data["golangci_lint_status"] = sys.argv[2]
    p.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
PY

if [ "${stage1_rc}" -eq 0 ]; then
    stage1_detail="gofmt & go vet passed; golangci-lint=${golangci_status}"
else
    stage1_detail="Static analysis failures:${stage1_failures}"
fi
t1="$(now_sec)"
record_stage "stage_1" "Format & Static Analysis (gofmt / go vet / golangci-lint)" "${stage1_rc}" "$(elapsed_sec "${t0}" "${t1}")" "${stage1_detail}"

# ------------------------------------------------------------------
# Stage 2: Full Race-Enabled Test Suite (CGO_ENABLED=1 go test -race)
# ------------------------------------------------------------------
echo "[Stage 2] Running race-enabled Go test suite (CGO_ENABLED=1 go test -race)..."
t0="$(now_sec)"
CGO_ENABLED=1 go test -race -v -count=1 -json ./... > "${GO_TEST_JSONL}" 2> "${GO_TEST_STDERR}"
stage2_rc=$?

test_summary_line="$(python3 - "${GO_TEST_JSONL}" <<'PY'
import json
import sys
from pathlib import Path

REQUIRED_E2E = (
    "TestE2E_KVPrefixAffinity",
    "TestE2E_AntiThunderingHerd",
    "TestE2E_100StreamSSEIntegrity",
    "TestE2E_ZombieGPUTBTCircuitBreaker",
    "TestE2E_CanaryAutoRollback",
    "TestE2E_CrossVendorPhysicalGuards",
)

p = Path(sys.argv[1])
top_pass = top_fail = top_skip = sub_pass = sub_fail = sub_skip = pkg_fail = build_fail = 0
passed_top_names = set()
if p.is_file():
    for raw in p.read_text(encoding="utf-8").splitlines():
        raw = raw.strip()
        if not raw:
            continue
        try:
            ev = json.loads(raw)
        except json.JSONDecodeError:
            continue
        action = ev.get("Action")
        test_name = ev.get("Test")
        if action == "build-fail":
            build_fail += 1
        elif isinstance(test_name, str) and test_name:
            is_sub = "/" in test_name
            if action == "pass":
                if is_sub:
                    sub_pass += 1
                else:
                    top_pass += 1
                    passed_top_names.add(test_name)
            elif action == "fail":
                if is_sub:
                    sub_fail += 1
                else:
                    top_fail += 1
            elif action == "skip":
                if is_sub:
                    sub_skip += 1
                else:
                    top_skip += 1
        elif action == "fail":
            pkg_fail += 1

missing_e2e = [name for name in REQUIRED_E2E if name not in passed_top_names]
print(
    f"top_passed={top_pass} subtests_passed={sub_pass} failed={top_fail + sub_fail} "
    f"skipped={top_skip + sub_skip} pkg_failed={pkg_fail} build_failed={build_fail} "
    f"required_e2e={len(REQUIRED_E2E) - len(missing_e2e)}/{len(REQUIRED_E2E)}"
)
if (
    top_pass == 0
    or top_fail > 0
    or sub_fail > 0
    or top_skip > 0
    or sub_skip > 0
    or pkg_fail > 0
    or build_fail > 0
    or missing_e2e
):
    sys.exit(2)
PY
)"
parse_rc=$?
if [ "${stage2_rc}" -ne 0 ]; then
    stage2_detail="go test -race failed (rc=${stage2_rc}; ${test_summary_line})"
    cat "${GO_TEST_STDERR}" >&2 || true
elif [ "${parse_rc}" -ne 0 ]; then
    stage2_rc=1
    stage2_detail="go test -race anti-false-pass guard failed (${test_summary_line})"
else
    stage2_detail="go test -race passed (${test_summary_line})"
fi
t1="$(now_sec)"
record_stage "stage_2" "Race-Enabled Test Suite & 6-Scenario SSE Harness" "${stage2_rc}" "$(elapsed_sec "${t0}" "${t1}")" "${stage2_detail}"

# ------------------------------------------------------------------
# Stage 3: Static Cross-Compile (CGO_ENABLED=0) + ELF64 Audit + SHA256SUMS
# ------------------------------------------------------------------
echo "[Stage 3] Cross-compiling static CGO_ENABLED=0 binaries (linux/amd64, linux/arm64, host)..."
t0="$(now_sec)"
stage3_rc=0
stage3_failures=""

LDFLAGS="-s -w -X github.com/vantbhp/magic-box-mesh/internal/version.Version=${VERSION} -X github.com/vantbhp/magic-box-mesh/internal/version.Commit=${GIT_SHA} -X github.com/vantbhp/magic-box-mesh/internal/version.BuildDate=${BUILD_DATE}"

for target in "linux/amd64" "linux/arm64"; do
    t_os="${target%/*}"
    t_arch="${target#*/}"
    out_bin="build/magic-box-mesh-${t_os}-${t_arch}"
    echo "  -> Building ${out_bin} (CGO_ENABLED=0 GOOS=${t_os} GOARCH=${t_arch})"
    CGO_ENABLED=0 GOOS="${t_os}" GOARCH="${t_arch}" \
        go build -trimpath -buildvcs=false -ldflags="${LDFLAGS}" \
        -o "${out_bin}" ./cmd/magic-box-mesh
    b_rc=$?
    if [ "${b_rc}" -ne 0 ]; then
        stage3_rc=1
        stage3_failures="${stage3_failures} build_${t_os}_${t_arch}(rc=${b_rc})"
    fi
done

HOST_BIN="build/magic-box-mesh-host"
if [ "${host_goos}" = "linux" ] && [ "${host_goarch}" = "amd64" ] && [ -f "build/magic-box-mesh-linux-amd64" ]; then
    cp "build/magic-box-mesh-linux-amd64" "${HOST_BIN}"
    chmod +x "${HOST_BIN}"
elif [ "${host_goos}" = "linux" ] && [ "${host_goarch}" = "arm64" ] && [ -f "build/magic-box-mesh-linux-arm64" ]; then
    cp "build/magic-box-mesh-linux-arm64" "${HOST_BIN}"
    chmod +x "${HOST_BIN}"
else
    echo "  -> Building host smoke binary ${HOST_BIN} (CGO_ENABLED=0 GOOS=${host_goos} GOARCH=${host_goarch})"
    CGO_ENABLED=0 GOOS="${host_goos}" GOARCH="${host_goarch}" \
        go build -trimpath -buildvcs=false -ldflags="${LDFLAGS}" \
        -o "${HOST_BIN}" ./cmd/magic-box-mesh
    hb_rc=$?
    if [ "${hb_rc}" -ne 0 ]; then
        stage3_rc=1
        stage3_failures="${stage3_failures} build_host_${host_goos}_${host_goarch}(rc=${hb_rc})"
    fi
fi

# Audit Linux ELF64 binaries for exact ISA, 0 PT_INTERP, 0 PT_DYNAMIC, >0 PT_LOAD + emit build/SHA256SUMS
python3 - "${BINARY_AUDIT_JSON}" "build/SHA256SUMS" <<'PY'
import hashlib
import json
import shutil
import struct
import subprocess
import sys
from pathlib import Path

audit_out = Path(sys.argv[1])
sums_out = Path(sys.argv[2])

TARGETS = [
    ("linux/amd64", Path("build/magic-box-mesh-linux-amd64"), 62, "EM_X86_64"),
    ("linux/arm64", Path("build/magic-box-mesh-linux-arm64"), 183, "EM_AARCH64"),
]
PT_LOAD = 1
PT_DYNAMIC = 2
PT_INTERP = 3

file_cmd = shutil.which("file")
records = []
sum_lines = []
all_ok = True

for target, bin_path, expected_machine, expected_machine_name in TARGETS:
    if not bin_path.is_file():
        all_ok = False
        records.append({
            "target": target,
            "path": bin_path.as_posix(),
            "exists": False,
            "static_verified": False,
            "error": "binary missing",
        })
        continue

    data = bin_path.read_bytes()
    size_bytes = len(data)
    sha256_hex = hashlib.sha256(data).hexdigest()
    sum_lines.append(f"{sha256_hex}  {bin_path.name}")

    error = None
    elf_class = None
    e_machine = None
    pt_load = 0
    pt_dynamic = 0
    pt_interp = 0
    static_ok = False

    if size_bytes < 64 or data[:4] != b"\x7fELF":
        error = "not an ELF binary"
    else:
        elf_class = data[4]
        ei_data = data[5]
        if elf_class != 2 or ei_data != 1:
            error = f"unexpected ELF class/endianness ({elf_class}/{ei_data})"
        else:
            (
                _e_type,
                e_machine,
                _e_version,
                _e_entry,
                e_phoff,
                _e_shoff,
                _e_flags,
                _e_ehsize,
                e_phentsize,
                e_phnum,
            ) = struct.unpack_from("<HHIQQQIHHH", data, 16)
            for idx in range(e_phnum):
                off = e_phoff + idx * e_phentsize
                if off + 4 > size_bytes:
                    error = "truncated ELF program header table"
                    break
                (p_type,) = struct.unpack_from("<I", data, off)
                if p_type == PT_LOAD:
                    pt_load += 1
                elif p_type == PT_DYNAMIC:
                    pt_dynamic += 1
                elif p_type == PT_INTERP:
                    pt_interp += 1

            if error is None:
                if e_machine != expected_machine:
                    error = f"e_machine mismatch: got {e_machine}, expected {expected_machine} ({expected_machine_name})"
                elif pt_interp != 0:
                    error = f"dynamic linker PT_INTERP found ({pt_interp})"
                elif pt_dynamic != 0:
                    error = f"dynamic section PT_DYNAMIC found ({pt_dynamic})"
                elif pt_load == 0:
                    error = "no PT_LOAD segments found"
                else:
                    static_ok = True

    file_desc = "file_cmd_unavailable"
    if file_cmd:
        proc = subprocess.run([file_cmd, "-b", str(bin_path)], capture_output=True, text=True, check=False)
        if proc.returncode == 0:
            file_desc = proc.stdout.strip()

    if not static_ok:
        all_ok = False

    records.append({
        "target": target,
        "path": bin_path.as_posix(),
        "exists": True,
        "size_bytes": size_bytes,
        "sha256": sha256_hex,
        "elf_machine": expected_machine_name if e_machine == expected_machine else str(e_machine),
        "pt_load_count": pt_load,
        "pt_dynamic_count": pt_dynamic,
        "pt_interp_count": pt_interp,
        "static_verified": static_ok,
        "file_output": file_desc,
        "error": error,
    })

sums_out.write_text("\n".join(sum_lines) + ("\n" if sum_lines else ""), encoding="utf-8")

sums_verified = len(sum_lines) == len(TARGETS)
for line in sum_lines:
    expected_hash, fname = line.split("  ", 1)
    actual_hash = hashlib.sha256((Path("build") / fname).read_bytes()).hexdigest()
    if actual_hash != expected_hash:
        sums_verified = False
        all_ok = False

audit_out.write_text(
    json.dumps(
        {
            "binaries": records,
            "sha256sums_path": sums_out.as_posix(),
            "sha256sums_verified": sums_verified,
            "all_static_verified": all_ok and sums_verified,
        },
        indent=2,
    )
    + "\n",
    encoding="utf-8",
)
sys.exit(0 if (all_ok and sums_verified) else 1)
PY
elf_rc=$?
if [ "${elf_rc}" -ne 0 ]; then
    stage3_rc=1
    stage3_failures="${stage3_failures} static_elf_audit(rc=${elf_rc})"
fi

if [ "${stage3_rc}" -eq 0 ]; then
    stage3_detail="linux/amd64 & linux/arm64 CGO_ENABLED=0 static ELF verified (0 PT_INTERP, 0 PT_DYNAMIC) + build/SHA256SUMS"
else
    stage3_detail="Cross-compile / static audit failures:${stage3_failures}"
fi
t1="$(now_sec)"
record_stage "stage_3" "Static Cross-Compile (CGO_ENABLED=0) & ELF64 Audit" "${stage3_rc}" "$(elapsed_sec "${t0}" "${t1}")" "${stage3_detail}"

# ------------------------------------------------------------------
# Stage 4: Compiled Binary CLI E2E Smoke Tests (3 Presets + Negative Guards)
# ------------------------------------------------------------------
echo "[Stage 4] Running compiled binary CLI E2E smoke tests (${HOST_BIN})..."
t0="$(now_sec)"
stage4_rc=0

python3 - "${HOST_BIN}" "${VERSION}" "${CLI_E2E_JSON}" <<'PY'
import json
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Callable

host_bin = Path(sys.argv[1])
expected_version = sys.argv[2]
out_path = Path(sys.argv[3])

EXPECTED_PRESETS = {
    "flamo_heterogeneous_3vendor.yaml",
    "brev_b300_h100nvl_tiered.yaml",
    "canary_surgical_patch.yaml",
}

cases: list[dict[str, Any]] = []


def run_case(
    case_id: str,
    cmd: list[str],
    expect_exit: int = 0,
    check_json: bool = False,
    must_contain: str | None = None,
    json_validator: Callable[[Any], str | None] | None = None,
    emit_dir: Path | None = None,
) -> bool:
    t0 = time.monotonic()
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    dur = round(max(0.0, time.monotonic() - t0), 3)
    rc_ok = proc.returncode == expect_exit
    extra_ok = True
    note = ""
    parsed_json: Any = None

    if rc_ok and check_json:
        try:
            parsed_json = json.loads(proc.stdout)
        except json.JSONDecodeError as exc:
            extra_ok = False
            note = f"invalid JSON stdout: {exc}"

    if rc_ok and extra_ok and json_validator is not None:
        err_msg = json_validator(parsed_json)
        if err_msg:
            extra_ok = False
            note = err_msg

    if rc_ok and extra_ok and must_contain:
        combined = proc.stdout + "\n" + proc.stderr
        if must_contain not in combined:
            extra_ok = False
            note = f"output missing expected substring '{must_contain}'"

    if rc_ok and extra_ok and emit_dir is not None:
        emit_errors: list[str] = []
        manifest_path = emit_dir / "emit_manifest.json"
        if not manifest_path.is_file() or manifest_path.stat().st_size == 0:
            emit_errors.append("missing or empty emit_manifest.json")
        else:
            try:
                json.loads(manifest_path.read_text(encoding="utf-8"))
            except json.JSONDecodeError as exc:
                emit_errors.append(f"invalid emit_manifest.json: {exc}")

        compose_path = emit_dir / "docker-compose.mesh.yml"
        if not compose_path.is_file() or compose_path.stat().st_size == 0:
            emit_errors.append("missing or empty docker-compose.mesh.yml")
        else:
            compose_text = compose_path.read_text(encoding="utf-8")
            if "healthcheck" not in compose_text:
                emit_errors.append("docker-compose.mesh.yml missing healthcheck")
            if "CMD-SHELL" in compose_text:
                emit_errors.append("docker-compose.mesh.yml contains forbidden CMD-SHELL")
            if re.search(r"\bcurl\b", compose_text):
                emit_errors.append("docker-compose.mesh.yml contains forbidden curl")
            if re.search(r"\bwget\b", compose_text):
                emit_errors.append("docker-compose.mesh.yml contains forbidden wget")
            if (
                '"8080:8080"' in compose_text
                or "'8080:8080'" in compose_text
                or re.search(r"^\s*-\s*8080:8080\b", compose_text, re.MULTILINE)
                or re.search(r"0\.0\.0\.0:\d+:\d+", compose_text)
            ):
                emit_errors.append("docker-compose.mesh.yml contains forbidden wildcard port bind")

        deploy_ssh_path = emit_dir / "deploy_ssh.sh"
        if not deploy_ssh_path.is_file() or deploy_ssh_path.stat().st_size == 0:
            emit_errors.append("missing or empty deploy_ssh.sh")
        for sh_file in sorted(emit_dir.rglob("*.sh")):
            sh_text = sh_file.read_text(encoding="utf-8")
            if "StrictHostKeyChecking=no" in sh_text:
                emit_errors.append(f"{sh_file.name} contains forbidden StrictHostKeyChecking=no")

        if emit_errors:
            extra_ok = False
            note = "; ".join(emit_errors)
        else:
            files = [p for p in emit_dir.rglob("*") if p.is_file() and p.stat().st_size > 0]
            note = f"emitted {len(files)} verified artifact(s)"

    verified = rc_ok and extra_ok
    if not verified and not note:
        snippet = (proc.stderr or proc.stdout).strip().splitlines()[:2]
        note = (
            f"expected exit={expect_exit}, got {proc.returncode}"
            + (f" ({' | '.join(snippet)})" if snippet else "")
        )

    cases.append({
        "case_id": case_id,
        "command": " ".join(cmd),
        "expect_zero": expect_exit == 0,
        "expect_exit": expect_exit,
        "exit_code": proc.returncode,
        "duration_sec": dur,
        "verified": verified,
        "status": "PASS" if verified else "FAIL",
        "detail": note,
    })
    return verified


if not host_bin.is_file():
    out_path.write_text(
        json.dumps(
            {"cases": [], "total": 0, "passed": 0, "failed": 1, "error": f"missing binary: {host_bin}"},
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    sys.exit(1)

# 1. Version metadata check
run_case(
    "cli_version",
    [str(host_bin), "version"],
    expect_exit=0,
    must_contain=expected_version,
)

# 2. All 3 flagship presets under configs/meshes/*.yaml
presets = sorted(Path("configs/meshes").glob("*.yaml"))
found_names = {p.name for p in presets}
if len(presets) != 3 or found_names != EXPECTED_PRESETS:
    cases.append({
        "case_id": "preset_count_guard",
        "command": "glob configs/meshes/*.yaml",
        "expect_zero": True,
        "expect_exit": 0,
        "exit_code": 1,
        "duration_sec": 0.0,
        "verified": False,
        "status": "FAIL",
        "detail": (
            f"expected exact 3 presets {sorted(EXPECTED_PRESETS)} under configs/meshes/, "
            f"found {len(presets)}: {sorted(found_names)}"
        ),
    })
else:
    emit_root = Path("build/e2e_emit")
    if emit_root.exists():
        shutil.rmtree(emit_root)

    def _check_plan_feasible(obj: Any) -> str | None:
        if not isinstance(obj, dict):
            return "plan output is not a JSON object"
        data = obj.get("data")
        if not isinstance(data, dict) or data.get("feasible") is not True:
            return f"expected data.feasible == true, got {data.get('feasible') if isinstance(data, dict) else type(data).__name__}"
        return None

    def _check_doctor_pass(obj: Any) -> str | None:
        if not isinstance(obj, dict):
            return "doctor output is not a JSON object"
        if obj.get("status") != "PASS":
            return f"expected status == 'PASS', got {obj.get('status')!r}"
        return None

    for preset in presets:
        stem = preset.stem
        emit_dir = emit_root / stem
        run_case(
            f"validate_{stem}",
            [str(host_bin), "validate", "--mesh", str(preset), "--strict", "--json"],
            expect_exit=0,
            check_json=True,
        )
        run_case(
            f"plan_strict_{stem}",
            [str(host_bin), "plan", "--mesh", str(preset), "--strict", "--json"],
            expect_exit=0,
            check_json=True,
            json_validator=_check_plan_feasible,
        )
        run_case(
            f"emit_{stem}",
            [str(host_bin), "emit", "--mesh", str(preset), "--out-dir", str(emit_dir), "--format", "all", "--json"],
            expect_exit=0,
            check_json=True,
            emit_dir=emit_dir,
        )
        run_case(
            f"doctor_mock_{stem}",
            [str(host_bin), "doctor", "--mesh", str(preset), "--mock-env", "mixed_3vendor_healthy", "--json"],
            expect_exit=0,
            check_json=True,
            json_validator=_check_doctor_pass,
        )

# 3. Negative security & topology guards (MUST exit 1)
neg_cases = [
    (
        "neg_cross_vendor_collective_validate",
        Path("tests/fixtures/negative_cross_vendor_collective.yaml"),
        [str(host_bin), "validate", "--mesh", "tests/fixtures/negative_cross_vendor_collective.yaml", "--json"],
    ),
    (
        "neg_public_bind_validate",
        Path("tests/fixtures/negative_public_bind.yaml"),
        [str(host_bin), "validate", "--mesh", "tests/fixtures/negative_public_bind.yaml", "--json"],
    ),
    (
        "neg_doctor_public_bind_violation",
        Path("configs/meshes/flamo_heterogeneous_3vendor.yaml"),
        [
            str(host_bin),
            "doctor",
            "--mesh",
            "configs/meshes/flamo_heterogeneous_3vendor.yaml",
            "--mock-env",
            "public_bind_violation",
            "--json",
        ],
    ),
]

for case_id, req_file, cmd in neg_cases:
    if not req_file.is_file():
        cases.append({
            "case_id": case_id,
            "command": " ".join(cmd),
            "expect_zero": False,
            "expect_exit": 1,
            "exit_code": -1,
            "duration_sec": 0.0,
            "verified": False,
            "status": "FAIL",
            "detail": f"missing required fixture: {req_file}",
        })
    else:
        run_case(case_id, cmd, expect_exit=1, check_json=True)

passed = sum(1 for c in cases if c["verified"])
failed = len(cases) - passed
out_path.write_text(
    json.dumps({"cases": cases, "total": len(cases), "passed": passed, "failed": failed}, indent=2) + "\n",
    encoding="utf-8",
)
print(f"CLI E2E: {passed}/{len(cases)} passed, {failed} failed")
sys.exit(0 if failed == 0 and len(cases) > 0 else 1)
PY
stage4_rc=$?
stage4_detail="$(python3 - "${CLI_E2E_JSON}" <<'PY'
import json
import sys
from pathlib import Path

d = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
print(f"{d.get('passed', 0)}/{d.get('total', 0)} CLI E2E cases passed (failed={d.get('failed', 0)})")
PY
)"
t1="$(now_sec)"
record_stage "stage_4" "Compiled Binary CLI E2E Smoke & Negative Guards" "${stage4_rc}" "$(elapsed_sec "${t0}" "${t1}")" "${stage4_detail}"

# ------------------------------------------------------------------
# Stage 5: Repo Hygiene (anti_mockup_check.py, check_spdx.py, check_clean_room.py)
# ------------------------------------------------------------------
echo "[Stage 5] Running repository hygiene checks (anti-mockup, Apache-2.0 SPDX, clean-room)..."
t0="$(now_sec)"
stage5_rc=0
stage5_failures=""

python3 scripts/anti_mockup_check.py
am_rc=$?
if [ "${am_rc}" -ne 0 ]; then
    stage5_rc=1
    stage5_failures="${stage5_failures} anti_mockup(rc=${am_rc})"
fi

python3 scripts/check_spdx.py
spdx_rc=$?
if [ "${spdx_rc}" -ne 0 ]; then
    stage5_rc=1
    stage5_failures="${stage5_failures} check_spdx(rc=${spdx_rc})"
fi

python3 scripts/check_clean_room.py
cr_rc=$?
if [ "${cr_rc}" -ne 0 ]; then
    stage5_rc=1
    stage5_failures="${stage5_failures} check_clean_room(rc=${cr_rc})"
fi

if [ "${stage5_rc}" -eq 0 ]; then
    stage5_detail="anti_mockup_check.py, check_spdx.py, and check_clean_room.py passed with 0 violations"
else
    stage5_detail="Repo hygiene failures:${stage5_failures}"
fi
t1="$(now_sec)"
record_stage "stage_5" "Repo Hygiene (Anti-Mockup / Secrets / SPDX / Clean-Room)" "${stage5_rc}" "$(elapsed_sec "${t0}" "${t1}")" "${stage5_detail}"

# ------------------------------------------------------------------
# Stage 6: Deterministic Gate-1 JSON & Markdown Report Generation
# ------------------------------------------------------------------
echo "[Stage 6] Generating reports/gate1_report.json and reports/gate1_summary.md..."
python3 scripts/generate_gate1_report.py --reports-dir reports
stage6_rc=$?
if [ "${stage6_rc}" -ne 0 ]; then
    overall_rc=1
fi

echo "=================================================================="
if [ "${overall_rc}" -eq 0 ]; then
    echo " magic-box-mesh Gate-1 CPU-Only Go Verification: PASS (exit 0)"
else
    echo " magic-box-mesh Gate-1 CPU-Only Go Verification: FAIL (exit ${overall_rc})"
fi
echo "=================================================================="

exit "${overall_rc}"
