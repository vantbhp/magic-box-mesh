#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Generate deterministic Gate-1 JSON report and GitHub Step Summary Markdown from real Go CI artifacts."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, cast

REQUIRED_BINARY_TARGETS: tuple[str, ...] = ("linux/amd64", "linux/arm64")
REQUIRED_STAGES: tuple[str, ...] = (
    "stage_0",
    "stage_1",
    "stage_2",
    "stage_3",
    "stage_4",
    "stage_5",
)
REQUIRED_E2E_TESTS: tuple[str, ...] = (
    "TestE2E_KVPrefixAffinity",
    "TestE2E_AntiThunderingHerd",
    "TestE2E_100StreamSSEIntegrity",
    "TestE2E_ZombieGPUTBTCircuitBreaker",
    "TestE2E_CanaryAutoRollback",
    "TestE2E_CrossVendorPhysicalGuards",
)


def _load_json_file(path: Path) -> Any:
    if not path.is_file():
        return None
    raw_text = path.read_text(encoding="utf-8").strip()
    if not raw_text:
        return None
    try:
        return json.loads(raw_text)
    except json.JSONDecodeError:
        return None


def _load_stage_results(reports_dir: Path) -> list[dict[str, Any]]:
    jsonl_path = reports_dir / "stage_results.jsonl"
    if not jsonl_path.is_file():
        return []
    stages: list[dict[str, Any]] = []
    for raw_line in jsonl_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line:
            continue
        try:
            item = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(item, dict):
            stages.append(cast(dict[str, Any], item))
    return stages


def _parse_go_test_jsonl(jsonl_path: Path) -> dict[str, Any]:
    e2e_status: dict[str, str] = {name: "MISSING" for name in REQUIRED_E2E_TESTS}
    if not jsonl_path.is_file():
        return {
            "available": False,
            "packages_passed": 0,
            "packages_failed": 0,
            "packages_skipped": 0,
            "build_failures": 0,
            "top_level_passed": 0,
            "top_level_failed": 0,
            "top_level_skipped": 0,
            "subtests_passed": 0,
            "subtests_failed": 0,
            "subtests_skipped": 0,
            "total_elapsed_sec": 0.0,
            "required_e2e_tests": e2e_status,
            "all_required_e2e_passed": False,
            "packages": [],
        }

    pkg_map: dict[str, dict[str, Any]] = {}
    packages_passed = 0
    packages_failed = 0
    packages_skipped = 0
    build_failures = 0
    top_passed = 0
    top_failed = 0
    top_skipped = 0
    sub_passed = 0
    sub_failed = 0
    sub_skipped = 0
    total_elapsed = 0.0

    for raw_line in jsonl_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line:
            continue
        try:
            ev = json.loads(line)
        except json.JSONDecodeError:
            continue
        if not isinstance(ev, dict):
            continue

        action = str(ev.get("Action", ""))
        pkg = str(ev.get("Package", "<unknown>"))
        test_name = ev.get("Test")
        elapsed = ev.get("Elapsed")

        pkg_rec = pkg_map.setdefault(
            pkg,
            {
                "package": pkg,
                "status": "UNKNOWN",
                "top_passed": 0,
                "top_failed": 0,
                "top_skipped": 0,
                "subtests_passed": 0,
                "subtests_failed": 0,
                "subtests_skipped": 0,
                "elapsed_sec": 0.0,
            },
        )

        if action == "build-fail":
            build_failures += 1
            pkg_rec["status"] = "BUILD_FAIL"
            continue

        if isinstance(test_name, str) and test_name:
            is_sub = "/" in test_name
            if action == "pass":
                if is_sub:
                    sub_passed += 1
                    pkg_rec["subtests_passed"] += 1
                else:
                    top_passed += 1
                    pkg_rec["top_passed"] += 1
                    if test_name in e2e_status and e2e_status[test_name] != "FAIL":
                        e2e_status[test_name] = "PASS"
            elif action == "fail":
                if is_sub:
                    sub_failed += 1
                    pkg_rec["subtests_failed"] += 1
                else:
                    top_failed += 1
                    pkg_rec["top_failed"] += 1
                    if test_name in e2e_status:
                        e2e_status[test_name] = "FAIL"
            elif action == "skip":
                if is_sub:
                    sub_skipped += 1
                    pkg_rec["subtests_skipped"] += 1
                else:
                    top_skipped += 1
                    pkg_rec["top_skipped"] += 1
                    if test_name in e2e_status and e2e_status[test_name] != "FAIL":
                        e2e_status[test_name] = "SKIP"
        else:
            if action == "pass":
                packages_passed += 1
                pkg_rec["status"] = "PASS"
                if isinstance(elapsed, (int, float)):
                    pkg_rec["elapsed_sec"] = round(float(elapsed), 3)
                    total_elapsed += float(elapsed)
            elif action == "fail":
                packages_failed += 1
                pkg_rec["status"] = "FAIL"
                if isinstance(elapsed, (int, float)):
                    pkg_rec["elapsed_sec"] = round(float(elapsed), 3)
                    total_elapsed += float(elapsed)
            elif action == "skip":
                packages_skipped += 1
                pkg_rec["status"] = "SKIP"

    packages = sorted(pkg_map.values(), key=lambda x: str(x["package"]))
    all_e2e_passed = all(e2e_status[name] == "PASS" for name in REQUIRED_E2E_TESTS)
    return {
        "available": True,
        "packages_passed": packages_passed,
        "packages_failed": packages_failed,
        "packages_skipped": packages_skipped,
        "build_failures": build_failures,
        "top_level_passed": top_passed,
        "top_level_failed": top_failed,
        "top_level_skipped": top_skipped,
        "subtests_passed": sub_passed,
        "subtests_failed": sub_failed,
        "subtests_skipped": sub_skipped,
        "total_elapsed_sec": round(total_elapsed, 3),
        "required_e2e_tests": e2e_status,
        "all_required_e2e_passed": all_e2e_passed,
        "packages": packages,
    }


def _collect_binary_audit(reports_dir: Path) -> dict[str, Any]:
    raw = _load_json_file(reports_dir / "binary_audit.json")
    if not isinstance(raw, dict):
        return {
            "available": False,
            "all_static_verified": False,
            "sha256sums_path": "build/SHA256SUMS",
            "sha256sums_verified": False,
            "artifacts": [],
        }
    artifacts_raw = raw.get("binaries", [])
    artifacts = (
        [cast(dict[str, Any], item) for item in artifacts_raw if isinstance(item, dict)]
        if isinstance(artifacts_raw, list)
        else []
    )
    verified_targets: set[str] = set()
    for art in artifacts:
        if (
            art.get("static_verified") is True
            and art.get("pt_interp_count") == 0
            and art.get("pt_dynamic_count") == 0
            and isinstance(art.get("pt_load_count"), int)
            and int(art["pt_load_count"]) > 0
        ):
            verified_targets.add(str(art.get("target", "")))

    required_ok = all(t in verified_targets for t in REQUIRED_BINARY_TARGETS)
    all_static = (
        bool(raw.get("all_static_verified"))
        and bool(raw.get("sha256sums_verified"))
        and required_ok
    )
    return {
        "available": True,
        "all_static_verified": all_static,
        "sha256sums_path": str(raw.get("sha256sums_path", "build/SHA256SUMS")),
        "sha256sums_verified": bool(raw.get("sha256sums_verified")),
        "artifacts": artifacts,
    }


def _collect_cli_e2e(reports_dir: Path) -> dict[str, Any]:
    raw = _load_json_file(reports_dir / "cli_e2e_results.json")
    if not isinstance(raw, dict):
        return {
            "available": False,
            "total": 0,
            "passed": 0,
            "failed": 0,
            "cases": [],
        }
    cases_raw = raw.get("cases", [])
    cases = (
        [cast(dict[str, Any], item) for item in cases_raw if isinstance(item, dict)]
        if isinstance(cases_raw, list)
        else []
    )
    passed = sum(1 for c in cases if c.get("verified") is True)
    failed = len(cases) - passed
    return {
        "available": True,
        "total": len(cases),
        "passed": passed,
        "failed": failed,
        "cases": cases,
    }


def _fmt_bytes(val: Any) -> str:
    if not isinstance(val, int):
        return "-"
    return f"{val:,} ({val / (1024 * 1024):.2f} MiB)"


def build_gate1_report(reports_dir: Path) -> dict[str, Any]:
    """Assemble the deterministic Gate-1 report dict from real artifacts in reports_dir."""
    prov_raw = _load_json_file(reports_dir / "provenance.json")
    provenance = cast(dict[str, Any], prov_raw) if isinstance(prov_raw, dict) else {}
    stages = _load_stage_results(reports_dir)
    go_tests = _parse_go_test_jsonl(reports_dir / "go_test.jsonl")
    binaries = _collect_binary_audit(reports_dir)
    cli_e2e = _collect_cli_e2e(reports_dir)

    failure_reasons: list[str] = []

    stage_by_id = {str(st.get("stage", "")): st for st in stages}
    missing_stages = [sid for sid in REQUIRED_STAGES if sid not in stage_by_id]
    if missing_stages:
        failure_reasons.append(f"missing required stage records: {missing_stages}")
    failed_stages = [
        str(st.get("stage", "?"))
        for st in stages
        if st.get("status") != "PASS" or int(st.get("exit_code", 1)) != 0
    ]
    if failed_stages:
        failure_reasons.append(f"failed pipeline stages: {failed_stages}")

    if not go_tests["available"]:
        failure_reasons.append("go_test.jsonl missing or unreadable")
    else:
        if int(go_tests["build_failures"]) > 0:
            failure_reasons.append(f"go test build_failures={go_tests['build_failures']}")
        if int(go_tests["packages_failed"]) > 0:
            failure_reasons.append(f"go test packages_failed={go_tests['packages_failed']}")
        if int(go_tests["top_level_passed"]) == 0:
            failure_reasons.append("go test executed 0 passing top-level tests")
        if int(go_tests["top_level_failed"]) > 0 or int(go_tests["subtests_failed"]) > 0:
            failure_reasons.append(
                f"go test failures: top={go_tests['top_level_failed']}, subtests={go_tests['subtests_failed']}"
            )
        if int(go_tests["top_level_skipped"]) > 0 or int(go_tests["subtests_skipped"]) > 0:
            failure_reasons.append(
                f"anti-false-pass violation: skipped tests detected (top={go_tests['top_level_skipped']}, subtests={go_tests['subtests_skipped']})"
            )
        if not go_tests["all_required_e2e_passed"]:
            bad_e2e = {
                k: v
                for k, v in cast(dict[str, str], go_tests["required_e2e_tests"]).items()
                if v != "PASS"
            }
            failure_reasons.append(f"required E2E scenarios not all PASS: {bad_e2e}")

    if not binaries["available"] or not binaries["all_static_verified"]:
        failure_reasons.append("static ELF64 binary audit (linux/amd64 & linux/arm64) or SHA256SUMS not verified")

    if not cli_e2e["available"] or int(cli_e2e["total"]) == 0 or int(cli_e2e["failed"]) > 0:
        failure_reasons.append(
            f"CLI E2E verification incomplete/failed (passed={cli_e2e['passed']}, total={cli_e2e['total']}, failed={cli_e2e['failed']})"
        )

    overall_pass = len(failure_reasons) == 0

    return {
        "schema_version": "1.0",
        "gate": "gate1_cpu_only_go",
        "overall_status": "PASS" if overall_pass else "FAIL",
        "failure_reasons": failure_reasons,
        "provenance": provenance,
        "stages": stages,
        "go_tests": go_tests,
        "binaries": binaries,
        "cli_e2e": cli_e2e,
        "verification_boundary": {
            "verified_in_gate1_cpu_only": [
                "Pure Go (CGO_ENABLED=0) reproducible cross-compilation to static linux/amd64 and linux/arm64 ELF64 binaries",
                "ELF64 Program Header static audit (0 PT_INTERP, 0 PT_DYNAMIC, exact EM_X86_64/EM_AARCH64) & SHA256SUMS manifest",
                "Package DAG acyclicity, format & static analysis (gofmt, go vet, golangci-lint v2 in CI), Apache-2.0 SPDX, clean-room provenance & anti-mockup/secret scan",
                "Race-enabled Go test suite (CGO_ENABLED=1 go test -race) with zero skipped tests and all 6 required E2E SSE/routing/breaker/canary/guard scenarios passing",
                "Compiled binary CLI E2E smoke tests across all 3 flagship presets under configs/meshes/*.yaml (validate, plan --strict, emit, doctor --mock-env) plus negative cross-vendor collective and public-bind rejection guards",
            ],
            "deferred_to_gate2_multi_vendor_silicon": [
                "Live heterogeneous multi-vendor serving across physical NVIDIA (cuda-magic-box), AMD Instinct (rocm-magic-box), AWS Trainium2 (nki-magic-box), and Google TPU nodes",
                "Live Tailscale WireGuard mesh tunnel provisioning, Tailnet ACL enforcement, MagicDNS resolution, and cross-site NAT traversal",
                "Measured physical tok/s, TTFT, TPOT, inter-node WAN/LAN latency, and sustained concurrency under real frontier weights",
                "Live host systemd / Docker Compose daemon deployment and hardware telemetry probes (nvidia-smi, amd-smi, neuron-ls)",
            ],
        },
    }


def render_gate1_markdown(report: dict[str, Any]) -> str:
    """Render deterministic Markdown summary for reports/gate1_summary.md and $GITHUB_STEP_SUMMARY."""
    prov = cast(dict[str, Any], report.get("provenance", {}))
    stages = cast(list[dict[str, Any]], report.get("stages", []))
    gt = cast(dict[str, Any], report.get("go_tests", {}))
    bins = cast(dict[str, Any], report.get("binaries", {}))
    e2e = cast(dict[str, Any], report.get("cli_e2e", {}))
    reasons = cast(list[str], report.get("failure_reasons", []))

    lines: list[str] = [
        f"# magic-box-mesh Gate-1 CPU-Only Go Verification — `{report['overall_status']}`",
        "",
    ]

    if reasons:
        lines.extend(["## Gate-1 Failure Reasons", ""])
        for r in reasons:
            lines.append(f"- {r}")
        lines.append("")

    lines.extend(
        [
            "## Toolchain Provenance (CPU-Only Runner)",
            "",
            f"- **Release Version:** `{prov.get('version', 'unknown')}`",
            f"- **Git SHA:** `{prov.get('git_sha', 'unknown')}`",
            f"- **Go Toolchain:** `{prov.get('go_version', 'unavailable')}` (`GOTOOLCHAIN={prov.get('gotoolchain', 'unknown')}`)",
            f"- **golangci-lint:** `{prov.get('golangci_lint_version', 'not_installed')}` (status: `{prov.get('golangci_lint_status', 'unknown')}`)",
            f"- **Python:** `{prov.get('python_version', 'unavailable')}`",
            f"- **Package DAG Verified:** `{prov.get('dag_verified', 'unverified')}`",
            f"- **CPU-Only Verified (Zero GPU/NPU/TPU Devices):** `{prov.get('cpu_only_verified', 'unverified')}`",
            "",
            "## Pipeline Stage Results",
            "",
            "| Stage | Name | Status | Exit Code | Duration (s) | Detail |",
            "| --- | --- | --- | ---: | ---: | --- |",
        ]
    )

    if stages:
        for st in stages:
            lines.append(
                f"| `{st.get('stage', '-')}` | {st.get('name', '-')} | "
                f"**{st.get('status', '-')}** | {st.get('exit_code', '-')} | "
                f"{st.get('duration_sec', '-')} | {st.get('detail', '-')} |"
            )
    else:
        lines.append("| - | No stage results recorded | **FAIL** | - | - | `stage_results.jsonl` missing |")

    lines.extend(["", "## Race-Enabled Go Test Suite (`CGO_ENABLED=1 go test -race`)", ""])
    if gt.get("available"):
        lines.extend(
            [
                "| Packages Passed | Packages Failed | Build Failures | Top Passed | Top Failed | Top Skipped | Subtests Passed | Subtests Failed | Subtests Skipped | Elapsed (s) |",
                "| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
                f"| {gt['packages_passed']} | {gt['packages_failed']} | {gt['build_failures']} | "
                f"{gt['top_level_passed']} | {gt['top_level_failed']} | {gt['top_level_skipped']} | "
                f"{gt['subtests_passed']} | {gt['subtests_failed']} | {gt['subtests_skipped']} | {gt['total_elapsed_sec']} |",
            ]
        )

        req_e2e = cast(dict[str, str], gt.get("required_e2e_tests", {}))
        lines.extend(
            [
                "",
                "### Required 6-Scenario E2E Matrix",
                "",
                "| E2E Scenario | Status |",
                "| --- | --- |",
            ]
        )
        for name in REQUIRED_E2E_TESTS:
            lines.append(f"| `{name}` | **{req_e2e.get(name, 'MISSING')}** |")

        pkg_rows = cast(list[dict[str, Any]], gt.get("packages", []))
        if pkg_rows:
            lines.extend(
                [
                    "",
                    "| Package | Status | Top Passed | Top Failed | Top Skipped | Subtests Passed | Subtests Failed | Subtests Skipped | Elapsed (s) |",
                    "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
                ]
            )
            for pkg in pkg_rows:
                lines.append(
                    f"| `{pkg['package']}` | **{pkg['status']}** | {pkg['top_passed']} | "
                    f"{pkg['top_failed']} | {pkg['top_skipped']} | {pkg['subtests_passed']} | "
                    f"{pkg['subtests_failed']} | {pkg.get('subtests_skipped', 0)} | {pkg['elapsed_sec']} |"
                )
    else:
        lines.append("_`reports/go_test.jsonl` was not generated._")

    lines.extend(
        [
            "",
            "## Static Cross-Compiled Binary Manifest (`CGO_ENABLED=0`)",
            "",
            "| Target | Artifact | ELF Machine | Size | `PT_INTERP` | `PT_DYNAMIC` | SHA-256 (prefix) | Static Verified |",
            "| --- | --- | --- | ---: | ---: | ---: | --- | --- |",
        ]
    )
    artifacts = cast(list[dict[str, Any]], bins.get("artifacts", []))
    if artifacts:
        for art in artifacts:
            sha = str(art.get("sha256", "-"))
            sha_short = f"`{sha[:16]}…`" if len(sha) >= 16 else f"`{sha}`"
            lines.append(
                f"| `{art.get('target', '-')}` | `{art.get('path', '-')}` | "
                f"`{art.get('elf_machine', '-')}` | {_fmt_bytes(art.get('size_bytes'))} | "
                f"{art.get('pt_interp_count', '-')} | {art.get('pt_dynamic_count', '-')} | "
                f"{sha_short} | **{art.get('static_verified', False)}** |"
            )
    else:
        lines.append("| - | No binaries audited | - | - | - | - | - | **False** |")

    lines.extend(["", "## Compiled Binary CLI E2E Smoke & Negative Guards", ""])
    e2e_cases = cast(list[dict[str, Any]], e2e.get("cases", []))
    if e2e_cases:
        lines.extend(
            [
                "| Case ID | Expected Exit | Actual Exit | Duration (s) | Status | Detail |",
                "| --- | --- | ---: | ---: | --- | --- |",
            ]
        )
        for case in e2e_cases:
            exp = "0 (PASS)" if case.get("expect_zero") else f"{case.get('expect_exit', '!= 0')} (REJECT)"
            lines.append(
                f"| `{case.get('case_id', '-')}` | {exp} | {case.get('exit_code', '-')} | "
                f"{case.get('duration_sec', '-')} | **{case.get('status', '-')}** | {case.get('detail', '-')} |"
            )
    else:
        lines.append("_`reports/cli_e2e_results.json` was not generated._")

    lines.extend(
        [
            "",
            "## Honest Gate-1 vs Gate-2 Verification Boundary",
            "",
            "> **Verified in Gate-1 (CPU-Only Pure Go Offline Scope):** All checks above executed with zero "
            "physical GPUs, NPUs, or TPUs attached. This report proves reproducible static `CGO_ENABLED=0` "
            "compilation for `linux/amd64` and `linux/arm64` (zero `PT_INTERP`, zero `PT_DYNAMIC`), race-free "
            "execution of unit tests and all 6 required E2E SSE/routing/breaker/canary/guard scenarios under "
            "`CGO_ENABLED=1 go test -race` with zero skipped tests, compiled binary CLI E2E behavior across all "
            "3 flagship presets under `configs/meshes/*.yaml` plus negative cross-vendor collective and "
            "public-bind security guards, and static hygiene (`gofmt`, `go vet`, `golangci-lint`, "
            "`anti_mockup_check.py`, `check_spdx.py`, `check_clean_room.py`).",
            ">",
            "> **Not Measured Here (Deferred to Gate-2 Multi-Vendor Bare-Metal Silicon):** Live serving across "
            "physical NVIDIA (`cuda-magic-box`), AMD Instinct (`rocm-magic-box`), AWS Trainium2 (`nki-magic-box`), "
            "and Google TPU nodes, live Tailscale WireGuard tunnel establishment & ACLs, and hardware-measured "
            "`tok/s`, TTFT, TPOT, and WAN/LAN throughput require bare-metal multi-vendor infrastructure.",
            "",
        ]
    )

    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Generate Gate-1 JSON and Markdown reports")
    parser.add_argument(
        "--reports-dir",
        type=Path,
        default=Path("reports"),
        help="Directory containing Gate-1 stage outputs and test/binary/CLI artifacts",
    )
    args = parser.parse_args(argv)

    reports_dir: Path = args.reports_dir
    reports_dir.mkdir(parents=True, exist_ok=True)

    report = build_gate1_report(reports_dir)
    json_out = reports_dir / "gate1_report.json"
    md_out = reports_dir / "gate1_summary.md"

    json_out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    md_out.write_text(render_gate1_markdown(report), encoding="utf-8")

    print(
        f"generate_gate1_report: wrote {json_out} and {md_out} "
        f"(overall_status={report['overall_status']})"
    )
    return 0 if report["overall_status"] == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
