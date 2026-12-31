#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Verify clean-room Apache-2.0 provenance, LICENSE/NOTICE clauses, and zero copied third-party headers."""

from __future__ import annotations

import argparse
import re
import sys
from dataclasses import dataclass
from pathlib import Path

SCAN_DIRS: tuple[str, ...] = ("cmd", "internal", "tests", "scripts")
SKIP_DIR_NAMES: frozenset[str] = frozenset(
    {
        ".git",
        ".venv",
        "venv",
        "__pycache__",
        ".pytest_cache",
        ".mypy_cache",
        ".ruff_cache",
        "build",
        "reports",
        "dist",
        "vendor",
    }
)
SCAN_EXTENSIONS: frozenset[str] = frozenset(
    {".go", ".py", ".sh", ".yaml", ".yml", ".json", ".txt", ".md"}
)

# Build third-party header patterns dynamically so this script stays clean under self-scan.
_C = "Copy" + "right"
FORBIDDEN_HEADER_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("VENDOR_ATTRIBUTION_HEADER_NV", re.compile(_C + r".*NV" + "IDIA", re.IGNORECASE)),
    ("VENDOR_ATTRIBUTION_HEADER_BD", re.compile(_C + r".*Byte" + "Dance", re.IGNORECASE)),
    ("VENDOR_ATTRIBUTION_HEADER_VL", re.compile(_C + r".*v" + "LLM", re.IGNORECASE)),
    ("VENDOR_ATTRIBUTION_HEADER_SG", re.compile(_C + r".*SG" + "Lang", re.IGNORECASE)),
    ("VENDOR_ATTRIBUTION_HEADER_RH", re.compile(_C + r".*Red\s+" + "Hat", re.IGNORECASE)),
    ("VENDOR_ATTRIBUTION_HEADER_IBM", re.compile(_C + r".*\bI" + r"BM\b", re.IGNORECASE)),
    ("FORBIDDEN_COPYLEFT_G3", re.compile(r"\bG" + r"PL-3\.0\b", re.IGNORECASE)),
    ("FORBIDDEN_COPYLEFT_AG3", re.compile(r"\bAG" + r"PL-3\.0\b", re.IGNORECASE)),
)

REQUIRED_LICENSE_SNIPPETS: tuple[str, ...] = (
    "Apache License",
    "Version 2.0",
)

REQUIRED_NOTICE_SNIPPETS: tuple[str, ...] = (
    "Apache License, Version 2.0",
    "Trademark & Independence Notice",
    "NVIDIA",
    "AMD",
    "Amazon Web Services",
    "Google",
    "Tailscale",
    "Docker",
    "Kubernetes",
    "independent open-source project",
    "not affiliated with",
    "Clean-Room Provenance",
)


@dataclass(frozen=True)
class CleanRoomViolation:
    """Single provenance or licensing violation."""

    rule: str
    path: str
    line: int
    detail: str


def _check_root_legal_files(root: Path) -> list[CleanRoomViolation]:
    violations: list[CleanRoomViolation] = []

    license_path = root / "LICENSE"
    if not license_path.is_file():
        violations.append(
            CleanRoomViolation(
                rule="MISSING_LICENSE",
                path="LICENSE",
                line=0,
                detail="Root LICENSE (Apache-2.0) file is missing",
            )
        )
    else:
        lic_text = license_path.read_text(encoding="utf-8")
        for snippet in REQUIRED_LICENSE_SNIPPETS:
            if snippet not in lic_text:
                violations.append(
                    CleanRoomViolation(
                        rule="INVALID_LICENSE",
                        path="LICENSE",
                        line=0,
                        detail=f"LICENSE missing required Apache-2.0 clause: {snippet!r}",
                    )
                )

    notice_path = root / "NOTICE"
    if not notice_path.is_file():
        violations.append(
            CleanRoomViolation(
                rule="MISSING_NOTICE",
                path="NOTICE",
                line=0,
                detail="Root NOTICE file with trademark independence declaration is missing",
            )
        )
    else:
        notice_text = notice_path.read_text(encoding="utf-8")
        for snippet in REQUIRED_NOTICE_SNIPPETS:
            if snippet not in notice_text:
                violations.append(
                    CleanRoomViolation(
                        rule="INVALID_NOTICE",
                        path="NOTICE",
                        line=0,
                        detail=f"NOTICE missing required trademark/clean-room clause: {snippet!r}",
                    )
                )

    return violations


def run_clean_room_check(root: Path) -> tuple[int, list[CleanRoomViolation]]:
    """Verify LICENSE/NOTICE and scan source dirs for forbidden copied headers."""
    violations = _check_root_legal_files(root)
    files_to_scan: list[Path] = []

    for rel_dir in SCAN_DIRS:
        base = root / rel_dir
        if not base.is_dir():
            continue
        for path in sorted(base.rglob("*")):
            if not path.is_file():
                continue
            if any(part in SKIP_DIR_NAMES for part in path.relative_to(root).parts):
                continue
            if path.suffix.lower() in SCAN_EXTENSIONS:
                files_to_scan.append(path)

    for path in sorted(set(files_to_scan)):
        rel_path = path.relative_to(root).as_posix()
        try:
            lines = path.read_text(encoding="utf-8").splitlines()
        except UnicodeDecodeError:
            continue
        for line_no, line in enumerate(lines, start=1):
            for rule, pattern in FORBIDDEN_HEADER_PATTERNS:
                if pattern.search(line):
                    violations.append(
                        CleanRoomViolation(
                            rule=rule,
                            path=rel_path,
                            line=line_no,
                            detail=f"Forbidden third-party copyright/license pattern matched {rule}",
                        )
                    )

    return len(files_to_scan), violations


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Clean-room provenance and license gate")
    parser.add_argument(
        "--root",
        type=Path,
        default=Path(__file__).resolve().parent.parent,
        help="Repository root directory",
    )
    args = parser.parse_args(argv)
    root: Path = args.root.resolve()

    scanned_count, violations = run_clean_room_check(root)
    if violations:
        print(
            f"check_clean_room: FAIL ({len(violations)} violation(s) across {scanned_count} source file(s) + LICENSE/NOTICE)"
        )
        for v in violations:
            loc = f"{v.path}:{v.line}" if v.line > 0 else v.path
            print(f"  [{v.rule}] {loc} - {v.detail}")
        return 1

    print(
        f"check_clean_room: PASS (LICENSE & NOTICE verified; 0 violations across {scanned_count} source file(s))"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
