#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Verify Apache-2.0 SPDX headers with exact comment syntax across Go, YAML, Shell, Python, Docker, and Make files."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

SPDX_GO = "// SPDX-License-Identifier: Apache-2.0"
SPDX_HASH = "# SPDX-License-Identifier: Apache-2.0"

TARGET_DIRS: tuple[str, ...] = ("cmd", "internal", "tests", "configs", "scripts", ".github", "docker")
EXPLICIT_FILES: tuple[str, ...] = ("docker/Dockerfile", "Makefile", ".golangci.yml")

GO_EXTENSIONS: frozenset[str] = frozenset({".go"})
HASH_EXTENSIONS: frozenset[str] = frozenset({".sh", ".py", ".yaml", ".yml"})
HASH_FILENAMES: frozenset[str] = frozenset({"Dockerfile", "Makefile"})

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
HEADER_LINE_WINDOW = 5


def _expected_header(path: Path) -> str | None:
    suffix = path.suffix.lower()
    if suffix in GO_EXTENSIONS:
        return SPDX_GO
    if suffix in HASH_EXTENSIONS or path.name in HASH_FILENAMES or path.name.startswith("Dockerfile."):
        return SPDX_HASH
    return None


def check_spdx_headers(root: Path) -> tuple[int, list[tuple[str, str]]]:
    """Return (checked_file_count, list of (rel_path, expected_header))."""
    candidates: list[Path] = []
    for rel_file in EXPLICIT_FILES:
        f = root / rel_file
        if f.is_file():
            candidates.append(f)

    for rel_dir in TARGET_DIRS:
        base = root / rel_dir
        if not base.is_dir():
            continue
        for path in sorted(base.rglob("*")):
            if not path.is_file():
                continue
            rel_parts = path.relative_to(root).parts
            if any(part in SKIP_DIR_NAMES for part in rel_parts):
                continue
            if _expected_header(path) is not None:
                candidates.append(path)

    unique_files = sorted(set(candidates))
    checked = 0
    missing: list[tuple[str, str]] = []

    for path in unique_files:
        expected = _expected_header(path)
        if expected is None:
            continue
        checked += 1
        head_lines = [
            line.strip()
            for line in path.read_text(encoding="utf-8").splitlines()[:HEADER_LINE_WINDOW]
        ]
        if expected not in head_lines:
            missing.append((path.relative_to(root).as_posix(), expected))

    return checked, missing


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Check Apache-2.0 SPDX headers")
    parser.add_argument(
        "--root",
        type=Path,
        default=Path(__file__).resolve().parent.parent,
        help="Repository root directory",
    )
    args = parser.parse_args(argv)
    root: Path = args.root.resolve()

    checked, missing = check_spdx_headers(root)
    if missing:
        print(f"check_spdx: FAIL ({len(missing)} of {checked} file(s) missing valid SPDX header)")
        for rel, expected in missing:
            print(f"  MISSING '{expected}': {rel}")
        return 1

    print(f"check_spdx: PASS ({checked} file(s) verified with Apache-2.0 SPDX header)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
