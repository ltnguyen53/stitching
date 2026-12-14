#!/usr/bin/env python3

from __future__ import annotations

import subprocess
import sys
from pathlib import Path


def run_command(executable: str, *arguments: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [executable, *arguments],
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        check=False,
    )


def main() -> int:
    if len(sys.argv) != 2:
        raise SystemExit("Usage: test_cli.py <path_to_executable>")
    executable = str(Path(sys.argv[1]).resolve())

    help_result = run_command(executable, "--help")
    assert help_result.returncode == 0
    assert "--reference-image left|right" in help_result.stdout
    assert "--working-dimension PX" in help_result.stdout
    assert "sequential CPU implementation" in help_result.stdout

    valid_reference = run_command(
        executable,
        "missing_left.jpg", "missing_right.jpg", "unused_output.jpg",
        "--version", "0", "--reference-image", "right",
    )
    assert "Unknown option" not in valid_reference.stdout
    assert "--reference-image accepts only" not in valid_reference.stdout

    invalid_reference = run_command(
        executable,
        "missing_left.jpg", "missing_right.jpg", "unused_output.jpg",
        "--version", "0", "--reference-image", "automatic",
    )
    assert "--reference-image accepts only" in invalid_reference.stdout

    experimental_option = run_command(
        executable,
        "missing_left.jpg", "missing_right.jpg", "unused_output.jpg",
        "--version", "0", "--geometry-mode", "multi-plane",
    )
    assert "Unknown option" in experimental_option.stdout

    print("Command-line interface regression test: PASS.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
