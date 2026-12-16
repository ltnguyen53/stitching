#!/usr/bin/env python3
from __future__ import annotations
import subprocess
import sys
from pathlib import Path


def run_command(executable: str, *arguments: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run([executable, *arguments], text=True,
                          stdout=subprocess.PIPE, stderr=subprocess.STDOUT, check=False)


def main() -> int:
    if len(sys.argv) != 2:
        raise SystemExit("Usage: test_cli.py <path_to_executable>")
    executable = str(Path(sys.argv[1]).resolve())
    help_result = run_command(executable, "--help")
    assert help_result.returncode == 0
    assert "--reference-image left|right" in help_result.stdout
    assert "--working-dimension PX" in help_result.stdout
    assert "Homography-only" in help_result.stdout
    assert "--version 0|1" in help_result.stdout
    assert "--disable-exposure-compensation" in help_result.stdout
    assert "--disable-seam-finding" in help_result.stdout
    assert "--disable-multiband-blending" in help_result.stdout

    invalid_reference = run_command(
        executable, "missing_left.jpg", "missing_right.jpg", "unused_output.jpg",
        "--version", "0", "--reference-image", "automatic")
    assert "--reference-image accepts only" in invalid_reference.stdout
    phase0_dispatch = run_command(
        executable, "missing_left.jpg", "missing_right.jpg", "unused_output.jpg",
        "--version", "1")
    assert phase0_dispatch.returncode == 2
    assert "V1_PIPELINE_STATUS: NOT_IMPLEMENTED_PHASE_0" in phase0_dispatch.stdout
    assert "CUDA_BACKEND_COMPILED:" in phase0_dispatch.stdout

    print("Command-line interface regression test: PASS.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
