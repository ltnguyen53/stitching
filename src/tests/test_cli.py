#!/usr/bin/env python3
from __future__ import annotations
import subprocess
import sys
import os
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
    assert "--version 0|1|2|3" in help_result.stdout
    assert "--disable-exposure-compensation" in help_result.stdout
    assert "--disable-seam-finding" in help_result.stdout
    assert "--disable-multiband-blending" in help_result.stdout

    invalid_reference = run_command(
        executable, "missing_left.jpg", "missing_right.jpg", "unused_output.jpg",
        "--version", "0", "--reference-image", "automatic")
    assert "--reference-image accepts only" in invalid_reference.stdout
    # In a CPU-only build, V1 must fail closed before trying to read the image
    # paths; in a CUDA-enabled build, this generic CLI test avoids launching an
    # actual panorama because it has no dataset fixture. The real V1 execution
    # is exercised by the notebook on the selected GPU with valid image paths.
    cuda_dispatch = run_command(
        executable, "missing_left.jpg", "missing_right.jpg", "unused_output.jpg",
        "--version", "1")
    if os.environ.get("STITCH_TEST_CUDA_ENABLED") == "1":
        assert "complete six-stage Basic CUDA pipeline" in help_result.stdout
        # Runtime/device detection should complete and then input loading should
        # fail on the intentionally missing image, not fall back to V0.
        assert cuda_dispatch.returncode == 1
        assert "PROGRAM_ERROR:" in cuda_dispatch.stdout
        assert "CUDA_DEVICE_NAME:" in cuda_dispatch.stdout
    else:
        assert cuda_dispatch.returncode == 2
        assert "V1_IMPLEMENTED_KERNELS: 24/24" in cuda_dispatch.stdout
        assert "V1_IMPLEMENTED_STAGES: 6/6" in cuda_dispatch.stdout
        assert "V1_PIPELINE_STATUS: CUDA_BACKEND_UNAVAILABLE" in cuda_dispatch.stdout
        assert "CUDA_BACKEND_COMPILED:" in cuda_dispatch.stdout
    assert "complete six-stage Basic CUDA pipeline" in help_result.stdout

    print("Command-line interface regression test: PASS.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
