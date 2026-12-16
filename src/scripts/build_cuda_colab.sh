#!/usr/bin/env bash
# Configure and build the CUDA-enabled panorama executable for Colab Tesla T4.
# Phase 1.3 includes Stage 1 preprocessing, Stage 2 Harris detection and
# Stage 3 descriptor APIs; the remaining three panorama stages and full
# pipeline orchestration follow.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
BUILD_DIR="${PROJECT_ROOT}/build-cuda"

command -v cmake >/dev/null 2>&1 || { echo "ERROR: cmake was not found." >&2; exit 1; }
command -v nvcc  >/dev/null 2>&1 || { echo "ERROR: nvcc was not found. Enable a Colab GPU runtime and install CUDA Toolkit." >&2; exit 1; }
command -v nvidia-smi >/dev/null 2>&1 || { echo "WARNING: nvidia-smi was not found; CUDA runtime detection will provide the final device check." >&2; }

cmake -S "${PROJECT_ROOT}" -B "${BUILD_DIR}" \
  -DCMAKE_BUILD_TYPE=Release \
  -DBUILD_TESTING=ON \
  -DSTITCH_ENABLE_CUDA=ON \
  -DSTITCH_CUDA_ARCHITECTURES=75

cmake --build "${BUILD_DIR}" --parallel
ctest --test-dir "${BUILD_DIR}" --output-on-failure

echo "CUDA Foundation + V1.3 Stage 1 preprocessing / Stage 2 Harris / Stage 3 descriptor build completed."
echo "Run the CUDA runtime/backend status check with:"
echo "  ${BUILD_DIR}/panorama_stitcher left.jpg right.jpg output.jpg --version 1"
echo "Note: V1.3 implements 10/24 kernels across the first three stages; the full six-stage panorama pipeline is not yet integrated."
