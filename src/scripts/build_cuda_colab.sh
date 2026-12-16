#!/usr/bin/env bash
# Configure and build the CUDA-enabled panorama executable for Colab Tesla T4.
# Phase 1.1 includes Stage 1 RGB-to-gray and separable Gaussian kernels; the
# remaining five panorama stages are still being implemented.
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

echo "CUDA Foundation + V1.1 Stage 1 preprocessing build completed."
echo "Run the CUDA runtime/backend status check with:"
echo "  ${BUILD_DIR}/panorama_stitcher left.jpg right.jpg output.jpg --version 1"
echo "Note: V1.1 implements the three preprocessing kernels but does not yet create a full panorama."
