#!/usr/bin/env bash
# Configure and build the complete six-stage CUDA V1 panorama executable
# for Colab Tesla T4. The script does not claim runtime verification until a
# real --version 1 panorama command succeeds on the selected GPU.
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

echo "CUDA V1.7 end-to-end build completed (24 kernels / 6 stage APIs integrated in the CLI)."
echo "Run an actual panorama to verify all stages on the GPU:"
echo "  ${BUILD_DIR}/panorama_stitcher left.jpg right.jpg output.jpg --version 1 --runs 1 --dump-intermediates ${PROJECT_ROOT}/v1_dump"
echo "The panorama command must complete with EXECUTION_STATUS: PASS and CUDA_V1_PIPELINE_STATUS: FULL_PIPELINE_EXECUTED."
