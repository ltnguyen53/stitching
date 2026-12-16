#!/usr/bin/env bash
set -euo pipefail

SOURCE_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BUILD_DIR="${SOURCE_ROOT}/build_cuda_t4"
BUILD_JOBS="${BUILD_JOBS:-2}"

printf '%s\n' '=== CUDA V1 Basic CUDA build for Google Colab NVIDIA T4 ==='

if ! command -v nvidia-smi >/dev/null 2>&1; then
  echo 'ERROR: nvidia-smi was not found. Select Runtime > Change runtime type > T4 GPU.' >&2
  exit 2
fi
if ! command -v nvcc >/dev/null 2>&1; then
  echo 'ERROR: nvcc was not found. nvidia-smi only reports the driver; it does not prove that the CUDA compiler is installed.' >&2
  echo 'Use a Colab GPU runtime with the CUDA toolkit/compiler available before building.' >&2
  exit 2
fi
if ! command -v cmake >/dev/null 2>&1; then
  echo 'ERROR: CMake was not found.' >&2
  exit 2
fi

nvidia-smi
nvcc --version
cmake --version

cmake -S "${SOURCE_ROOT}" -B "${BUILD_DIR}" \
  -DCMAKE_BUILD_TYPE=Release \
  -DBUILD_TESTING=ON \
  -DSTITCH_ENABLE_CUDA=ON \
  -DCMAKE_CUDA_ARCHITECTURES=75

cmake --build "${BUILD_DIR}" --parallel "${BUILD_JOBS}"
ctest --test-dir "${BUILD_DIR}" --output-on-failure

"${BUILD_DIR}/panorama_stitcher" --cuda-smoke-test

cat <<'EOF'
CUDA V1 has been built and the runtime smoke test passed.
To run the panorama pipeline, provide a real image pair:
  ./build_cuda_t4/panorama_stitcher left.jpg right.jpg panorama_v1.jpg --version 1 --runs 5
Use scripts/benchmark_dataset.py --version 1 to run the prepared benchmark dataset.
EOF
