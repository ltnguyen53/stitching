# CUDA V1 Foundation

`include/stitch_cuda/v1/cuda_v1_types.cuh` contains plain, trivially-copyable
records intended for kernel inputs and outputs. Host-side memory ownership is
implemented in `cuda_common`.

`src/cuda_pipeline.cu` currently initializes and reports the CUDA foundation.
It intentionally does not launch panorama kernels in Phase 0. The corresponding
CPU-only stub exposes the same public API when CUDA is disabled.
