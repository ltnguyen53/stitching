# CUDA Common Foundation

This directory contains reusable CUDA runtime utilities shared by CUDA versions.

- `cuda_check.cuh`: CUDA API and kernel-launch error reporting.
- `cuda_buffer.cuh`: move-only device-memory and pinned-host-memory owners.
- `cuda_image.cuh`: contiguous RGB and grayscale device-image owners.
- `cuda_stream.cuh`: RAII stream and event wrappers.
- `cuda_timing.cuh`: CUDA-event elapsed-time helper.
- `src/cuda_runtime.cu`: runtime, device, capability, and memory information.
- `src/cuda_runtime_stub.cpp`: CPU-only implementation with no CUDA dependency.

The owning wrappers do not infer buffer lifetime. The pipeline must keep each
allocation alive until all streams that use it have completed.
