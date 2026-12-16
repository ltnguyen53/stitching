# CUDA V1 Foundation

`include/stitch_cuda/v1/cuda_v1_types.cuh` contains plain, trivially-copyable
records intended for kernel inputs and outputs. Host-side memory ownership is
implemented in `cuda_common`.

`src/cuda_pipeline.cu` initializes and reports the CUDA backend. The currently
implemented stage APIs are:

- Stage 1: `runStage1PreprocessingV1()` in `src/Stage1V1.cu`.
- Stage 2: `runStage2HarrisDetectionV1()` in `src/Stage2V1.cu`.

Stage 2 reuses Stage 1's separable convolution kernels for the fixed five-tap
Gaussian blur in V0's scale-space construction. Its host-side candidate sorting,
cell quotas, round-robin selection and cross-scale duplicate removal follow V0.

The complete six-stage panorama pipeline is not yet implemented, so the CLI
does not claim that a CUDA panorama has been produced. The corresponding
CPU-only stubs expose the common dispatcher API when CUDA is disabled.
