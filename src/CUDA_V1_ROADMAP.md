# CUDA V1 — Stage implementation map

## 1. Build target and project rules

- Target hardware: Google Colab NVIDIA T4, compute capability 7.5 (`sm_75`).
- CPU V0 remains independently buildable with `STITCH_ENABLE_CUDA=OFF`.
- `--version 0` selects the original CPU reference; `--version 1` selects the full CUDA V1 panorama pipeline.
- No CUDA-specific CTest executable, CUDA test target, or standalone CUDA smoke-test command is added. CTest only runs the existing CPU V0 regression suite.
- CUDA correctness and runtime are checked by running the real panorama pipeline on the T4; no timing is assumed or fabricated.

## 2. Source file map

| File | Stage / role | Main responsibilities |
|---|---|---|
| `cuda_v1/src/Stage1V1.cu` | Stage 1 — Preprocessing | RGB resize (Area/Bilinear), RGB→Gray, Gaussian horizontal/vertical |
| `cuda_v1/src/Stage2V1.cu` | Stage 2 — Keypoint Detection | Scale-space downsample, gradient products, Harris response, NMS/candidate generation |
| `cuda_v1/src/Stage3V1.cu` | Stage 3 — Description | Working-to-native coordinate mapping, dominant orientation, SIFT-like 128D descriptor, RootSIFT |
| `cuda_v1/src/Stage4V1.cu` | Stage 4 — Matching | Pairwise squared L2, forward/reverse nearest-two, Lowe ratio, mutual cross-check |
| `cuda_v1/src/Stage5V1.cu` | Stage 5 — Homography | Normalized 4-point DLT, Jacobi eigensolver, RANSAC hypothesis scoring, inlier classification/refit |
| `cuda_v1/src/Stage6V1_Warp.cu` | Stage 6A — Warping/Exposure | Inverse warp, bilinear sampling, exposure ratio sampling, gain application |
| `cuda_v1/src/Stage6V1_Seam.cu` | Stage 6B — Seam Finding | Grayscale/gradient, overlap bounds, seam energy, DP recurrence, backtracking, median smoothing |
| `cuda_v1/src/Stage6V1_Blend.cu` | Stage 6C — Blending/Crop | Ownership, feather fallback, Gaussian/Laplacian pyramid, multi-band reconstruction, crop |
| `cuda_v1/include/stitch_cuda/v1/cuda_v1_types.cuh` | Shared device data | POD layouts copied between host and device |
| `cuda_v1/include/stitch_cuda/v1/cuda_v1_device_helpers.cuh` | Shared device helpers | Clamp, sampling, gradients, reflect101, IEEE-754 infinity/NaN constants |
| `cuda_v1/include/stitch_cuda/v1/stage_kernels.cuh` | Kernel launch API | Typed prototypes for every host launch wrapper |
| `cuda_common/src/cuda_pipeline.cu` | Host orchestration | Memory ownership, two image streams, synchronization, CUB, host-side bookkeeping, timings, full V1 flow |

## 3. Kernel-to-V0 correspondence

### Stage 1 — `Stage1V1.cu`

- `resizeRgbKernel` / `launchResizeRgbKernel`: CPU counterpart `resizeToWorkingDimension()` and resampling methods in `resample.cpp`.
- `rgbToGrayKernel` / `launchRgbToGrayKernel`: grayscale calculation from `toGrayAndBlur()`.
- `gaussianHorizontalKernel` / `launchGaussianHorizontalKernel`: horizontal half of separable Gaussian blur.
- `gaussianVerticalKernel` / `launchGaussianVerticalKernel`: vertical half of separable Gaussian blur.

One thread owns one output pixel. The Gaussian passes are separate launches to make the dependency explicit and keep the V1 implementation straightforward.

### Stage 2 — `Stage2V1.cu`

- `pyramidDownsampleKernel`: generate the next working scale.
- `gradientProductsKernel`: calculate gradient tensor products `Ix²`, `Iy²`, `IxIy`.
- `harrisResponseKernel`: calculate 5×5 window sums and Harris response.
- `harrisNmsCandidateKernel`: threshold, deterministic local maximum check and candidate write.
- `refinePeakDevice`: device helper for local quadratic peak refinement.

Host-side candidate sorting/quota and cross-scale bookkeeping are in `cuda_pipeline.cu` (`selectCandidatesForLevel`, `retrieveHarrisCandidates`). This is deliberately kept separate from pixel kernels so the ordering logic can be read and compared with the CPU reference.

### Stage 3 — `Stage3V1.cu`

- `mapFeaturesToNativeKernel`: convert working-image coordinate/scale to native-image coordinate/scale.
- `describeKeypointsKernel`: one thread per keypoint; computes orientation histogram, chooses one dominant orientation, accumulates the 4×4×8 descriptor and applies RootSIFT normalization.

The current V0 configuration disables affine-shape adaptation and multi-orientation assignment; V1 does not implement disabled branches.

### Stage 4 — `Stage4V1.cu`

- `pairwiseDistanceKernel`: one thread per descriptor pair; squared L2 over 128 elements.
- `nearestTwoKernel`: one thread per query descriptor; finds best and second-best candidates in either direction.
- `ratioMutualKernel`: applies Lowe ratio and mutual cross-check.

Host orchestration performs the final small-list stable ordering/bookkeeping after the core pairwise calculation and mutual filter have run on device.

### Stage 5 — `Stage5V1.cu`

- Device helpers: Hartley point normalization, 9×9 Jacobi eigenvector, 3×3 multiply/inverse, normalized DLT fit, one-way transfer error.
- `fitAndScoreHypothesesKernel`: one thread per RANSAC hypothesis; fits a four-point H and scores correspondence set with symmetric transfer error.
- `classifyHomographyInliersKernel`: one thread per correspondence for the current best H.
- `refitHomographyKernel`: one device thread performs the small normalized DLT fit on compacted inlier indices.

The host builds the deterministic seeded/PROSAC-like sample schedule and selects/early-stops in iteration order. The expensive DLT fit and correspondence scoring are device computations. This host/device boundary is explicitly described rather than calling every line of RANSAC fully device-side.

### Stage 6 — `Stage6V1_*.cu`

- Warp file: `inverseWarpKernel`, exposure sample collection and gain application.
- Seam file: seam grayscale/gradient, overlap bounds, energy, dynamic-programming row recurrence, backtracking, five-row median filter.
- Blend file: ownership/feather fallback, patch preparation, Gaussian downsampling, upsample, Laplacian, coarse blend, reconstruction, crop bounds and copy.

The seam DP is sequential by image row because row `y` depends on row `y-1`; a block cooperates across columns and synchronizes between rows. This is a Basic CUDA implementation, not a proposed optimization.

## 4. How to read the code

1. Start with `cuda_v1/include/stitch_cuda/v1/cuda_v1_types.cuh` to understand device-side records.
2. Read one `StageXV1*.cu` file: each `__global__` kernel has Vietnamese comments describing purpose, input/output, and thread mapping; each launch wrapper has a comment explaining grid/block and stream behavior.
3. Read matching declarations in `stage_kernels.cuh`.
4. Find where host code invokes the wrapper in `cuda_common/src/cuda_pipeline.cu`.
5. Compare that point to the CPU implementation listed above.

The host pipeline file does not contain kernel bodies. It contains allocation, enqueue order, stream synchronization, compacting/copying small metadata, and the full pipeline control flow. It is intentionally kept separate from the stage kernel definitions.

## 5. Stream topology

1. Stream A: image A upload → resize → preprocessing → Harris → descriptor.
2. Stream B: image B upload → resize → preprocessing → Harris → descriptor.
3. Both branch events are joined by the coordinator stream before Matching. Matching, Homography and rendering then use the coordinator stream.

Page-locked host staging is used for asynchronous input and selected metadata transfers. Buffers for both independent image branches are allocated before enqueuing their main kernel sequences where practical.

## 6. CUDA timing

- Stage and macro-stage timing are collected as part of one full-pipeline V1 run; there is no standalone stage benchmark mode.
- A/B stage time is reported as `max(A, B)` (critical path), not `A + B`.
- Input image H2D and final panorama D2H are recorded separately.
- No CUDA-specific test executable is built or run. The Colab script runs only the existing CPU regression suite.

## 7. Colab T4 build/run

```bash
bash scripts/build_cuda_colab.sh
./build_cuda_t4/panorama_stitcher left.jpg right.jpg panorama_v1.jpg --version 1 --runs 5
```

CMake compiles for `sm_75` by default. If Colab reports a compiler error, use the actual first `.cu` diagnostic as the next fix target; a successful CPU regression suite does not prove CUDA compilation.

## 8. Colab CUDA 13.0 compile error addressed

The first user T4 build reported `CUDART_INF_F`, `CUDART_NAN_F`, and `CUDART_INF` as undefined. The stage files now use `positiveInfinityF()`, `quietNaNF()`, and `positiveInfinityD()` in `cuda_v1_device_helpers.cuh`, implemented with CUDA IEEE-754 bit-cast intrinsics. No `CUDART_*` constants remain in kernel code.

## 9. Current verification status

- Fresh CPU-only configure/build: passed.
- Existing CPU regression suite: 11/11 passed.
- Stage kernel definitions, launch wrappers, header prototypes and host call sites: statically cross-checked; 40 kernels and 40 wrappers are matched.
- Every `__global__`, `__device__` function and launch wrapper in the stage files has a preceding explanatory comment.
- CUDA compilation on T4: still requires re-running the updated Colab build script. This environment does not have `nvcc` or a GPU, so no CUDA compile/runtime success is claimed.
