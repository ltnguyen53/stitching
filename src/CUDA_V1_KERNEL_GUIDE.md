# CUDA V1 Kernel Reading Guide

This file is a navigation map for reading the V1 implementation one stage at a time.

## Build and entry points

- `src/main.cpp`: parses `--version 0|1`; version 1 dispatches to CUDA backend.
- `cuda_common/src/cuda_backend.cu`: queries the active CUDA device when the real V1 pipeline starts. It is not a standalone smoke test.
- `cuda_common/src/cuda_pipeline.cu`: host-side orchestration only; allocates buffers, creates A/B streams, enqueues stage kernels, synchronizes at the A/B join, handles small host-side ordering/sampling decisions and gathers timing/output.
- `cuda_v1/include/stitch_cuda/v1/cuda_v1_types.cuh`: flat POD types shared by host and GPU.
- `cuda_v1/include/stitch_cuda/v1/cuda_v1_device_helpers.cuh`: common device helpers.
- `cuda_v1/include/stitch_cuda/v1/stage_kernels.cuh`: declarations of host launch wrappers.

## Stage 1 — Preprocessing

File: `cuda_v1/src/Stage1V1.cu`

| Kernel | Purpose | Mapping |
|---|---|---|
| `resizeRgbKernel` | Area/Bilinear resize of interleaved RGB | One thread/output pixel |
| `rgbToGrayKernel` | RGB to normalized luminance grayscale | One thread/pixel |
| `gaussianHorizontalKernel` | First separable Gaussian pass | One thread/pixel |
| `gaussianVerticalKernel` | Second separable Gaussian pass | One thread/pixel |

Host enqueue functions: `resizeGeometry`, `allocatePreprocess`, `enqueuePreprocess` in `cuda_pipeline.cu`. CPU reference: `resample.cpp`, `preprocess.cpp`.

## Stage 2 — Harris Keypoint Detection

File: `cuda_v1/src/Stage2V1.cu`

| Kernel/helper | Purpose | Mapping |
|---|---|---|
| `pyramidDownsampleKernel` | Create next scale-space level | One thread/output pixel |
| `gradientProductsKernel` | Compute `Ix²`, `Iy²`, `IxIy` | One thread/pixel |
| `harrisResponseKernel` | 5×5 local sums and Harris response | One thread/pixel |
| `harrisNmsCandidateKernel` | Threshold, NMS and candidate output | One thread/candidate location |
| `refinePeakDevice` | Local quadratic peak refinement helper | Called by NMS kernel |

Host selection functions: `selectCandidatesForLevel`, `allocateScaleSpaceAndHarris`, `enqueueScaleSpaceAndHarris`, `retrieveHarrisCandidates`. CPU reference: `features.cpp`.

## Stage 3 — Description

File: `cuda_v1/src/Stage3V1.cu`

| Kernel | Purpose | Mapping |
|---|---|---|
| `mapFeaturesToNativeKernel` | Convert working-image keypoint coordinates and scales to native-image coordinates | One thread/feature |
| `describeKeypointsKernel` | Dominant orientation, 4×4×8 gradient histogram and RootSIFT normalization | One thread/keypoint |

The descriptor kernel includes internal comments for its orientation, descriptor accumulation and RootSIFT phases. CPU reference: `features.cpp`.

## Stage 4 — Matching

File: `cuda_v1/src/Stage4V1.cu`

| Kernel | Purpose | Mapping |
|---|---|---|
| `pairwiseDistanceKernel` | Squared L2 over 128 descriptor values | One thread/descriptor pair |
| `nearestTwoKernel` | Forward or reverse nearest-two search | One thread/query descriptor |
| `ratioMutualKernel` | Lowe ratio and mutual cross-check | One thread/A descriptor |

Host function `gpuMatching` collects the compact match records and applies final small-list deterministic ordering/bookkeeping. CPU reference: `matching.cpp`.

## Stage 5 — Homography

File: `cuda_v1/src/Stage5V1.cu`

Device helpers: `normalizePointSetDevice`, `smallestEigenvector9Device`, `multiply3Device`, `invert3Device`, `fitNormalizedDltDevice`, `transferErrorDevice`. They implement Hartley normalization, the 9×9 Jacobi eigenproblem, normalized DLT and symmetric transfer error.

| Kernel | Purpose | Mapping |
|---|---|---|
| `fitAndScoreHypothesesKernel` | Fit one 4-point hypothesis and score all correspondences | One thread/hypothesis |
| `classifyHomographyInliersKernel` | Re-evaluate inliers under current H | One thread/correspondence |
| `refitHomographyKernel` | Refit H on compacted inliers | One device thread for the small matrix solve |

Host function `gpuHomographyRansac` schedules seeded samples and controls the iteration/best-model decision; DLT and hypothesis scoring are device computations. CPU reference: `homography.cpp`.

## Stage 6 — Warping and Blending

| File | Kernel groups |
|---|---|
| `Stage6V1_Warp.cu` | `inverseWarpKernel`, `collectExposureRatiosKernel`, `applyExposureGainKernel` |
| `Stage6V1_Seam.cu` | grayscale/gradient, overlap row bounds, seam energy, DP, backtrack and median smooth |
| `Stage6V1_Blend.cu` | ownership compose, feather fallback, patch build, Gaussian/Laplacian pyramid, multi-band blend/reconstruction, crop |

Host function `gpuWarpBlend` in `cuda_pipeline.cu` orders these launches on the coordinator stream. CPU references: `warp_blend.cpp`, `blending.cpp`.

## Comment convention

Each stage kernel comment explains: (1) what the kernel computes, (2) what buffer/record it reads and writes, and (3) how work is mapped to threads/blocks. Each launch wrapper comment explains that the host supplies grid/block and stream and that launch errors are checked immediately. Longer algorithms (descriptor, DLT/RANSAC, DP seam, multi-band) have inline comments at their important substeps.

## Tests and build

No CUDA-specific test executable or CTest target is present. `scripts/build_cuda_colab.sh` compiles the real application and runs the existing CPU V0 regression tests only. CUDA build/runtime is confirmed by running the actual command `panorama_stitcher ... --version 1` on Colab T4.
