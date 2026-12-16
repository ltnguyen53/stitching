# CUDA V1 Foundation

`include/stitch_cuda/v1/cuda_v1_types.cuh` contains plain, trivially-copyable
records intended for kernel inputs and outputs. Host-side memory ownership is
implemented in `cuda_common`.

`src/cuda_pipeline.cu` initializes and reports the CUDA backend. The currently
implemented stage APIs are:

- Stage 1: `runStage1PreprocessingV1()` in `src/Stage1V1.cu`.
- Stage 2: `runStage2HarrisDetectionV1()` in `src/Stage2V1.cu`.
- Stage 3: `runStage3DescriptionV1()` in `src/Stage3V1.cu`. It produces a
  device-resident 128-D descriptor matrix, uses host-side stable valid-index
  compaction to preserve V0 feature ordering, and downloads only compact
  keypoint metadata. The current V0 configuration disables multi-orientation
  assignment and affine shape adaptation; V1.3 follows those active settings.
- Stage 4: `runStage4MatchingV1()` in `src/Stage4V1.cu`. GPU kernels compute
  the full pairwise squared-L2 matrix and bidirectional nearest-two records;
  CPU finalization applies ratio, mutual, stable ordering and physical-keypoint
  duplicate policy.
- Stage 5: `runStage5HomographyV1()` in `src/Stage5V1.cu`. One CUDA thread
  fits and scores one RANSAC hypothesis using Hartley-normalized DLT, a Jacobi
  9x9 eigensolver, matrix inversion and symmetric transfer error. CPU policy
  prepares the deterministic PROSAC-like sample sequence, checks spatial
  support, chooses the best hypothesis in iteration order, applies adaptive
  stopping to the selected prefix, and performs the two final inlier refits.

Stage 2 reuses Stage 1's separable convolution kernels for the fixed five-tap
Gaussian blur in V0's scale-space construction. Its host-side candidate sorting,
cell quotas, round-robin selection and cross-scale duplicate removal follow V0.

Stage 3 uses one CUDA thread per keypoint. Each thread builds the 36-bin
orientation histogram, applies six circular smoothing passes, computes the 4x4x8
descriptor with bilinear gradient sampling and trilinear histogram interpolation,
then applies RootSIFT normalization. `gatherValidKernel` compacts descriptors
in stable keypoint order and performs the same working-to-native pixel-center
mapping that V0 applies after description.

The complete six-stage panorama pipeline is not yet implemented, so the CLI
does not claim that a CUDA panorama has been produced. The corresponding
CPU-only stubs expose the common dispatcher API when CUDA is disabled.

## V1.4 – Stage 4 Descriptor Matching

V1.4 adds two CUDA kernels:

- `pairwiseDistanceKernel`: one thread computes one A/B descriptor-pair squared-L2 distance over 128 values. It accumulates in `double` and stores the result as `float`, matching the numerical contract of V0's `l2DistanceSquared()` return value.
- `nearestTwoKernel`: one thread owns one query feature and scans the opposite image's features. It is launched once for A→B and once for B→A. It applies the scale-ratio and maximum-distance filters and tracks the best two **distinct physical keypoint identities**, preserving V0's strict-comparison tie behavior.

The CPU retains Lowe ratio tests in both directions, mutual cross-check, stable sorting by `(ratio, distance, index_a, index_b)`, and duplicate physical-keypoint removal. This follows the agreed CPU/GPU partition for V1.

The basic V1 implementation materializes a row-major float distance matrix. At 4000 features per image, this requires 4000 × 4000 × 4 bytes (about 61 MiB). The full pairwise matrix deliberately does not use V0's dynamic early-abandon scheduling. This does not change nearest-two results because a pair abandoned by V0 had already exceeded both directional second-neighbor cutoffs and therefore could not update either nearest-two record. However, `early_abandoned_pairs` and `descriptor_evaluations` from V0 are not directly comparable to V1's full-matrix work; V1 reports `distance_pairs_computed`, `scale_compatible_pairs`, and `scale_rejected_pairs` separately.

`Stage3DescriptionV1` now also retains the compact `keypoint_ids` array on the host. It is derived from the same downloaded `DeviceKeypoint` metadata and allows Stage 4's CPU finalization to preserve V0's physical-keypoint identity and duplicate-removal semantics without copying descriptor values to the host.

CUDA compilation and runtime correctness must still be verified on the target Colab Tesla T4. A CPU-only build can validate the host finalization policy and V0 regression suite, but is not evidence that the `.cu` kernels have compiled or executed.

### Stage 4 data flow and verification notes

The Stage 3 device feature record includes the feature's source `keypoint_id`. Stage 3 now copies this ID into a small parallel host vector when it downloads compact keypoint metadata. This is required because `stitch::Keypoint` does not contain the physical identity field, while V0's matching code uses `Feature::keypoint_id` to group orientation variants.

After the two nearest-two CUDA scans, only two arrays of `DeviceNearestTwo` records are copied to the host (one record per feature in each image). At 4000 features per side this is metadata-scale transfer, not a descriptor transfer. The pairwise distance matrix is released after the two directional scans; the original 128-D device descriptors remain owned by the Stage 3 result.

The host finalizer preserves V0's strict tie comparisons and early return when either feature array contains fewer than two entries. Its dedicated CPU unit test compares the final match identities and ordering with V0's reference test cases, including duplicate physical-keypoint identities. The CUDA kernels themselves still require an actual CUDA build and execution on the target GPU.

## V1.5 – Stage 5 Homography Estimation

V1.5 adds `ransacFitScoreKernel` as kernel 13. Each CUDA thread owns one
four-correspondence hypothesis. The thread performs Hartley normalization for
source B and destination A, builds the 9x9 normal matrix `A^T A`, runs the
Jacobi rotation eigensolver, denormalizes the homography, checks its inverse,
and evaluates symmetric transfer error over the training correspondences.

The output for each hypothesis is the 3x3 matrix, inlier count, sum of squared
symmetric errors, and a packed 32-bit inlier mask. Packing allows the CPU to
reconstruct the winning inlier set without downloading a full byte-per-match
array for every hypothesis.

Host policy in `Stage5HomographyPolicy.cpp` preserves V0's stable ordering
(ratio, distance, original index), `std::mt19937` seed, four unique sample
indices, PROSAC-like pool growth, sample spatial-support tests in both images,
best-model tie-break (larger inlier count, then lower squared error), adaptive
iteration-limit formula, two refits, and mapping of inlier indices back to the
input training-match list. Spatial hold-out splitting remains outside this
function and must be performed before Stage 5, as it is in V0.

For Basic CUDA, the current implementation schedules the configured maximum
3000 hypotheses in one batch. CPU consumes results in original iteration order
and stops model selection at the same adaptive limit as V0. Hypotheses beyond
that limit have already been computed by the GPU and are ignored; this
keeps the one-thread-per-hypothesis launch sufficiently wide for the T4, but
means the host adaptive-stop decision does not yet save GPU scoring work.
This is an explicit V1 limitation to measure before considering a streamed
batch strategy as a later optimization.

The final two inlier refits are CPU-side normalized DLT, following the agreed
CPU/GPU split. This host implementation is unit-tested in a CPU-only target;
it does not validate the CUDA `.cu` kernel. CUDA compilation and numerical
comparison of the full RANSAC output against V0 still require execution on
Google Colab Tesla T4.


## V1.6 – Stage 6 Warp and Blending

`Stage6V1.cu` provides eleven planned CUDA kernels and the stage-level entry point `runStage6WarpBlendV1()`. It takes the original/native-resolution RGB images plus a validated homography mapping B to A. It creates the output canvas, warps both images, estimates/applies exposure gain, finds a seam, performs hard ownership compositing and executes seam-local blending. It returns the cropped panorama and timing/diagnostics. It is not yet invoked from the CLI's end-to-end pipeline.

### Kernel inventory

| No. | Kernel | One thread/CTA computes |
|---:|---|---|
| 14 | `inverseWarpKernel` | One canvas pixel: inverse transform, bilinear sample A/B, validity masks |
| 15 | `collectExposureRatiosKernel` | One sparse overlap sample on the V0 `(2,2)`/stride-6 grid |
| 16 | `applyExposureGainKernel` | One valid pixel of warped B |
| 17 | `rowBoundsKernel` | One canvas row: inclusive overlap bounds |
| 18 | `seamEnergyKernel` | One canvas pixel: color/gradient/edge/boundary cost |
| 19 | `seamDpRowKernel` | One CTA advances the row-dependent DP; threads stride over ROI columns |
| 20 | `compositeKernel` | One canvas pixel: ownership or patch insertion mode |
| 21 | `blendPrepareKernel` | One patch pixel: two float layers and smoothstep mask |
| 22 | `pyrDownKernel` | One intermediate/output element in horizontal or vertical-decimation pass |
| 23 | `upsampleBilinearKernel` | One output pixel in pixel-center bilinear upsampling |
| 24 | `blendCombineKernel` | One pixel in Laplacian, coarse blend, reconstruction or byte-output mode |

### CPU/GPU responsibility

The GPU performs image-domain work. CPU performs projected-corner canvas geometry and matrix inversion, exposure median selection, final DP argmin/backtracking and five-row median smoothing, crop bounds/copy, and diagnostics. The ratio samples and DP backpointer data are small/necessary metadata transfers; the two full warped images stay on the GPU unless `collect_intermediates=true`.

### Numerical details preserved from V0

- Canvas uses V0's two-pixel margin and the same maximum dimension/pixel checks.
- Inverse warp uses bilinear sampling, closed source-coordinate bounds and independent validity masks.
- Exposure sampling starts at 2 and advances by 6 pixels in both axes; luma limits are 25 and 230, color-distance limit is 32, minimum count is 64, and gain clamp is `[0.97,1.03]`.
- Seam gradients are central differences of float grayscale, with zero gradients at the image border. Cost weights are color + `0.22*gradient_difference + 0.018*edge + 8/(distance_to_edge+4)`.
- The `1e9` invalid-overlap sentinel is written for diagnostic equivalence, but DP checks validity before energy accumulation, as in V0; invalid pixels are not traversed. DP predecessor step is at most 2 and transition penalty is `0.20*abs(dx)`. Strict comparison preserves tie behavior. CPU performs backtracking and median-of-five smoothing.
- `compositeKernel` uses `x > seam[y]`; equality belongs to A when both masks are valid.
- Pyramid construction uses the separable 5-tap `[1,4,6,4,1]/16` filter with Reflect101 boundaries, ceil-half dimensions, pixel-center bilinear upsampling and patch-local Laplacian reconstruction.

### Basic CUDA design trade-offs

The DP recurrence depends on the preceding row. To avoid one launch per row or unsupported grid-wide barriers, V1 uses one CTA and synchronizes that CTA after each row. Threads process columns in a grid-stride loop. This is a deliberately simple correctness-first baseline and may underutilize the T4 on wide ROIs. `pyrDownKernel` uses two launch modes (horizontal then vertical/decimation) to retain the same float intermediate as V0. `blendCombineKernel` has operation modes to avoid adding separate kernels for each pixel-wise sub-operation.

### Verification status

`test_stage6_warp_blend_policy` is compiled in CPU-only mode and covers the host-side geometry, exposure median, seam fallback/backtracking, crop and pyramid-level rules. It does not validate CUDA kernels. This package was created without `nvcc` or an NVIDIA device; build/runtime, Compute Sanitizer, V0/V1 image parity and timing must be checked on Google Colab Tesla T4. All six stage APIs now have source implementations (24/24 planned kernels), but the command-line end-to-end V1 orchestration remains incomplete.


## V1.7.1 – CUDA 13 NVCC constant-memory fix

The V1.7 Colab CUDA 13.0 build exposed an address-space error in
`Stage6V1.cu`: `kPyramidKernel` was a host-only namespace-scope `constexpr`
array but was read by `pyrDownKernel` device code. It is now declared as
`__device__ __constant__ float kPyramidKernel[5]`, placing the immutable
Gaussian coefficients in device constant memory. The five weights and their
order are unchanged, so this patch changes storage/address-space visibility,
not the pyramid algorithm.

Two unused declarations reported as NVCC warnings were also removed: the
unused Gaussian tap-count constant in `Stage1V1.cu` and unused coordinate
clamp helper in `Stage2V1.cu`. The Stage 1 helper that is actually used remains.

The source patch is based on the user's CUDA 13.0.88 build log. The current
editing environment has no `nvcc`, so the corrected CUDA build still needs
to be re-run on Colab before claiming compilation or runtime success.
