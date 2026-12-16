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
