# CUDA V1 Basic CUDA — implementation status

## Target and build

- Primary target: Google Colab NVIDIA T4, compute capability 7.5 (`sm_75`).
- CPU-only configure/build remains independent of CUDA; `STITCH_ENABLE_CUDA=OFF` is default.
- CUDA V1 is selected by `--version 1` and runs the full panorama pipeline.
- `--cuda-smoke-test` is a separate runtime diagnostic, not a project version.

## Stream topology

1. Stream A: image A H2D → resampling → grayscale/Gaussian preprocessing → multi-scale Harris response/NMS → descriptor/RootSIFT.
2. Stream B: same stages independently for image B.
3. Both streams join before matching. Matching, Homography and Warp/Blend use a coordinator stream.

Page-locked staging buffers are used for primary image/keypoint/descriptor transfers. Device allocations for both branches are created before branch kernels are enqueued to avoid legacy `cudaMalloc` synchronization between the branches.

## Stage implementation

| Main PDF stage | Current CUDA implementation | Host-side support |
|---|---|---|
| Preprocessing | Area/Bilinear resize, RGB→gray, separable Gaussian | Dimension/sigma policy |
| Keypoint detection | Scale-space, gradient products, Harris response, reduction, NMS and subpixel refinement | Candidate ordering, spatial quotas, cross-scale duplicate policy |
| Description | Dominant orientation, 4×4×8 descriptor, RootSIFT; one descriptor/keypoint as configured by V0 | Feature metadata conversion and validation |
| Matching | Pairwise squared-L2, forward/reverse top-2, ratio and mutual check | Stable result ordering and physical-identity duplicate bookkeeping |
| Homography | Normalized 4-point DLT, hypothesis fit/scoring, inlier classification and refit kernels | Seeded PROSAC sample schedule, spatial sample checks, adaptive best-model control, hold-out validation |
| Warping and blending | Inverse warp, bilinear sampling, validity masks, exposure sampling/application, DP seam, multi-band pyramid/reconstruction, crop kernels | Canvas geometry, exposure median selection, crop diagnostics and Quality Gate |

The host-side items are small control/selection/validation operations; they do not replace the principal per-pixel, per-feature, or per-correspondence computations of the six stages. The detailed stage and device-kernel timing is emitted by a single full-pipeline run; no separate stage benchmark CLI is added.

## Internal implementation milestones (not CLI versions)

| Milestone | Scope |
|---|---|
| V1.1 | Resampling and preprocessing; two independent image streams |
| V1.2 | Multi-scale Harris detection and SIFT-like RootSIFT descriptor |
| V1.3 | GPU matching and GPU Homography fitting/scoring with host control |
| V1.4 | GPU inverse warp, exposure, DP seam and multi-band blending |
| V1 integration | Single `--version 1` pipeline; stage timing and Colab T4 validation |

## Timing semantics

- Stage timing for A/B branches reports the slower branch span (critical path), because the branches execute concurrently.
- `INPUT_IMAGES_H2D_TIME_MS` measures the two original image uploads.
- `FINAL_PANORAMA_D2H_TIME_MS` measures the final cropped panorama download. Intermediate metadata transfers are included in the stage that performs them, not in those two explicit transfer fields.
- `CUDA_MEASURED_STAGE_SPAN_SUM_MS` is the sum of measured stage spans; because streams overlap and host-side work exists, it is not a hardware counter for total GPU busy time or the sum of every individual kernel duration.
- Per-run averages follow one warm-up and at least five timed runs in the course notebook.

## Validation status

- CPU V0: configured and built with CUDA disabled; 11/11 regression tests pass in the development environment.
- CUDA V1 source and CLI integration: implemented as source code, including a full-pipeline `--version 1` path and two-stream A/B feature extraction.
- CUDA compilation/runtime: **not yet verified** because the development environment does not have `nvcc` or an NVIDIA GPU. Run `scripts/build_cuda_colab.sh` on the Colab T4 before reporting V1 timing or claiming runtime parity.
- Before V2, validate all dataset pairs/resolutions, save panoramas/logs, and review feature/match/inlier counts, Homography hold-out metrics and panorama quality against V0.
