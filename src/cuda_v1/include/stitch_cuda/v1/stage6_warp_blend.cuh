// Stage 6 V1 API: projective warp, exposure compensation, seam selection and
// seam-local multi-band blending. Pixel-domain computation is performed on
// the GPU; small geometry, median selection, seam backtracking/smoothing and
// final content-preserving crop remain on the CPU as in the V1 plan.
#pragma once

#include "stitch_cuda/cuda_stream.cuh"
#include "stitch/types.hpp"

#include <cstddef>
#include <vector>

namespace stitch_cuda::v1 {

struct Stage6WarpBlendTimingV1 {
    float input_upload_ms = 0.0f;
    float inverse_warp_ms = 0.0f;
    float exposure_ratio_kernel_ms = 0.0f;
    float exposure_ratio_download_ms = 0.0f;
    double exposure_median_ms = 0.0;
    float apply_gain_ms = 0.0f;
    float row_bounds_ms = 0.0f;
    float row_bounds_download_ms = 0.0f;
    float seam_energy_ms = 0.0f;
    float seam_dp_ms = 0.0f;
    float seam_metadata_download_ms = 0.0f;
    float seam_upload_ms = 0.0f;
    double seam_backtrack_ms = 0.0;
    float composite_ms = 0.0f;
    float blend_prepare_ms = 0.0f;
    float pyramid_and_reconstruction_ms = 0.0f;
    float output_download_ms = 0.0f;
    float debug_download_ms = 0.0f;
    double crop_ms = 0.0;
    float total_gpu_ms = 0.0f;
    double total_host_ms = 0.0;
};

struct Stage6WarpBlendDiagnosticsV1 {
    int canvas_width = 0;
    int canvas_height = 0;
    float exposure_gain = 1.0f;
    std::vector<int> seam_x_by_row;
    std::size_t seam_valid_overlap_rows = 0;
    std::size_t seam_invalid_rows = 0;
    double seam_mean_color_difference = 0.0;
    bool seam_color_diagnostic_available = false;
    stitch::PanoramaCropDiagnostics crop;

    // Populated only when collect_intermediates=true. These copies are intended
    // for V0/V1 parity dumps, not for the normal benchmark path.
    stitch::Image warped_a;
    stitch::Image warped_b;
    stitch::Image panorama_before_crop;
    std::vector<std::uint8_t> valid_a;
    std::vector<std::uint8_t> valid_b;
    std::vector<std::uint8_t> source_ownership;
    std::vector<std::uint8_t> overlap_mask;
    std::vector<std::uint8_t> seam_mask;
};

struct Stage6WarpBlendResultV1 {
    stitch::Image panorama;
    Stage6WarpBlendTimingV1 timing;
    Stage6WarpBlendDiagnosticsV1 diagnostics;
};

// Executes Stage 6 for an already estimated H(B->A). The two input images
// MUST be the original/native-resolution RGB images: V0 calls warpAndBlend()
// with the original images, while Stage 3 maps feature coordinates to native
// pixel-center coordinates before Stage 4/5 estimates H(B->A). Do not pass the
// resized working images used by the feature detector.
//
// CUDA kernels (11 in the V1 plan):
//   14 inverseWarpKernel          - one thread per output canvas pixel
//   15 collectExposureRatiosKernel- one thread per sparse overlap sample
//   16 applyExposureGainKernel    - one thread per warped pixel
//   17 rowBoundsKernel            - one thread per canvas row
//   18 seamEnergyKernel           - one thread per canvas pixel
//   19 seamDpRowKernel            - one CTA processes the row-dependent DP
//   20 compositeKernel            - ownership composite and patch insertion modes
//   21 blendPrepareKernel         - one thread per seam-patch pixel
//   22 pyrDownKernel              - separable horizontal/vertical pyramid passes
//   23 upsampleBilinearKernel     - one thread per upsampled pixel
//   24 blendCombineKernel         - Laplacian, coarse blend, reconstruction and byte output modes
//
// CPU work intentionally retained: projected canvas geometry, exposure median,
// DP backtracking and five-row median smoothing, crop bounds, diagnostics and
// final crop copy. Device buffers remain alive until the supplied stream has
// completed. `collect_intermediates` downloads large debug images/masks and
// should be disabled in performance measurements.
Stage6WarpBlendResultV1 runStage6WarpBlendV1(
    const stitch::Image& image_a,
    const stitch::Image& image_b,
    const stitch::Mat3& b_to_a,
    const stitch::RenderOptions& options,
    CudaStream& stream,
    bool collect_intermediates = false);

} // namespace stitch_cuda::v1
