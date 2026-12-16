// ============================================================================
// CUDA V1 - STAGE 6: WARPING AND BLENDING
// ============================================================================
// This translation unit implements the eleven kernels in the agreed V1 plan.
// The code intentionally favors a direct, auditable mapping over V2/V3-style
// optimizations (texture objects, shared-memory tiling, kernel fusion, scans).
//
// V0 references:
//   src/warp_blend.cpp  : inverse warp, exposure, seam energy/DP, composite,
//                         canvas geometry, valid-content crop
//   src/blending.cpp    : seam-local Gaussian/Laplacian pyramid and reconstruction
//
// Stage 6 CPU/GPU split:
//   GPU: inverse warp, ratio collection, gain application, row bounds,
//        seam-energy map, DP recurrence, ownership composite, patch preparation,
//        Gaussian downsample, bilinear upsample and multi-band reconstruction.
//   CPU: projected canvas geometry, exposure median, DP backtracking and
//        five-row median smoothing, crop bounds/copy, optional diagnostics.
//
// No host function in this file changes the algorithms or configuration of V0.
// ============================================================================

#include "stitch_cuda/v1/stage6_warp_blend.cuh"
#include "stitch_cuda/v1/stage6_warp_blend_policy.hpp"

#include "stitch/config.hpp"
#include "stitch_cuda/cuda_buffer.cuh"
#include "stitch_cuda/cuda_check.cuh"
#include "stitch_cuda/cuda_timing.cuh"
#include "stitch_cuda/v1/cuda_v1_types.cuh"

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <utility>
#include <vector>

namespace stitch_cuda::v1 {
namespace {

constexpr int kBlock1D = 256;
constexpr int kBlock2D = 16;
constexpr int kThreadsPerDpBlock = 256;
constexpr float kLumaR = 0.299f;
constexpr float kLumaG = 0.587f;
constexpr float kLumaB = 0.114f;
// This coefficient table is read directly by device kernels. A plain
// namespace-scope constexpr variable is a host variable from NVCC's point of
// view, so it cannot be referenced from __global__ code. Place the immutable
// 5-tap Gaussian weights in CUDA constant memory instead.
__device__ __constant__ float kPyramidKernel[5] = {
    1.0f / 16.0f, 4.0f / 16.0f, 6.0f / 16.0f,
    4.0f / 16.0f, 1.0f / 16.0f};

enum class CompositeMode : int {
    Ownership = 0,
    ApplyBlendPatch = 1
};

enum class BlendCombineMode : int {
    SubtractUpsampled = 0,
    CoarseGaussianBlend = 1,
    ReconstructLaplacianLevel = 2,
    FeatherToBytes = 3,
    FloatRgbToBytes = 4
};

// --------------------------------------------------------------------------
// Small device helpers shared by the pixel kernels.
// --------------------------------------------------------------------------

__device__ __forceinline__ int clampIndex(int value, int length) {
    return value < 0 ? 0 : (value >= length ? length - 1 : value);
}

// Reflect101 is the exact boundary policy used by V0's Gaussian pyramid.
__device__ __forceinline__ int reflect101Device(int value, int length) {
    if (length <= 1) return 0;
    while (value < 0 || value >= length) {
        if (value < 0) value = -value;
        else value = 2 * length - value - 2;
    }
    return value;
}

__device__ __forceinline__ bool projectivePointDevice(
    const double* h, double x, double y, double& out_x, double& out_y) {
    const double z = h[6] * x + h[7] * y + h[8];
    if (!isfinite(z) || fabs(z) < 1.0e-12) return false;
    out_x = (h[0] * x + h[1] * y + h[2]) / z;
    out_y = (h[3] * x + h[4] * y + h[5]) / z;
    return isfinite(out_x) && isfinite(out_y);
}

__device__ __forceinline__ void bilinearRgbDevice(
    const unsigned char* image, int width, int height,
    double x, double y, unsigned char* output) {
    // The caller has already checked x/y are inside the closed source bounds.
    // Keep V0's floor -> clamp integer neighbors -> fractional alpha ordering.
    const int x0 = clampIndex(static_cast<int>(floor(x)), width);
    const int y0 = clampIndex(static_cast<int>(floor(y)), height);
    const int x1 = min(x0 + 1, width - 1);
    const int y1 = min(y0 + 1, height - 1);
    const double ax = x - x0;
    const double ay = y - y0;
    const std::size_t i00 = (static_cast<std::size_t>(y0) * width + x0) * 3;
    const std::size_t i10 = (static_cast<std::size_t>(y0) * width + x1) * 3;
    const std::size_t i01 = (static_cast<std::size_t>(y1) * width + x0) * 3;
    const std::size_t i11 = (static_cast<std::size_t>(y1) * width + x1) * 3;
    for (int channel = 0; channel < 3; ++channel) {
        const double p00 = image[i00 + channel];
        const double p10 = image[i10 + channel];
        const double p01 = image[i01 + channel];
        const double p11 = image[i11 + channel];
        const double value = (1.0 - ay) * ((1.0 - ax) * p00 + ax * p10) +
                             ay * ((1.0 - ax) * p01 + ax * p11);
        long long rounded = llround(value);
        if (rounded < 0) rounded = 0;
        if (rounded > 255) rounded = 255;
        output[channel] = static_cast<unsigned char>(rounded);
    }
}

__device__ __forceinline__ float grayAtDevice(
    const unsigned char* image, int width, int x, int y) {
    const std::size_t index =
        (static_cast<std::size_t>(y) * width + x) * 3;
    return kLumaR * image[index] +
           kLumaG * image[index + 1] +
           kLumaB * image[index + 2];
}

__device__ __forceinline__ unsigned char saturateRoundByte(float value) {
    const long rounded = lroundf(value);
    return static_cast<unsigned char>(rounded < 0 ? 0 : (rounded > 255 ? 255 : rounded));
}

// --------------------------------------------------------------------------
// KERNEL 14 - inverseWarpKernel
// One thread owns one canvas pixel and independently samples A and B through
// their canvas-to-source inverse transforms. Output masks are independent.
// --------------------------------------------------------------------------
__global__ void inverseWarpKernel(
    const unsigned char* __restrict__ image_a,
    int image_a_width, int image_a_height,
    const unsigned char* __restrict__ image_b,
    int image_b_width, int image_b_height,
    const double* __restrict__ canvas_to_a,
    const double* __restrict__ canvas_to_b,
    unsigned char* __restrict__ warped_a,
    unsigned char* __restrict__ warped_b,
    unsigned char* __restrict__ valid_a,
    unsigned char* __restrict__ valid_b,
    int canvas_width, int canvas_height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= canvas_width || y >= canvas_height) return;

    const std::size_t pixel = static_cast<std::size_t>(y) * canvas_width + x;
    const std::size_t rgb = pixel * 3;
    valid_a[pixel] = 0;
    valid_b[pixel] = 0;
    warped_a[rgb] = warped_a[rgb + 1] = warped_a[rgb + 2] = 0;
    warped_b[rgb] = warped_b[rgb + 1] = warped_b[rgb + 2] = 0;

    double source_x = 0.0;
    double source_y = 0.0;
    const bool inside_a =
        projectivePointDevice(canvas_to_a, x, y, source_x, source_y) &&
        source_x >= 0.0 && source_y >= 0.0 &&
        source_x <= image_a_width - 1.0 && source_y <= image_a_height - 1.0;
    if (inside_a) {
        bilinearRgbDevice(image_a, image_a_width, image_a_height,
                          source_x, source_y, warped_a + rgb);
        valid_a[pixel] = 1;
    }

    const bool inside_b =
        projectivePointDevice(canvas_to_b, x, y, source_x, source_y) &&
        source_x >= 0.0 && source_y >= 0.0 &&
        source_x <= image_b_width - 1.0 && source_y <= image_b_height - 1.0;
    if (inside_b) {
        bilinearRgbDevice(image_b, image_b_width, image_b_height,
                          source_x, source_y, warped_b + rgb);
        valid_b[pixel] = 1;
    }
}

// --------------------------------------------------------------------------
// KERNEL 15 - collectExposureRatiosKernel
// One thread handles one deterministic sparse sample (x=2+6*sx, y=2+6*sy).
// The output flag/ratio arrays are index-stable; CPU performs nth_element.
// --------------------------------------------------------------------------
__global__ void collectExposureRatiosKernel(
    const unsigned char* __restrict__ warped_a,
    const unsigned char* __restrict__ warped_b,
    const unsigned char* __restrict__ valid_a,
    const unsigned char* __restrict__ valid_b,
    float* __restrict__ ratios,
    unsigned char* __restrict__ ratio_valid,
    int width, int height, int samples_x, int sample_count) {
    const int sample = blockIdx.x * blockDim.x + threadIdx.x;
    if (sample >= sample_count) return;
    ratio_valid[sample] = 0;
    ratios[sample] = 1.0f;

    const int sample_x = sample % samples_x;
    const int sample_y = sample / samples_x;
    const int x = 2 + sample_x * 6;
    const int y = 2 + sample_y * 6;
    if (x >= width || y >= height) return;
    const std::size_t pixel = static_cast<std::size_t>(y) * width + x;
    if (!valid_a[pixel] || !valid_b[pixel]) return;

    const std::size_t rgb = pixel * 3;
    const int ar = warped_a[rgb];
    const int ag = warped_a[rgb + 1];
    const int ab = warped_a[rgb + 2];
    const int br = warped_b[rgb];
    const int bg = warped_b[rgb + 1];
    const int bb = warped_b[rgb + 2];
    const float luma_a = kLumaR * ar + kLumaG * ag + kLumaB * ab;
    const float luma_b = kLumaR * br + kLumaG * bg + kLumaB * bb;
    if (luma_a < 25.0f || luma_a > 230.0f ||
        luma_b < 25.0f || luma_b > 230.0f) return;

    const float colour_distance =
        (abs(ar - br) + abs(ag - bg) + abs(ab - bb)) / 3.0f;
    if (colour_distance > 32.0f) return;

    ratios[sample] = luma_a / fmaxf(luma_b, 1.0f);
    ratio_valid[sample] = 1;
}

// --------------------------------------------------------------------------
// KERNEL 16 - applyExposureGainKernel
// One thread handles one output pixel. Only valid B pixels are adjusted.
// The host skips this launch when |gain-1| < 1e-4, matching V0.
// --------------------------------------------------------------------------
__global__ void applyExposureGainKernel(
    unsigned char* __restrict__ image,
    const unsigned char* __restrict__ valid_mask,
    int pixel_count, float gain) {
    const int pixel = blockIdx.x * blockDim.x + threadIdx.x;
    if (pixel >= pixel_count || !valid_mask[pixel]) return;
    const std::size_t rgb = static_cast<std::size_t>(pixel) * 3;
    image[rgb] = saturateRoundByte(image[rgb] * gain);
    image[rgb + 1] = saturateRoundByte(image[rgb + 1] * gain);
    image[rgb + 2] = saturateRoundByte(image[rgb + 2] * gain);
}

// --------------------------------------------------------------------------
// KERNEL 17 - rowBoundsKernel
// One thread scans one canvas row and records the inclusive min/max x positions
// where both source validity masks are set. This reproduces V0's row bounds.
// --------------------------------------------------------------------------
__global__ void rowBoundsKernel(
    const unsigned char* __restrict__ valid_a,
    const unsigned char* __restrict__ valid_b,
    int* __restrict__ row_min,
    int* __restrict__ row_max,
    int width, int height) {
    const int y = blockIdx.x * blockDim.x + threadIdx.x;
    if (y >= height) return;
    int left = width;
    int right = -1;
    const std::size_t row = static_cast<std::size_t>(y) * width;
    for (int x = 0; x < width; ++x) {
        const std::size_t i = row + x;
        if (valid_a[i] && valid_b[i]) {
            left = min(left, x);
            right = max(right, x);
        }
    }
    row_min[y] = left;
    row_max[y] = right;
}

// --------------------------------------------------------------------------
// KERNEL 18 - seamEnergyKernel
// One thread handles one canvas pixel. Grayscale values are evaluated from the
// warped RGB bytes using V0's float coefficients; central-difference gradients
// are zero on the outer image border. Invalid overlap entries receive V0's
// 1e9 sentinel, but the DP kernel checks the validity mask and never adds this
// sentinel to a path (matching the actual V0 control flow).
// --------------------------------------------------------------------------
__global__ void seamEnergyKernel(
    const unsigned char* __restrict__ warped_a,
    const unsigned char* __restrict__ warped_b,
    const unsigned char* __restrict__ valid_a,
    const unsigned char* __restrict__ valid_b,
    const int* __restrict__ row_min,
    const int* __restrict__ row_max,
    double* __restrict__ energy,
    int width, int height, double invalid_penalty) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= width || y >= height) return;
    const std::size_t pixel = static_cast<std::size_t>(y) * width + x;
    if (!valid_a[pixel] || !valid_b[pixel]) {
        energy[pixel] = invalid_penalty;
        return;
    }

    const std::size_t rgb = pixel * 3;
    const int colour_r = abs(static_cast<int>(warped_a[rgb]) - static_cast<int>(warped_b[rgb]));
    const int colour_g = abs(static_cast<int>(warped_a[rgb + 1]) - static_cast<int>(warped_b[rgb + 1]));
    const int colour_b = abs(static_cast<int>(warped_a[rgb + 2]) - static_cast<int>(warped_b[rgb + 2]));
    const double colour = (colour_r + colour_g + colour_b) / 3.0;

    float gx_a = 0.0f, gy_a = 0.0f, gx_b = 0.0f, gy_b = 0.0f;
    if (x > 0 && x < width - 1) {
        gx_a = 0.5f * (grayAtDevice(warped_a, width, x + 1, y) -
                       grayAtDevice(warped_a, width, x - 1, y));
        gx_b = 0.5f * (grayAtDevice(warped_b, width, x + 1, y) -
                       grayAtDevice(warped_b, width, x - 1, y));
    }
    if (y > 0 && y < height - 1) {
        gy_a = 0.5f * (grayAtDevice(warped_a, width, x, y + 1) -
                       grayAtDevice(warped_a, width, x, y - 1));
        gy_b = 0.5f * (grayAtDevice(warped_b, width, x, y + 1) -
                       grayAtDevice(warped_b, width, x, y - 1));
    }

    // V0 stores gx/gy as float vectors. The two absolute differences are added
    // in float first, then promoted to double for the weighted energy sum. Keep
    // that intermediate precision/order instead of widening each term early.
    const float gradient_difference_float =
        fabsf(gx_a - gx_b) + fabsf(gy_a - gy_b);
    const float edge_float = fabsf(gx_a) + fabsf(gy_a) +
                             fabsf(gx_b) + fabsf(gy_b);
    const double gradient_difference = static_cast<double>(gradient_difference_float);
    const double edge = static_cast<double>(edge_float);
    const int distance_to_edge = min(x - row_min[y], row_max[y] - x);
    const double boundary_penalty = 8.0 / (distance_to_edge + 4.0);
    energy[pixel] = colour + 0.22 * gradient_difference +
                    0.018 * edge + boundary_penalty;
}

// --------------------------------------------------------------------------
// KERNEL 19 - seamDpRowKernel
// One CUDA block advances the top-to-bottom dynamic program. Threads cover the
// ROI columns in a grid-stride loop; __syncthreads() is the row barrier. A single
// block is intentional: ordinary CUDA blocks cannot globally synchronize, and
// this Basic CUDA version keeps the recurrence correct without cooperative-grid
// launch requirements. Wider/multi-CTA DP is a possible measured optimization.
// The kernel writes one int8 predecessor dx for each ROI cell and the final row
// costs. CPU performs only the serial argmin/backtracking/median post-process.
// --------------------------------------------------------------------------
__global__ void seamDpRowKernel(
    const double* __restrict__ energy,
    const unsigned char* __restrict__ valid_a,
    const unsigned char* __restrict__ valid_b,
    const int* __restrict__ row_min,
    const int* __restrict__ row_max,
    double* __restrict__ previous_cost,
    double* __restrict__ current_cost,
    double* __restrict__ final_cost,
    signed char* __restrict__ backpointer,
    int canvas_width,
    int min_x,
    int min_y,
    int roi_width,
    int roi_height,
    double infinity) {
    if (blockIdx.x != 0) return;
    double* previous = previous_cost;
    double* current = current_cost;

    for (int ry = 0; ry < roi_height; ++ry) {
        const int y = min_y + ry;
        const int row_left = row_min[y];
        const int row_right = row_max[y];
        const bool empty_row = row_right < row_left;

        for (int rx = threadIdx.x; rx < roi_width; rx += blockDim.x) {
            const std::size_t back_index =
                static_cast<std::size_t>(ry) * roi_width + rx;
            if (empty_row) {
                current[rx] = (ry == 0) ? infinity : previous[rx];
                backpointer[back_index] = 0;
                continue;
            }

            const int x = min_x + rx;
            if (x < row_left || x > row_right) {
                current[rx] = infinity;
                backpointer[back_index] = 0;
                continue;
            }
            const std::size_t pixel = static_cast<std::size_t>(y) * canvas_width + x;
            if (!valid_a[pixel] || !valid_b[pixel]) {
                // V0 skips invalid x positions after filling current with +inf.
                // The 1e9 energy sentinel is therefore not accumulated.
                current[rx] = infinity;
                backpointer[back_index] = 0;
                continue;
            }

            const double pixel_energy = energy[pixel];
            if (ry == 0) {
                current[rx] = pixel_energy;
                backpointer[back_index] = 0;
                continue;
            }

            double best_cost = infinity;
            int best_dx = 0;
            for (int dx = -2; dx <= 2; ++dx) {
                const int predecessor_x = rx + dx;
                if (predecessor_x < 0 || predecessor_x >= roi_width) continue;
                const double candidate = previous[predecessor_x] + 0.20 * abs(dx);
                // Strict '<' and ascending dx preserve V0's tie-breaking.
                if (candidate < best_cost) {
                    best_cost = candidate;
                    best_dx = dx;
                }
            }
            if (isfinite(best_cost)) {
                current[rx] = pixel_energy + best_cost;
                backpointer[back_index] = static_cast<signed char>(best_dx);
            } else {
                current[rx] = infinity;
                backpointer[back_index] = 0;
            }
        }

        // Every thread must finish writing its columns before any thread reads
        // the new row. The pointer swap is identical on all threads in the CTA.
        __syncthreads();
        double* temporary = previous;
        previous = current;
        current = temporary;
        __syncthreads();
    }

    for (int rx = threadIdx.x; rx < roi_width; rx += blockDim.x) {
        final_cost[rx] = previous[rx];
    }
}

// --------------------------------------------------------------------------
// KERNEL 20 - compositeKernel
// Mode 0 builds the hard ownership panorama. Mode 1 inserts the final blended
// patch into that already-composited canvas. Both modes use one thread per
// canvas pixel and preserve V0's strict x > seam[y] decision for ownership.
// --------------------------------------------------------------------------
__global__ void compositeKernel(
    const unsigned char* __restrict__ warped_a,
    const unsigned char* __restrict__ warped_b,
    const unsigned char* __restrict__ valid_a,
    const unsigned char* __restrict__ valid_b,
    const int* __restrict__ seam,
    const unsigned char* __restrict__ blend_patch,
    unsigned char* __restrict__ panorama,
    int canvas_width, int canvas_height,
    int patch_x0, int patch_width, int patch_height,
    int mode) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= canvas_width || y >= canvas_height) return;
    const std::size_t pixel = static_cast<std::size_t>(y) * canvas_width + x;
    const std::size_t rgb = pixel * 3;

    if (mode == static_cast<int>(CompositeMode::ApplyBlendPatch)) {
        const int patch_x = x - patch_x0;
        if (patch_x < 0 || patch_x >= patch_width || y >= patch_height) return;
        const std::size_t patch_rgb =
            (static_cast<std::size_t>(y) * patch_width + patch_x) * 3;
        panorama[rgb] = blend_patch[patch_rgb];
        panorama[rgb + 1] = blend_patch[patch_rgb + 1];
        panorama[rgb + 2] = blend_patch[patch_rgb + 2];
        return;
    }

    const bool has_a = valid_a[pixel] != 0;
    const bool has_b = valid_b[pixel] != 0;
    if (!has_a && !has_b) {
        panorama[rgb] = panorama[rgb + 1] = panorama[rgb + 2] = 0;
        return;
    }
    const bool choose_b = has_b && (!has_a || x > seam[y]);
    const unsigned char* source = choose_b ? warped_b + rgb : warped_a + rgb;
    panorama[rgb] = source[0];
    panorama[rgb + 1] = source[1];
    panorama[rgb + 2] = source[2];
}

// --------------------------------------------------------------------------
// KERNEL 21 - blendPrepareKernel
// One thread prepares one pixel in the seam-local patch. It reproduces V0's
// validity fallback for the two float source layers and constructs the cubic
// smoothstep mask. Feather mode uses the safe-radius rule from featherBlendPatch.
// --------------------------------------------------------------------------
__global__ void blendPrepareKernel(
    const unsigned char* __restrict__ warped_a,
    const unsigned char* __restrict__ warped_b,
    const unsigned char* __restrict__ valid_a,
    const unsigned char* __restrict__ valid_b,
    const int* __restrict__ seam,
    float* __restrict__ base_a,
    float* __restrict__ base_b,
    float* __restrict__ base_mask,
    int full_width,
    int patch_x0,
    int patch_width,
    int patch_height,
    int blend_radius,
    int multi_band_mode) {
    const int patch_x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (patch_x >= patch_width || y >= patch_height) return;
    const int x = patch_x0 + patch_x;
    const std::size_t full_pixel = static_cast<std::size_t>(y) * full_width + x;
    const std::size_t out_pixel = static_cast<std::size_t>(y) * patch_width + patch_x;
    const bool has_a = valid_a[full_pixel] != 0;
    const bool has_b = valid_b[full_pixel] != 0;

    const std::size_t full_rgb = full_pixel * 3;
    const std::size_t out_rgb = out_pixel * 3;
    for (int c = 0; c < 3; ++c) {
        const float value_a = has_a ? warped_a[full_rgb + c]
                                    : (has_b ? warped_b[full_rgb + c] : 0.0f);
        const float value_b = has_b ? warped_b[full_rgb + c]
                                    : (has_a ? warped_a[full_rgb + c] : value_a);
        base_a[out_rgb + c] = value_a;
        base_b[out_rgb + c] = value_b;
    }

    float t = 0.0f;
    if (has_a && has_b) {
        const float signed_distance = static_cast<float>(x - seam[y]);
        const float radius = multi_band_mode
            ? static_cast<float>(blend_radius)
            : static_cast<float>(max(1, blend_radius));
        t = fminf(1.0f, fmaxf(0.0f,
            0.5f + signed_distance / (2.0f * radius)));
        t = t * t * (3.0f - 2.0f * t);
    } else if (has_b) {
        t = 1.0f;
    }
    base_mask[out_pixel] = t;
}

// --------------------------------------------------------------------------
// KERNEL 22 - pyrDownKernel
// One thread computes one output element. The same kernel has two pass modes:
//   mode 0: horizontal 5-tap convolution at full source dimensions;
//   mode 1: vertical 5-tap convolution while sampling source rows/columns at
//           even coordinates to create ceil(width/2) x ceil(height/2).
// Keeping the intermediate float buffer makes the arithmetic order match V0's
// separable Gaussian downsample. Both passes use Reflect101 boundaries.
// --------------------------------------------------------------------------
__global__ void pyrDownKernel(
    const float* __restrict__ source,
    float* __restrict__ destination,
    int source_width,
    int source_height,
    int channels,
    int mode,
    int output_width,
    int output_height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= output_width || y >= output_height) return;

    for (int channel = 0; channel < channels; ++channel) {
        float sum = 0.0f;
        if (mode == 0) {
            for (int k = -2; k <= 2; ++k) {
                const int sx = reflect101Device(x + k, source_width);
                const std::size_t i =
                    (static_cast<std::size_t>(y) * source_width + sx) * channels + channel;
                sum += kPyramidKernel[k + 2] * source[i];
            }
        } else {
            const int source_x = 2 * x;
            const int source_y = 2 * y;
            for (int k = -2; k <= 2; ++k) {
                const int sy = reflect101Device(source_y + k, source_height);
                const std::size_t i =
                    (static_cast<std::size_t>(sy) * source_width + source_x) * channels + channel;
                sum += kPyramidKernel[k + 2] * source[i];
            }
        }
        destination[(static_cast<std::size_t>(y) * output_width + x) * channels + channel] = sum;
    }
}

// --------------------------------------------------------------------------
// KERNEL 23 - upsampleBilinearKernel
// One thread computes one target pixel. Pixel-center coordinates, floor,
// clamping and fractional interpolation match V0's upsampleBilinear helper.
// --------------------------------------------------------------------------
__global__ void upsampleBilinearKernel(
    const float* __restrict__ source,
    float* __restrict__ output,
    int source_width, int source_height,
    int output_width, int output_height,
    int channels) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= output_width || y >= output_height) return;

    const double scale_x = static_cast<double>(source_width) / output_width;
    const double scale_y = static_cast<double>(source_height) / output_height;
    const double fx = (x + 0.5) * scale_x - 0.5;
    const double fy = (y + 0.5) * scale_y - 0.5;
    const int x0_unclamped = static_cast<int>(floor(fx));
    const int y0_unclamped = static_cast<int>(floor(fy));
    const int x0 = clampIndex(x0_unclamped, source_width);
    const int x1 = clampIndex(x0_unclamped + 1, source_width);
    const int y0 = clampIndex(y0_unclamped, source_height);
    const int y1 = clampIndex(y0_unclamped + 1, source_height);
    const float ax = static_cast<float>(fmin(1.0, fmax(0.0, fx - x0_unclamped)));
    const float ay = static_cast<float>(fmin(1.0, fmax(0.0, fy - y0_unclamped)));

    for (int channel = 0; channel < channels; ++channel) {
        const std::size_t i00 = (static_cast<std::size_t>(y0) * source_width + x0) * channels + channel;
        const std::size_t i10 = (static_cast<std::size_t>(y0) * source_width + x1) * channels + channel;
        const std::size_t i01 = (static_cast<std::size_t>(y1) * source_width + x0) * channels + channel;
        const std::size_t i11 = (static_cast<std::size_t>(y1) * source_width + x1) * channels + channel;
        const float top = source[i00] * (1.0f - ax) + source[i10] * ax;
        const float bottom = source[i01] * (1.0f - ax) + source[i11] * ax;
        output[(static_cast<std::size_t>(y) * output_width + x) * channels + channel] =
            top * (1.0f - ay) + bottom * ay;
    }
}

// --------------------------------------------------------------------------
// KERNEL 24 - blendCombineKernel
// A mode-driven, auditable kernel used for the distinct pixel-wise operations
// in V0's multi-band pipeline:
//   0: Laplacian = Gaussian(level) - upsample(Gaussian(level+1));
//   1: coarsest Gaussian blend using the coarsest soft mask;
//   2: reconstruction = upsample(previous) + masked Laplacian bands;
//   3: feather ablation, directly blend base RGB layers and emit bytes;
//   4: convert final reconstructed RGB float patch to saturated bytes.
// --------------------------------------------------------------------------
__global__ void blendCombineKernel(
    const float* __restrict__ data0,
    const float* __restrict__ data1,
    const float* __restrict__ data2,
    const float* __restrict__ data3,
    float* __restrict__ float_output,
    unsigned char* __restrict__ byte_output,
    int width, int height, int mode) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= width || y >= height) return;
    const std::size_t pixel = static_cast<std::size_t>(y) * width + x;
    const std::size_t rgb = pixel * 3;

    if (mode == static_cast<int>(BlendCombineMode::SubtractUpsampled)) {
        float_output[rgb] = data0[rgb] - data1[rgb];
        float_output[rgb + 1] = data0[rgb + 1] - data1[rgb + 1];
        float_output[rgb + 2] = data0[rgb + 2] - data1[rgb + 2];
    } else if (mode == static_cast<int>(BlendCombineMode::CoarseGaussianBlend)) {
        const float t = data2[pixel];
        float_output[rgb] = data0[rgb] * (1.0f - t) + data1[rgb] * t;
        float_output[rgb + 1] = data0[rgb + 1] * (1.0f - t) + data1[rgb + 1] * t;
        float_output[rgb + 2] = data0[rgb + 2] * (1.0f - t) + data1[rgb + 2] * t;
    } else if (mode == static_cast<int>(BlendCombineMode::ReconstructLaplacianLevel)) {
        const float t = data3[pixel];
        // Parentheses preserve V0's `up += la*(1-t) + lb*t` evaluation order.
        float_output[rgb] = data0[rgb] +
            (data1[rgb] * (1.0f - t) + data2[rgb] * t);
        float_output[rgb + 1] = data0[rgb + 1] +
            (data1[rgb + 1] * (1.0f - t) + data2[rgb + 1] * t);
        float_output[rgb + 2] = data0[rgb + 2] +
            (data1[rgb + 2] * (1.0f - t) + data2[rgb + 2] * t);
    } else if (mode == static_cast<int>(BlendCombineMode::FeatherToBytes)) {
        const float t = data2[pixel];
        byte_output[rgb] = saturateRoundByte(data0[rgb] * (1.0f - t) + data1[rgb] * t);
        byte_output[rgb + 1] = saturateRoundByte(data0[rgb + 1] * (1.0f - t) + data1[rgb + 1] * t);
        byte_output[rgb + 2] = saturateRoundByte(data0[rgb + 2] * (1.0f - t) + data1[rgb + 2] * t);
    } else {
        byte_output[rgb] = saturateRoundByte(data0[rgb]);
        byte_output[rgb + 1] = saturateRoundByte(data0[rgb + 1]);
        byte_output[rgb + 2] = saturateRoundByte(data0[rgb + 2]);
    }
}

// --------------------------------------------------------------------------
// Launch/timing utilities and pyramid ownership.
// --------------------------------------------------------------------------

template <typename Callable>
float measureGpuOperation(cudaStream_t stream, Callable&& operation) {
    CudaEventTimer timer;
    timer.start(stream);
    operation();
    STITCH_CUDA_CHECK(cudaGetLastError());
    timer.stop(stream);
    return timer.elapsedMilliseconds();
}

struct PyramidLevelBuffers {
    int width = 0;
    int height = 0;
    DeviceBuffer<float> gaussian_a;
    DeviceBuffer<float> gaussian_b;
    DeviceBuffer<float> gaussian_mask;
    DeviceBuffer<float> laplacian_a;
    DeviceBuffer<float> laplacian_b;
};

void launchPyrDown(const float* source, float* temporary, float* output,
                   int width, int height, int channels,
                   cudaStream_t stream) {
    const dim3 block(kBlock2D, kBlock2D);
    const dim3 horizontal_grid((width + block.x - 1) / block.x,
                               (height + block.y - 1) / block.y);
    pyrDownKernel<<<horizontal_grid, block, 0, stream>>>(
        source, temporary, width, height, channels, 0, width, height);
    STITCH_CUDA_CHECK(cudaGetLastError());

    const int output_width = std::max(1, (width + 1) / 2);
    const int output_height = std::max(1, (height + 1) / 2);
    const dim3 output_grid((output_width + block.x - 1) / block.x,
                           (output_height + block.y - 1) / block.y);
    pyrDownKernel<<<output_grid, block, 0, stream>>>(
        temporary, output, width, height, channels, 1,
        output_width, output_height);
    STITCH_CUDA_CHECK(cudaGetLastError());
}

void launchUpsample(const float* source, float* output,
                    int source_width, int source_height,
                    int output_width, int output_height,
                    int channels, cudaStream_t stream) {
    const dim3 block(kBlock2D, kBlock2D);
    const dim3 grid((output_width + block.x - 1) / block.x,
                    (output_height + block.y - 1) / block.y);
    upsampleBilinearKernel<<<grid, block, 0, stream>>>(
        source, output, source_width, source_height,
        output_width, output_height, channels);
    STITCH_CUDA_CHECK(cudaGetLastError());
}

void launchBlendCombine(const float* data0, const float* data1,
                        const float* data2, const float* data3,
                        float* float_output, unsigned char* byte_output,
                        int width, int height, BlendCombineMode mode,
                        cudaStream_t stream) {
    const dim3 block(kBlock2D, kBlock2D);
    const dim3 grid((width + block.x - 1) / block.x,
                    (height + block.y - 1) / block.y);
    blendCombineKernel<<<grid, block, 0, stream>>>(
        data0, data1, data2, data3, float_output, byte_output,
        width, height, static_cast<int>(mode));
    STITCH_CUDA_CHECK(cudaGetLastError());
}

std::size_t checkedElements(int width, int height, std::size_t channels) {
    if (width <= 0 || height <= 0 || channels == 0) {
        throw std::invalid_argument("Stage 6 received invalid buffer dimensions.");
    }
    const std::size_t w = static_cast<std::size_t>(width);
    const std::size_t h = static_cast<std::size_t>(height);
    if (w > std::numeric_limits<std::size_t>::max() / h ||
        w * h > std::numeric_limits<std::size_t>::max() / channels) {
        throw std::overflow_error("Stage 6 buffer size overflow.");
    }
    return w * h * channels;
}

void copyCrop(const stitch::Image& canvas, const stitch::Rect& crop,
              stitch::Image& output) {
    output.width = crop.width;
    output.height = crop.height;
    output.pixels.resize(checkedElements(crop.width, crop.height, 3));
    for (int y = 0; y < crop.height; ++y) {
        const unsigned char* source = canvas.pixel(crop.x, crop.y + y);
        unsigned char* destination = output.pixel(0, y);
        std::copy(source, source + static_cast<std::size_t>(crop.width) * 3,
                  destination);
    }
}

} // namespace

// ============================================================================
// Stage 6 public orchestration API
// ============================================================================
Stage6WarpBlendResultV1 runStage6WarpBlendV1(
    const stitch::Image& image_a,
    const stitch::Image& image_b,
    const stitch::Mat3& b_to_a,
    const stitch::RenderOptions& options,
    CudaStream& stream,
    bool collect_intermediates) {
    using Clock = std::chrono::steady_clock;
    const auto host_start = Clock::now();
    if (image_a.empty() || image_b.empty()) {
        throw std::invalid_argument("Both input images must be valid before Stage 6.");
    }

    Stage6WarpBlendResultV1 result;
    auto& timing = result.timing;
    auto& diagnostics = result.diagnostics;
    const cudaStream_t cuda_stream = stream.get();

    // Canvas geometry is small host-side metadata and uses exactly V0's corner
    // projection, ceil/floor bounds, two-pixel margin and inverse transforms.
    Stage6CanvasGeometryHostV1 geometry;
    std::string geometry_error;
    if (!computeStage6CanvasGeometryHostV1(
            image_a.width, image_a.height, image_b.width, image_b.height,
            b_to_a, geometry, &geometry_error)) {
        throw std::runtime_error(geometry_error);
    }
    const int canvas_width = geometry.canvas_width;
    const int canvas_height = geometry.canvas_height;
    const std::size_t pixel_count = checkedElements(canvas_width, canvas_height, 1);
    const std::size_t rgb_count = checkedElements(canvas_width, canvas_height, 3);
    diagnostics.canvas_width = canvas_width;
    diagnostics.canvas_height = canvas_height;

    DeviceBuffer<unsigned char> device_image_a(image_a.pixels.size());
    DeviceBuffer<unsigned char> device_image_b(image_b.pixels.size());
    DeviceBuffer<double> device_canvas_to_a(9);
    DeviceBuffer<double> device_canvas_to_b(9);
    DeviceBuffer<unsigned char> device_warped_a(rgb_count);
    DeviceBuffer<unsigned char> device_warped_b(rgb_count);
    DeviceBuffer<unsigned char> device_valid_a(pixel_count);
    DeviceBuffer<unsigned char> device_valid_b(pixel_count);

    timing.input_upload_ms = measureGpuOperation(cuda_stream, [&] {
        device_image_a.copyFromHost(image_a.pixels.data(), image_a.pixels.size(), cuda_stream);
        device_image_b.copyFromHost(image_b.pixels.data(), image_b.pixels.size(), cuda_stream);
        device_canvas_to_a.copyFromHost(geometry.canvas_to_a, 9, cuda_stream);
        device_canvas_to_b.copyFromHost(geometry.canvas_to_b, 9, cuda_stream);
    });

    const dim3 block2d(kBlock2D, kBlock2D);
    const dim3 canvas_grid((canvas_width + block2d.x - 1) / block2d.x,
                           (canvas_height + block2d.y - 1) / block2d.y);

    // K14: inverse projective warp of both source images into one canvas.
    timing.inverse_warp_ms = measureGpuOperation(cuda_stream, [&] {
        inverseWarpKernel<<<canvas_grid, block2d, 0, cuda_stream>>>(
            device_image_a.data(), image_a.width, image_a.height,
            device_image_b.data(), image_b.width, image_b.height,
            device_canvas_to_a.data(), device_canvas_to_b.data(),
            device_warped_a.data(), device_warped_b.data(),
            device_valid_a.data(), device_valid_b.data(),
            canvas_width, canvas_height);
    });

    // K15 + host median: preserve the sparse V0 sample grid and robust filters.
    float exposure_gain = 1.0f;
    if (options.exposure_compensation) {
        const int samples_x = canvas_width > 2 ? (canvas_width - 3) / 6 + 1 : 0;
        const int samples_y = canvas_height > 2 ? (canvas_height - 3) / 6 + 1 : 0;
        const int sample_count = samples_x * samples_y;
        if (sample_count > 0) {
            DeviceBuffer<float> device_ratios(static_cast<std::size_t>(sample_count));
            DeviceBuffer<unsigned char> device_ratio_valid(static_cast<std::size_t>(sample_count));
            timing.exposure_ratio_kernel_ms = measureGpuOperation(cuda_stream, [&] {
                const int blocks = (sample_count + kBlock1D - 1) / kBlock1D;
                collectExposureRatiosKernel<<<blocks, kBlock1D, 0, cuda_stream>>>(
                    device_warped_a.data(), device_warped_b.data(),
                    device_valid_a.data(), device_valid_b.data(),
                    device_ratios.data(), device_ratio_valid.data(),
                    canvas_width, canvas_height, samples_x, sample_count);
            });
            std::vector<float> host_ratios(static_cast<std::size_t>(sample_count));
            std::vector<unsigned char> host_ratio_valid(static_cast<std::size_t>(sample_count));
            timing.exposure_ratio_download_ms = measureGpuOperation(cuda_stream, [&] {
                device_ratios.copyToHost(host_ratios.data(), host_ratios.size(), cuda_stream);
                device_ratio_valid.copyToHost(host_ratio_valid.data(), host_ratio_valid.size(), cuda_stream);
            });
            std::vector<float> valid_ratios;
            valid_ratios.reserve(host_ratios.size());
            for (std::size_t i = 0; i < host_ratios.size(); ++i) {
                if (host_ratio_valid[i]) valid_ratios.push_back(host_ratios[i]);
            }
            const auto median_start = Clock::now();
            exposure_gain = selectExposureGainHostV1(std::move(valid_ratios));
            timing.exposure_median_ms =
                std::chrono::duration<double, std::milli>(Clock::now() - median_start).count();
        }
    }
    diagnostics.exposure_gain = exposure_gain;

    // K16: V0 skips the pass when the selected bounded gain is effectively one.
    if (options.exposure_compensation && std::abs(exposure_gain - 1.0f) >= 1.0e-4f) {
        timing.apply_gain_ms = measureGpuOperation(cuda_stream, [&] {
            const int blocks = static_cast<int>((pixel_count + kBlock1D - 1) / kBlock1D);
            applyExposureGainKernel<<<blocks, kBlock1D, 0, cuda_stream>>>(
                device_warped_b.data(), device_valid_b.data(),
                static_cast<int>(pixel_count), exposure_gain);
        });
    }

    // K17: one thread per row finds the inclusive overlap interval. A small
    // row-bound array is copied to host because the DP ROI and seam fallback
    // are metadata decisions, not image-domain calculations.
    DeviceBuffer<int> device_row_min(static_cast<std::size_t>(canvas_height));
    DeviceBuffer<int> device_row_max(static_cast<std::size_t>(canvas_height));
    timing.row_bounds_ms = measureGpuOperation(cuda_stream, [&] {
        const int blocks = (canvas_height + kBlock1D - 1) / kBlock1D;
        rowBoundsKernel<<<blocks, kBlock1D, 0, cuda_stream>>>(
            device_valid_a.data(), device_valid_b.data(),
            device_row_min.data(), device_row_max.data(),
            canvas_width, canvas_height);
    });
    std::vector<int> host_row_min(static_cast<std::size_t>(canvas_height));
    std::vector<int> host_row_max(static_cast<std::size_t>(canvas_height));
    timing.row_bounds_download_ms = measureGpuOperation(cuda_stream, [&] {
        device_row_min.copyToHost(host_row_min.data(), host_row_min.size(), cuda_stream);
        device_row_max.copyToHost(host_row_max.data(), host_row_max.size(), cuda_stream);
    });

    int min_x = canvas_width;
    int max_x = -1;
    int min_y = canvas_height;
    int max_y = -1;
    for (int y = 0; y < canvas_height; ++y) {
        const int left = host_row_min[static_cast<std::size_t>(y)];
        const int right = host_row_max[static_cast<std::size_t>(y)];
        if (right < left) continue;
        min_x = std::min(min_x, left);
        max_x = std::max(max_x, right);
        min_y = std::min(min_y, y);
        max_y = std::max(max_y, y);
    }

    std::vector<int> seam(static_cast<std::size_t>(canvas_height), canvas_width / 2);
    if (options.dynamic_seam_finding && max_x >= min_x && max_y - min_y >= 8) {
        const int roi_width = max_x - min_x + 1;
        const int roi_height = max_y - min_y + 1;
        DeviceBuffer<double> device_energy(pixel_count);
        const double invalid_penalty = stitch::Config::seam_invalid_overlap_penalty;

        // K18: evaluate the complete seam cost map on the GPU. Invalid pixels
        // retain the V0 1e9 sentinel, but K19 excludes them before accumulation.
        timing.seam_energy_ms = measureGpuOperation(cuda_stream, [&] {
            seamEnergyKernel<<<canvas_grid, block2d, 0, cuda_stream>>>(
                device_warped_a.data(), device_warped_b.data(),
                device_valid_a.data(), device_valid_b.data(),
                device_row_min.data(), device_row_max.data(),
                device_energy.data(), canvas_width, canvas_height, invalid_penalty);
        });

        DeviceBuffer<double> device_dp_previous(static_cast<std::size_t>(roi_width));
        DeviceBuffer<double> device_dp_current(static_cast<std::size_t>(roi_width));
        DeviceBuffer<double> device_dp_final(static_cast<std::size_t>(roi_width));
        DeviceBuffer<signed char> device_backpointers(
            static_cast<std::size_t>(roi_width) * roi_height);
        const double infinity = std::numeric_limits<double>::infinity();

        // K19: one CTA advances rows in order. Each row barrier protects the
        // previous/current cost swap; there is no unsupported grid-wide barrier.
        timing.seam_dp_ms = measureGpuOperation(cuda_stream, [&] {
            seamDpRowKernel<<<1, kThreadsPerDpBlock, 0, cuda_stream>>>(
                device_energy.data(), device_valid_a.data(), device_valid_b.data(),
                device_row_min.data(), device_row_max.data(),
                device_dp_previous.data(), device_dp_current.data(),
                device_dp_final.data(), device_backpointers.data(),
                canvas_width, min_x, min_y, roi_width, roi_height, infinity);
        });

        std::vector<double> final_cost(static_cast<std::size_t>(roi_width));
        std::vector<std::int8_t> backpointers(static_cast<std::size_t>(roi_width) * roi_height);
        timing.seam_metadata_download_ms = measureGpuOperation(cuda_stream, [&] {
            device_dp_final.copyToHost(final_cost.data(), final_cost.size(), cuda_stream);
            device_backpointers.copyToHost(backpointers.data(), backpointers.size(), cuda_stream);
        });
        const auto backtrack_start = Clock::now();
        seam = backtrackAndSmoothSeamHostV1(
            canvas_width, canvas_height, min_x, min_y,
            roi_width, roi_height, final_cost, backpointers);
        timing.seam_backtrack_ms =
            std::chrono::duration<double, std::milli>(Clock::now() - backtrack_start).count();
    } else if (!options.dynamic_seam_finding) {
        seam = makeOverwriteSeamHostV1(
            host_row_min, host_row_max, canvas_width, canvas_height);
    }
    diagnostics.seam_x_by_row = seam;

    DeviceBuffer<int> device_seam(static_cast<std::size_t>(canvas_height));
    timing.seam_upload_ms = measureGpuOperation(cuda_stream, [&] {
        device_seam.copyFromHost(seam.data(), seam.size(), cuda_stream);
    });

    DeviceBuffer<unsigned char> device_panorama(rgb_count);
    // K20, mode 0: initial hard ownership composite. The condition is strictly
    // x > seam[y]; x == seam[y] belongs to A whenever both masks are valid.
    timing.composite_ms = measureGpuOperation(cuda_stream, [&] {
        compositeKernel<<<canvas_grid, block2d, 0, cuda_stream>>>(
            device_warped_a.data(), device_warped_b.data(),
            device_valid_a.data(), device_valid_b.data(), device_seam.data(),
            nullptr, device_panorama.data(), canvas_width, canvas_height,
            0, 0, 0, static_cast<int>(CompositeMode::Ownership));
    });

    int seam_min = canvas_width;
    int seam_max = -1;
    for (int x : seam) {
        seam_min = std::min(seam_min, x);
        seam_max = std::max(seam_max, x);
    }
    const stitch::RuntimeScaleConfig blend_policy = stitch::makeRuntimeScaleConfig(
        std::max(image_a.width, image_b.width),
        std::max(image_a.height, image_b.height));
    const int blend_radius = blend_policy.blend_radius_px;
    const int patch_x0 = std::max(0, seam_min - blend_radius - 4);
    const int patch_x1 = std::min(canvas_width - 1, seam_max + blend_radius + 4);

    if (seam_max >= seam_min && patch_x1 - patch_x0 >= 8) {
        const int patch_width = patch_x1 - patch_x0 + 1;
        const int patch_height = canvas_height;
        const std::size_t patch_pixels = checkedElements(patch_width, patch_height, 1);
        DeviceBuffer<float> base_a(checkedElements(patch_width, patch_height, 3));
        DeviceBuffer<float> base_b(checkedElements(patch_width, patch_height, 3));
        DeviceBuffer<float> base_mask(patch_pixels);
        const dim3 patch_grid((patch_width + block2d.x - 1) / block2d.x,
                              (patch_height + block2d.y - 1) / block2d.y);

        // K21: copy source ownership into two float layers and form the V0
        // cubic smoothstep mask around the seam-local patch.
        timing.blend_prepare_ms = measureGpuOperation(cuda_stream, [&] {
            blendPrepareKernel<<<patch_grid, block2d, 0, cuda_stream>>>(
                device_warped_a.data(), device_warped_b.data(),
                device_valid_a.data(), device_valid_b.data(), device_seam.data(),
                base_a.data(), base_b.data(), base_mask.data(),
                canvas_width, patch_x0, patch_width, patch_height,
                blend_radius, options.multi_band_blending ? 1 : 0);
        });

        DeviceBuffer<unsigned char> device_blended_patch(
            checkedElements(patch_width, patch_height, 3));

        if (!options.multi_band_blending) {
            // The V0 feather ablation uses the same soft mask but no pyramid.
            // K24's feather mode performs the direct RGB blend on the GPU.
            timing.pyramid_and_reconstruction_ms = measureGpuOperation(cuda_stream, [&] {
                launchBlendCombine(base_a.data(), base_b.data(), base_mask.data(), nullptr,
                    nullptr, device_blended_patch.data(), patch_width, patch_height,
                    BlendCombineMode::FeatherToBytes, cuda_stream);
            });
        } else {
            // K22: construct Gaussian pyramids for both RGB layers and the mask.
            // Each level uses the same horizontal intermediate and vertical
            // decimation order as the CPU V0 gaussianDownsample() function.
            const int maximum_levels = stage6PyramidLevelLimitHostV1(
                patch_width, patch_height, blend_policy.blend_max_levels);
            std::vector<PyramidLevelBuffers> levels;
            levels.reserve(static_cast<std::size_t>(maximum_levels + 1));
            levels.emplace_back();
            levels.back().width = patch_width;
            levels.back().height = patch_height;
            levels.back().gaussian_a = std::move(base_a);
            levels.back().gaussian_b = std::move(base_b);
            levels.back().gaussian_mask = std::move(base_mask);

            for (int level = 0; level < maximum_levels; ++level) {
                const PyramidLevelBuffers& source = levels.back();
                if (source.width <= 2 || source.height <= 2) break;
                const int out_width = std::max(1, (source.width + 1) / 2);
                const int out_height = std::max(1, (source.height + 1) / 2);
                PyramidLevelBuffers next;
                next.width = out_width;
                next.height = out_height;
                next.gaussian_a.allocate(checkedElements(out_width, out_height, 3));
                next.gaussian_b.allocate(checkedElements(out_width, out_height, 3));
                next.gaussian_mask.allocate(checkedElements(out_width, out_height, 1));

                DeviceBuffer<float> temporary_a(checkedElements(source.width, source.height, 3));
                DeviceBuffer<float> temporary_b(checkedElements(source.width, source.height, 3));
                DeviceBuffer<float> temporary_mask(checkedElements(source.width, source.height, 1));
                timing.pyramid_and_reconstruction_ms += measureGpuOperation(cuda_stream, [&] {
                    launchPyrDown(source.gaussian_a.data(), temporary_a.data(),
                        next.gaussian_a.data(), source.width, source.height, 3, cuda_stream);
                    launchPyrDown(source.gaussian_b.data(), temporary_b.data(),
                        next.gaussian_b.data(), source.width, source.height, 3, cuda_stream);
                    launchPyrDown(source.gaussian_mask.data(), temporary_mask.data(),
                        next.gaussian_mask.data(), source.width, source.height, 1, cuda_stream);
                });
                levels.push_back(std::move(next));
            }

            const int actual_levels = static_cast<int>(levels.size()) - 1;
            // Build A/B Laplacian bands: L[level] = G[level] - upsample(G[level+1]).
            for (int level = 0; level < actual_levels; ++level) {
                PyramidLevelBuffers& current = levels[static_cast<std::size_t>(level)];
                const PyramidLevelBuffers& coarser = levels[static_cast<std::size_t>(level + 1)];
                DeviceBuffer<float> up_a(checkedElements(current.width, current.height, 3));
                DeviceBuffer<float> up_b(checkedElements(current.width, current.height, 3));
                current.laplacian_a.allocate(checkedElements(current.width, current.height, 3));
                current.laplacian_b.allocate(checkedElements(current.width, current.height, 3));
                timing.pyramid_and_reconstruction_ms += measureGpuOperation(cuda_stream, [&] {
                    // K23: bilinear upsample of the coarser Gaussian levels.
                    launchUpsample(coarser.gaussian_a.data(), up_a.data(),
                        coarser.width, coarser.height, current.width, current.height, 3, cuda_stream);
                    launchUpsample(coarser.gaussian_b.data(), up_b.data(),
                        coarser.width, coarser.height, current.width, current.height, 3, cuda_stream);
                    // K24, subtract mode: create the two Laplacian bands.
                    launchBlendCombine(current.gaussian_a.data(), up_a.data(), nullptr, nullptr,
                        current.laplacian_a.data(), nullptr, current.width, current.height,
                        BlendCombineMode::SubtractUpsampled, cuda_stream);
                    launchBlendCombine(current.gaussian_b.data(), up_b.data(), nullptr, nullptr,
                        current.laplacian_b.data(), nullptr, current.width, current.height,
                        BlendCombineMode::SubtractUpsampled, cuda_stream);
                });
            }

            // The coarsest Gaussian images are blended by the coarsest mask.
            PyramidLevelBuffers& coarsest = levels.back();
            DeviceBuffer<float> blended(checkedElements(coarsest.width, coarsest.height, 3));
            timing.pyramid_and_reconstruction_ms += measureGpuOperation(cuda_stream, [&] {
                launchBlendCombine(coarsest.gaussian_a.data(), coarsest.gaussian_b.data(),
                    coarsest.gaussian_mask.data(), nullptr, blended.data(), nullptr,
                    coarsest.width, coarsest.height,
                    BlendCombineMode::CoarseGaussianBlend, cuda_stream);
            });

            // Reconstruct from coarse to fine, adding the mask-blended Laplacian
            // band at each resolution, in the same order as V0.
            for (int level = actual_levels - 1; level >= 0; --level) {
                PyramidLevelBuffers& current = levels[static_cast<std::size_t>(level)];
                const PyramidLevelBuffers& coarser = levels[static_cast<std::size_t>(level + 1)];
                DeviceBuffer<float> upsampled(checkedElements(current.width, current.height, 3));
                DeviceBuffer<float> reconstructed(checkedElements(current.width, current.height, 3));
                timing.pyramid_and_reconstruction_ms += measureGpuOperation(cuda_stream, [&] {
                    // K23: expand the previously blended coarser reconstruction.
                    launchUpsample(blended.data(), upsampled.data(),
                        coarser.width, coarser.height, current.width, current.height, 3, cuda_stream);
                    // K24, reconstruction mode: add the selected Laplacian band.
                    launchBlendCombine(upsampled.data(), current.laplacian_a.data(),
                        current.laplacian_b.data(), current.gaussian_mask.data(),
                        reconstructed.data(), nullptr, current.width, current.height,
                        BlendCombineMode::ReconstructLaplacianLevel, cuda_stream);
                });
                blended = std::move(reconstructed);
            }

            // K24, byte-conversion mode: round and clamp the reconstructed patch.
            timing.pyramid_and_reconstruction_ms += measureGpuOperation(cuda_stream, [&] {
                launchBlendCombine(blended.data(), nullptr, nullptr, nullptr,
                    nullptr, device_blended_patch.data(), patch_width, patch_height,
                    BlendCombineMode::FloatRgbToBytes, cuda_stream);
            });
        }

        // K20, mode 1: insert the final blend patch into the hard ownership canvas.
        timing.composite_ms += measureGpuOperation(cuda_stream, [&] {
            compositeKernel<<<canvas_grid, block2d, 0, cuda_stream>>>(
                device_warped_a.data(), device_warped_b.data(),
                device_valid_a.data(), device_valid_b.data(), device_seam.data(),
                device_blended_patch.data(), device_panorama.data(),
                canvas_width, canvas_height, patch_x0, patch_width, patch_height,
                static_cast<int>(CompositeMode::ApplyBlendPatch));
        });
    }

    // Download only the final canvas and two 1-byte validity masks on the normal
    // path. These masks are required for the V0 preserve-all-valid crop policy.
    stitch::Image panorama_canvas;
    panorama_canvas.width = canvas_width;
    panorama_canvas.height = canvas_height;
    panorama_canvas.pixels.resize(rgb_count);
    std::vector<unsigned char> host_valid_a(pixel_count);
    std::vector<unsigned char> host_valid_b(pixel_count);
    timing.output_download_ms = measureGpuOperation(cuda_stream, [&] {
        device_panorama.copyToHost(panorama_canvas.pixels.data(), rgb_count, cuda_stream);
        device_valid_a.copyToHost(host_valid_a.data(), pixel_count, cuda_stream);
        device_valid_b.copyToHost(host_valid_b.data(), pixel_count, cuda_stream);
    });

    const auto crop_start = Clock::now();
    std::vector<std::uint8_t> valid_union(pixel_count, 0);
    for (std::size_t i = 0; i < pixel_count; ++i) {
        valid_union[i] = static_cast<std::uint8_t>(host_valid_a[i] || host_valid_b[i]);
    }
    std::size_t valid_before_crop = 0;
    stitch::Rect crop{0, 0, canvas_width, canvas_height};
    if (stitch::Config::preserve_all_valid_content_crop) {
        crop = validContentBoundsHostV1(valid_union, canvas_width, canvas_height,
                                        &valid_before_crop);
    } else {
        valid_before_crop = static_cast<std::size_t>(std::count_if(
            valid_union.begin(), valid_union.end(), [](std::uint8_t v) { return v != 0; }));
    }
    std::size_t retained_valid = 0;
    for (int y = crop.y; y < crop.y + crop.height; ++y) {
        const std::size_t row = static_cast<std::size_t>(y) * canvas_width;
        for (int x = crop.x; x < crop.x + crop.width; ++x) {
            retained_valid += valid_union[row + static_cast<std::size_t>(x)] != 0 ? 1u : 0u;
        }
    }
    copyCrop(panorama_canvas, crop, result.panorama);
    diagnostics.crop.canvas_width = canvas_width;
    diagnostics.crop.canvas_height = canvas_height;
    diagnostics.crop.crop_x = crop.x;
    diagnostics.crop.crop_y = crop.y;
    diagnostics.crop.crop_width = crop.width;
    diagnostics.crop.crop_height = crop.height;
    diagnostics.crop.valid_pixels_before_crop = valid_before_crop;
    diagnostics.crop.valid_pixels_retained = retained_valid;
    diagnostics.crop.valid_pixel_retention_ratio = valid_before_crop > 0
        ? static_cast<double>(retained_valid) / valid_before_crop : 1.0;
    diagnostics.crop.policy = stitch::Config::preserve_all_valid_content_crop
        ? "preserve_all_valid_content" : "full_canvas";
    timing.crop_ms = std::chrono::duration<double, std::milli>(
        Clock::now() - crop_start).count();

    // Optional V0/V1 intermediate dump. This deliberately downloads large
    // buffers only when requested and is excluded from the normal benchmark.
    if (collect_intermediates) {
        diagnostics.warped_a.width = diagnostics.warped_b.width = canvas_width;
        diagnostics.warped_a.height = diagnostics.warped_b.height = canvas_height;
        diagnostics.warped_a.pixels.resize(rgb_count);
        diagnostics.warped_b.pixels.resize(rgb_count);
        timing.debug_download_ms = measureGpuOperation(cuda_stream, [&] {
            device_warped_a.copyToHost(diagnostics.warped_a.pixels.data(), rgb_count, cuda_stream);
            device_warped_b.copyToHost(diagnostics.warped_b.pixels.data(), rgb_count, cuda_stream);
        });
        diagnostics.valid_a = host_valid_a;
        diagnostics.valid_b = host_valid_b;
        diagnostics.panorama_before_crop = panorama_canvas;
        diagnostics.source_ownership.assign(pixel_count, 0);
        diagnostics.overlap_mask.assign(pixel_count, 0);
        diagnostics.seam_mask.assign(pixel_count, 0);
        double color_sum = 0.0;
        std::size_t color_samples = 0;
        for (int y = 0; y < canvas_height; ++y) {
            const int seam_x = std::clamp(seam[static_cast<std::size_t>(y)], 0, canvas_width - 1);
            diagnostics.seam_mask[static_cast<std::size_t>(y) * canvas_width + seam_x] = 255;
            const std::size_t seam_index = static_cast<std::size_t>(y) * canvas_width + seam_x;
            if (host_valid_a[seam_index] && host_valid_b[seam_index]) {
                const unsigned char* pa = diagnostics.warped_a.pixel(seam_x, y);
                const unsigned char* pb = diagnostics.warped_b.pixel(seam_x, y);
                color_sum += (std::abs(static_cast<int>(pa[0]) - static_cast<int>(pb[0])) +
                              std::abs(static_cast<int>(pa[1]) - static_cast<int>(pb[1])) +
                              std::abs(static_cast<int>(pa[2]) - static_cast<int>(pb[2]))) / 3.0;
                ++color_samples;
                ++diagnostics.seam_valid_overlap_rows;
            } else if (y >= min_y && y <= max_y) {
                ++diagnostics.seam_invalid_rows;
            }
            for (int x = 0; x < canvas_width; ++x) {
                const std::size_t i = static_cast<std::size_t>(y) * canvas_width + x;
                const bool has_a = host_valid_a[i] != 0;
                const bool has_b = host_valid_b[i] != 0;
                if (has_a && has_b) diagnostics.overlap_mask[i] = 255;
                if (!has_a && !has_b) diagnostics.source_ownership[i] = 0;
                else if (has_b && (!has_a || x > seam_x)) diagnostics.source_ownership[i] = 2;
                else diagnostics.source_ownership[i] = 1;
            }
        }
        if (color_samples > 0) {
            diagnostics.seam_mean_color_difference = color_sum / color_samples;
            diagnostics.seam_color_diagnostic_available = true;
        }
    }

    timing.total_gpu_ms = timing.input_upload_ms + timing.inverse_warp_ms +
        timing.exposure_ratio_kernel_ms + timing.exposure_ratio_download_ms +
        timing.apply_gain_ms + timing.row_bounds_ms + timing.row_bounds_download_ms +
        timing.seam_energy_ms + timing.seam_dp_ms + timing.seam_metadata_download_ms +
        timing.seam_upload_ms + timing.composite_ms + timing.blend_prepare_ms +
        timing.pyramid_and_reconstruction_ms + timing.output_download_ms +
        timing.debug_download_ms;
    timing.total_host_ms = std::chrono::duration<double, std::milli>(
        Clock::now() - host_start).count();
    return result;
}

} // namespace stitch_cuda::v1
