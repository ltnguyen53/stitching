// ============================================================================
// CUDA V1 - STAGE 2: MULTI-SCALE HARRIS KEYPOINT DETECTION
// ============================================================================
// This file ports the parallel pixel calculations from:
//     src/features.cpp
//     stitch::detectHarris()
//     stitch::{anonymous}::detectHarrisAtLevel()
//
// The implementation deliberately keeps V0's algorithm and policy:
//   1. Construct five scale levels with a fixed separable 5-tap Gaussian blur
//      and sqrt(2) bilinear resampling.
//   2. Compute Sobel 3x3 gradients and Ix^2, Iy^2, IxIy.
//   3. Sum the 5x5 second-moment window and evaluate the Harris response.
//   4. Reduce the global maximum response.
//   5. Apply the relative threshold, 9x9 non-maximum suppression and the same
//      3x3 quadratic subpixel refinement as V0.
//   6. Return candidates to the CPU for the unchanged cell quota, round-robin,
//      global sorting and cross-scale duplicate-removal policy.
//
// The V1 path uses fixed-position candidate records and global-memory NMS.
// V2/V3 tiled-NMS implementations are included below from cuda_v2/.
// ============================================================================

#include "stitch_cuda/v1/stage2_harris.cuh"

#include "stitch_cuda/v1/stage1_preprocess.cuh"
#include "stitch_cuda/cuda_buffer.cuh"
#include "stitch_cuda/cuda_check.cuh"
#include "stitch_cuda/cuda_timing.cuh"
#include "stitch/config.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <type_traits>
#include <utility>
#include <vector>

namespace stitch_cuda::v1 {
namespace {

constexpr int kBlockWidth = 16;
constexpr int kBlockHeight = 16;
constexpr int kReductionThreads = 256;

// One record is reserved for each image pixel. A valid flag avoids a separate
// variable-length compaction kernel: the host scans these records in row-major
// order and then applies V0's deterministic selection policy.
struct HarrisCandidateRecord {
    float normalized_response;
    float offset_x;
    float offset_y;
    int valid;
};
static_assert(std::is_trivially_copyable<HarrisCandidateRecord>::value,
              "Harris candidate records must be safe for device copies.");

struct CompactedHarrisCandidate {
    unsigned int pixel_index;
    float normalized_response;
    float offset_x;
    float offset_y;
};
static_assert(std::is_trivially_copyable<CompactedHarrisCandidate>::value,
              "Compacted Harris candidates must be safe for device copies.");
static_assert(sizeof(CompactedHarrisCandidate) == 4 * sizeof(float),
              "Compacted Harris candidates must remain a 16-byte record.");

// Bilinear sampling follows features.cpp::sampleBilinear(). Coordinates outside
// the source image return zero; valid coordinates use the same four-neighbour
// interpolation and clamp the upper neighbour at the last row/column.
__device__ __forceinline__ float sampleBilinearDevice(
    const float* image, int width, int height, float x, float y) {
    if (x < 0.0f || y < 0.0f ||
        x > static_cast<float>(width - 1) ||
        y > static_cast<float>(height - 1)) {
        return 0.0f;
    }

    const int x0 = static_cast<int>(floorf(x));
    const int y0 = static_cast<int>(floorf(y));
    const int x1 = (x0 + 1 < width) ? x0 + 1 : width - 1;
    const int y1 = (y0 + 1 < height) ? y0 + 1 : height - 1;
    const float dx = x - static_cast<float>(x0);
    const float dy = y - static_cast<float>(y0);

    const float top =
        (1.0f - dx) * image[static_cast<std::size_t>(y0) * width + x0] +
        dx * image[static_cast<std::size_t>(y0) * width + x1];
    const float bottom =
        (1.0f - dx) * image[static_cast<std::size_t>(y1) * width + x0] +
        dx * image[static_cast<std::size_t>(y1) * width + x1];
    return (1.0f - dy) * top + dy * bottom;
}

/*
 * KERNEL 4 IN THE PROJECT PLAN: resampleSqrt2Kernel
 *
 * PURPOSE
 * Create the next Harris scale-space image. The input has already passed
 * through V0's fixed 5-tap Gaussian blur in the horizontal and vertical passes.
 * This kernel performs only the final sqrt(2) bilinear resampling.
 *
 * CUDA MAPPING
 * One CUDA thread computes one output pixel. It maps that output pixel's
 * center back to the previous scale, bilinearly samples the blurred image and
 * writes one float into the next scale level.
 *
 * V0 COORDINATE CONVENTION
 *   sx = (x + 0.5) * scale_step - 0.5
 *   sy = (y + 0.5) * scale_step - 0.5
 *
 * The output width and height are calculated on the host using lround(), as
 * in downsampleSqrt2(). Samples outside the source image return zero.
 */
__global__ void resampleSqrt2Kernel(
    const float* __restrict__ blurred_input,
    float* __restrict__ output,
    int input_width,
    int input_height,
    int output_width,
    int output_height,
    float scale_step) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= output_width || y >= output_height) {
        return;
    }

    const float source_x = (static_cast<float>(x) + 0.5f) * scale_step - 0.5f;
    const float source_y = (static_cast<float>(y) + 0.5f) * scale_step - 0.5f;
    output[static_cast<std::size_t>(y) * output_width + x] =
        sampleBilinearDevice(blurred_input, input_width, input_height,
                             source_x, source_y);
}

/*
 * KERNEL 5: sobelProductsKernel
 *
 * PURPOSE
 * Calculate image derivatives using V0's Sobel 3x3 operator and immediately
 * form the three products needed by the Harris structure tensor.
 *
 * CUDA MAPPING
 * One CUDA thread processes one pixel. Interior pixels read the 3x3
 * neighbourhood; boundary pixels write zeros because V0 leaves their gradient
 * products initialized to zero.
 *
 * SOBEL FORMULAS (preserve V0's coefficients and operation order)
 *   Ix = (-a + c - 2d + 2f - g + i) / 8
 *   Iy = (-a - 2b - c + g + 2h + i) / 8
 *
 * OUTPUT
 *   ix2 = Ix * Ix, iy2 = Iy * Iy, ixy = Ix * Iy.
 *
 * Important: this Sobel operator is used by Harris detection. Descriptor
 * gradients use a different central-difference/bilinear-sampling procedure.
 */
__global__ void sobelProductsKernel(
    const float* __restrict__ gray,
    float* __restrict__ ix2,
    float* __restrict__ iy2,
    float* __restrict__ ixy,
    int width,
    int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= width || y >= height) {
        return;
    }

    const std::size_t index = static_cast<std::size_t>(y) * width + x;
    if (x == 0 || y == 0 || x >= width - 1 || y >= height - 1) {
        ix2[index] = 0.0f;
        iy2[index] = 0.0f;
        ixy[index] = 0.0f;
        return;
    }

    const float a = gray[static_cast<std::size_t>(y - 1) * width + (x - 1)];
    const float b = gray[static_cast<std::size_t>(y - 1) * width + x];
    const float c = gray[static_cast<std::size_t>(y - 1) * width + (x + 1)];
    const float d = gray[static_cast<std::size_t>(y) * width + (x - 1)];
    const float f = gray[static_cast<std::size_t>(y) * width + (x + 1)];
    const float g = gray[static_cast<std::size_t>(y + 1) * width + (x - 1)];
    const float h = gray[static_cast<std::size_t>(y + 1) * width + x];
    const float i = gray[static_cast<std::size_t>(y + 1) * width + (x + 1)];

    const float gx = (-a + c - 2.0f * d + 2.0f * f - g + i) * 0.125f;
    const float gy = (-a - 2.0f * b - c + g + 2.0f * h + i) * 0.125f;

    ix2[index] = gx * gx;
    iy2[index] = gy * gy;
    ixy[index] = gx * gy;
}

/*
 * KERNEL 6: harrisResponseKernel
 *
 * PURPOSE
 * Evaluate the Harris corner score at every pixel using the local 5x5 window
 * of Ix^2, Iy^2 and IxIy products.
 *
 * CUDA MAPPING
 * One CUDA thread computes one output pixel. A thread reads 25 values from
 * each product image, accumulates each sum in double precision, constructs the
 * 2x2 second-moment matrix and writes one float response.
 *
 * FORMULA
 *   M = [ sum(Ix^2)  sum(IxIy) ]
 *       [ sum(IxIy)  sum(Iy^2) ]
 *
 *   R = det(M) - k * trace(M)^2
 *     = Sxx*Syy - Sxy*Sxy - k*(Sxx + Syy)^2
 *
 * V0 uses double-precision integral images for the rectangular sums. V1 reads
 * the same 5x5 support directly and uses double accumulators. This retains the
 * mathematical window and precision class while avoiding extra scan kernels;
 * the summation order is different, so validation uses explicit float
 * tolerances rather than assuming bit-identical Harris scores.
 *
 * Pixels outside V0's configured scale-space border are written as zero.
 */
__global__ void harrisResponseKernel(
    const float* __restrict__ ix2,
    const float* __restrict__ iy2,
    const float* __restrict__ ixy,
    float* __restrict__ response,
    int width,
    int height,
    int border,
    int window_radius,
    double harris_k) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= width || y >= height) {
        return;
    }

    const std::size_t output_index = static_cast<std::size_t>(y) * width + x;
    if (x < border || y < border ||
        x >= width - border || y >= height - border) {
        response[output_index] = 0.0f;
        return;
    }

    double sum_xx = 0.0;
    double sum_yy = 0.0;
    double sum_xy = 0.0;
    for (int dy = -window_radius; dy <= window_radius; ++dy) {
        const std::size_t row =
            static_cast<std::size_t>(y + dy) * width;
        for (int dx = -window_radius; dx <= window_radius; ++dx) {
            const std::size_t sample = row + (x + dx);
            sum_xx += static_cast<double>(ix2[sample]);
            sum_yy += static_cast<double>(iy2[sample]);
            sum_xy += static_cast<double>(ixy[sample]);
        }
    }

    const double trace = sum_xx + sum_yy;
    const double score = sum_xx * sum_yy - sum_xy * sum_xy -
                         harris_k * trace * trace;
    response[output_index] = static_cast<float>(score);
}

/*
 * KERNEL 7: blockMaxKernel
 *
 * PURPOSE
 * Find the maximum positive Harris response over the entire scale image. V0
 * starts max_response at zero and keeps the maximum response encountered.
 *
 * CUDA MAPPING
 * One thread reads one response. Each 256-thread block reduces its values in
 * shared memory, and thread zero atomically merges that block's maximum into a
 * single float output. All responses considered for the maximum are
 * non-negative because negative scores cannot exceed V0's initial zero.
 *
 * atomicMax operates on the unsigned bit pattern. For finite non-negative IEEE
 * 754 floats, unsigned bit order is monotonic with numeric order. NaN values
 * are ignored by the `value > local_max` comparisons.
 */
__global__ void blockMaxKernel(
    const float* __restrict__ response,
    std::size_t count,
    float* global_max_response) {
    __shared__ float shared_max[kReductionThreads];

    const unsigned int local_index = threadIdx.x;
    const std::size_t global_index =
        static_cast<std::size_t>(blockIdx.x) * blockDim.x + local_index;

    float local_max = 0.0f;
    if (global_index < count) {
        const float value = response[global_index];
        if (value > local_max) {
            local_max = value;
        }
    }
    shared_max[local_index] = local_max;
    __syncthreads();

    for (unsigned int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (local_index < stride) {
            const float other = shared_max[local_index + stride];
            if (other > shared_max[local_index]) {
                shared_max[local_index] = other;
            }
        }
        __syncthreads();
    }

    if (local_index == 0) {
        atomicMax(reinterpret_cast<unsigned int*>(global_max_response),
                  __float_as_uint(shared_max[0]));
    }
}

__device__ __forceinline__ double responseAt(
    const float* response, int width, int px, int py) {
    return static_cast<double>(
        response[static_cast<std::size_t>(py) * width + px]);
}

// Device equivalent of V0's refineHarrisPeak(). All derivatives and the 2x2
// Hessian are evaluated in double precision. Invalid or excessive offsets are
// replaced with (0,0), exactly as in the CPU implementation.
__device__ __forceinline__ void refineHarrisPeakDevice(
    const float* response,
    int width,
    int height,
    int x,
    int y,
    float& offset_x,
    float& offset_y) {
    offset_x = 0.0f;
    offset_y = 0.0f;
    if (x <= 0 || y <= 0 || x >= width - 1 || y >= height - 1) {
        return;
    }

    const double center = responseAt(response, width, x, y);
    const double gx = 0.5 * (
        responseAt(response, width, x + 1, y) -
        responseAt(response, width, x - 1, y));
    const double gy = 0.5 * (
        responseAt(response, width, x, y + 1) -
        responseAt(response, width, x, y - 1));
    const double hxx = responseAt(response, width, x + 1, y) -
                       2.0 * center +
                       responseAt(response, width, x - 1, y);
    const double hyy = responseAt(response, width, x, y + 1) -
                       2.0 * center +
                       responseAt(response, width, x, y - 1);
    const double hxy = 0.25 * (
        responseAt(response, width, x + 1, y + 1) -
        responseAt(response, width, x + 1, y - 1) -
        responseAt(response, width, x - 1, y + 1) +
        responseAt(response, width, x - 1, y - 1));

    const double determinant = hxx * hyy - hxy * hxy;
    if (!isfinite(determinant) || fabs(determinant) < 1.0e-18) {
        return;
    }

    const double dx = -(hyy * gx - hxy * gy) / determinant;
    const double dy = -(-hxy * gx + hxx * gy) / determinant;
    if (!isfinite(dx) || !isfinite(dy) ||
        fabs(dx) > 0.5 || fabs(dy) > 0.5) {
        return;
    }

    offset_x = static_cast<float>(dx);
    offset_y = static_cast<float>(dy);
}

/*
 * KERNEL 8: nmsSubpixelKernel
 *
 * PURPOSE
 * Apply the V0 relative response threshold and 9x9 non-maximum suppression,
 * then refine each surviving integer peak to subpixel precision.
 *
 * CUDA MAPPING
 * One CUDA thread processes one image pixel and writes one fixed-position
 * candidate record. Invalid records have valid=0. This avoids implementing a
 * separate parallel compaction/top-K algorithm in Basic CUDA V1.
 *
 * NMS TIE-BREAKING
 * If another response equals the current score, the current pixel loses when
 * the equal neighbour occurs earlier in row-major order: any dy<0, or dy==0
 * and dx<0. Keeping this rule ensures deterministic peak ownership like V0.
 */
__global__ void nmsSubpixelKernel(
    const float* __restrict__ response,
    const float* __restrict__ max_response,
    HarrisCandidateRecord* __restrict__ candidates,
    int width,
    int height,
    int border,
    int nms_radius,
    float relative_threshold) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= width || y >= height) {
        return;
    }

    const std::size_t index = static_cast<std::size_t>(y) * width + x;
    HarrisCandidateRecord& candidate = candidates[index];
    candidate.normalized_response = 0.0f;
    candidate.offset_x = 0.0f;
    candidate.offset_y = 0.0f;
    candidate.valid = 0;

    const float image_maximum = *max_response;
    if (!(image_maximum > 0.0f) ||
        x < border || y < border ||
        x >= width - border || y >= height - border) {
        return;
    }

    const float score = response[index];
    const float threshold = image_maximum * relative_threshold;
    if (score < threshold) {
        return;
    }

    bool is_maximum = true;
    for (int dy = -nms_radius; dy <= nms_radius && is_maximum; ++dy) {
        for (int dx = -nms_radius; dx <= nms_radius; ++dx) {
            if (dx == 0 && dy == 0) {
                continue;
            }
            const float other = response[
                static_cast<std::size_t>(y + dy) * width + (x + dx)];
            if (other > score ||
                (other == score && (dy < 0 || (dy == 0 && dx < 0)))) {
                is_maximum = false;
                break;
            }
        }
    }
    if (!is_maximum) {
        return;
    }

    float subpixel_x = 0.0f;
    float subpixel_y = 0.0f;
    refineHarrisPeakDevice(response, width, height, x, y,
                           subpixel_x, subpixel_y);

    candidate.normalized_response = score / image_maximum;
    candidate.offset_x = subpixel_x;
    candidate.offset_y = subpixel_y;
    candidate.valid = 1;
}

// CUDA V2 kernel (shared-memory tiled NMS).
#include "../../cuda_v2/Stage2NmsTiledV2.cuh"

struct HostCandidate {
    int x = 0;
    int y = 0;
    float response = 0.0f;
    float offset_x = 0.0f;
    float offset_y = 0.0f;
};

// This function is intentionally CPU-side. It reproduces the cell assignment,
// deterministic within-cell ordering and round-robin quota policy in V0.
template <typename Record, typename DecodeCandidate>
std::vector<stitch::Keypoint> selectCandidatesForLevelV0PolicyImpl(
    const std::vector<Record>& records,
    int width,
    int height,
    int octave,
    float scale,
    int feature_quota,
    int max_features_per_cell,
    DecodeCandidate decode_candidate) {
    if (feature_quota <= 0 || width <= 0 || height <= 0) {
        return {};
    }

    const int cell_width =
        (width + stitch::Config::grid_cols - 1) / stitch::Config::grid_cols;
    const int cell_height =
        (height + stitch::Config::grid_rows - 1) / stitch::Config::grid_rows;
    std::vector<std::vector<HostCandidate>> cells(
        static_cast<std::size_t>(stitch::Config::grid_cols * stitch::Config::grid_rows));

    for (std::size_t index = 0; index < records.size(); ++index) {
        HostCandidate candidate;
        if (!decode_candidate(records[index], index, candidate)) {
            continue;
        }

        const int grid_x =
            std::min(stitch::Config::grid_cols - 1, candidate.x / cell_width);
        const int grid_y =
            std::min(stitch::Config::grid_rows - 1, candidate.y / cell_height);
        cells[static_cast<std::size_t>(grid_y * stitch::Config::grid_cols + grid_x)]
            .push_back(candidate);
    }

    for (auto& cell : cells) {
        std::sort(cell.begin(), cell.end(),
            [](const HostCandidate& lhs, const HostCandidate& rhs) {
                if (lhs.response != rhs.response) {
                    return lhs.response > rhs.response;
                }
                if (lhs.y != rhs.y) {
                    return lhs.y < rhs.y;
                }
                return lhs.x < rhs.x;
            });
    }

    std::vector<stitch::Keypoint> selected;
    selected.reserve(static_cast<std::size_t>(feature_quota));
    std::vector<std::size_t> cursors(cells.size(), 0);
    const std::size_t per_cell_cap = static_cast<std::size_t>(
        std::max(1, max_features_per_cell));

    bool added = true;
    while (selected.size() < static_cast<std::size_t>(feature_quota) && added) {
        added = false;
        for (std::size_t cell_index = 0;
             cell_index < cells.size() &&
             selected.size() < static_cast<std::size_t>(feature_quota);
             ++cell_index) {
            auto& cell = cells[cell_index];
            std::size_t& cursor = cursors[cell_index];
            if (cursor >= cell.size() || cursor >= per_cell_cap) {
                continue;
            }

            const HostCandidate& candidate = cell[cursor++];
            const float x_level = candidate.x + candidate.offset_x;
            const float y_level = candidate.y + candidate.offset_y;
            const float x_original = (x_level + 0.5f) * scale - 0.5f;
            const float y_original = (y_level + 0.5f) * scale - 0.5f;

            stitch::Keypoint keypoint;
            keypoint.x = x_original;
            keypoint.y = y_original;
            keypoint.response = candidate.response;
            keypoint.scale = scale;
            keypoint.octave = octave;
            selected.push_back(keypoint);
            added = true;
        }
    }

    return selected;
}

std::vector<stitch::Keypoint> selectCandidatesForLevelV0Policy(
    const std::vector<HarrisCandidateRecord>& records,
    int width,
    int height,
    int octave,
    float scale,
    int feature_quota,
    int max_features_per_cell) {
    return selectCandidatesForLevelV0PolicyImpl(
        records, width, height, octave, scale, feature_quota,
        max_features_per_cell,
        [width](const HarrisCandidateRecord& record, std::size_t index,
                HostCandidate& candidate) {
            if (record.valid == 0) {
                return false;
            }
            candidate = {
                static_cast<int>(index % static_cast<std::size_t>(width)),
                static_cast<int>(index / static_cast<std::size_t>(width)),
                record.normalized_response, record.offset_x, record.offset_y};
            return true;
        });
}

std::vector<stitch::Keypoint> selectCompactedCandidatesForLevelV0Policy(
    const std::vector<CompactedHarrisCandidate>& records,
    int width,
    int height,
    int octave,
    float scale,
    int feature_quota,
    int max_features_per_cell) {
    if (feature_quota <= 0 || width <= 0 || height <= 0) {
        return {};
    }

    const std::size_t pixel_count =
        static_cast<std::size_t>(width) * static_cast<std::size_t>(height);
    return selectCandidatesForLevelV0PolicyImpl(
        records, width, height, octave, scale, feature_quota,
        max_features_per_cell,
        [pixel_count, width](const CompactedHarrisCandidate& record,
                             std::size_t, HostCandidate& candidate) {
            const std::size_t index = record.pixel_index;
            if (index >= pixel_count) {
                throw std::runtime_error(
                    "Compacted Harris candidate contains an out-of-range pixel index.");
            }
            candidate = {
                static_cast<int>(index % static_cast<std::size_t>(width)),
                static_cast<int>(index / static_cast<std::size_t>(width)),
                record.normalized_response, record.offset_x, record.offset_y};
            return true;
        });
}

void applyGlobalV0SelectionPolicy(
    std::vector<stitch::Keypoint>& all_keypoints,
    int maximum_total_features) {
    std::sort(all_keypoints.begin(), all_keypoints.end(),
        [](const stitch::Keypoint& lhs, const stitch::Keypoint& rhs) {
            if (lhs.response != rhs.response) {
                return lhs.response > rhs.response;
            }
            return lhs.scale < rhs.scale;
        });

    std::vector<stitch::Keypoint> selected;
    selected.reserve(std::min<std::size_t>(
        all_keypoints.size(), static_cast<std::size_t>(maximum_total_features)));

    for (const stitch::Keypoint& candidate : all_keypoints) {
        bool duplicate = false;
        for (const stitch::Keypoint& kept : selected) {
            const float scale_ratio =
                std::max(candidate.scale, kept.scale) /
                std::max(1.0e-6f, std::min(candidate.scale, kept.scale));
            if (scale_ratio > 1.55f) {
                continue;
            }

            const float radius = 1.0f * std::min(candidate.scale, kept.scale);
            const float dx = candidate.x - kept.x;
            const float dy = candidate.y - kept.y;
            if (dx * dx + dy * dy < radius * radius) {
                duplicate = true;
                break;
            }
        }

        if (!duplicate) {
            selected.push_back(candidate);
        }
        if (selected.size() >= static_cast<std::size_t>(maximum_total_features)) {
            break;
        }
    }

    all_keypoints.swap(selected);
}

struct LevelCandidatesResult {
    std::vector<HarrisCandidateRecord> records;
    std::vector<CompactedHarrisCandidate> compact_records;
    Stage2HarrisLevelTiming timing;
};

LevelCandidatesResult runHarrisLevelOnDevice(
    const DeviceGrayImage& gray,
    int octave,
    CudaStream& stream,
    bool use_tiled_nms,
    bool compact_candidates) {
    LevelCandidatesResult result;
    const int width = gray.width();
    const int height = gray.height();
    result.timing.octave = octave;
    result.timing.width = width;
    result.timing.height = height;

    const int border = stitch::Config::scale_space_border;
    if (width < 2 * border + 5 || height < 2 * border + 5) {
        return result;
    }

    const std::size_t pixel_count =
        static_cast<std::size_t>(width) * static_cast<std::size_t>(height);
    if (compact_candidates &&
        pixel_count > static_cast<std::size_t>(
            std::numeric_limits<unsigned int>::max())) {
        throw std::overflow_error(
            "Stage 2 compact-candidate mode supports at most UINT_MAX pixels per scale.");
    }

    DeviceBuffer<float> ix2(pixel_count);
    DeviceBuffer<float> iy2(pixel_count);
    DeviceBuffer<float> ixy(pixel_count);
    DeviceBuffer<float> response(pixel_count);
    DeviceBuffer<float> maximum_response(1);
    DeviceBuffer<HarrisCandidateRecord> candidate_records;
    DeviceBuffer<CompactedHarrisCandidate> compact_candidate_records;
    DeviceBuffer<unsigned int> compact_candidate_count;
    if (compact_candidates) {
        compact_candidate_records.allocate(pixel_count);
        compact_candidate_count.allocate(1);
        compact_candidate_count.zero(stream.get());
    } else {
        candidate_records.allocate(pixel_count);
    }

    const dim3 block(kBlockWidth, kBlockHeight);
    const dim3 grid(
        (width + kBlockWidth - 1) / kBlockWidth,
        (height + kBlockHeight - 1) / kBlockHeight);

    CudaEventTimer sobel_timer;
    CudaEventTimer harris_timer;
    CudaEventTimer block_max_timer;
    CudaEventTimer nms_timer;
    CudaEventTimer download_timer;

    sobel_timer.start(stream.get());
    sobelProductsKernel<<<grid, block, 0, stream.get()>>>(
        gray.data(), ix2.data(), iy2.data(), ixy.data(), width, height);
    STITCH_CUDA_CHECK_LAUNCH("sobelProductsKernel");
    sobel_timer.stop(stream.get());

    harris_timer.start(stream.get());
    harrisResponseKernel<<<grid, block, 0, stream.get()>>>(
        ix2.data(), iy2.data(), ixy.data(), response.data(),
        width, height, border, stitch::Config::harris_window_radius,
        static_cast<double>(stitch::Config::harris_k));
    STITCH_CUDA_CHECK_LAUNCH("harrisResponseKernel");
    harris_timer.stop(stream.get());

    // The global maximum starts at zero, matching V0. Each block computes its
    // local maximum and atomically merges it into this one-element buffer.
    STITCH_CUDA_CHECK(cudaMemsetAsync(
        maximum_response.data(), 0, sizeof(float), stream.get()));

    const unsigned int reduction_grid = static_cast<unsigned int>(
        (pixel_count + kReductionThreads - 1) / kReductionThreads);
    block_max_timer.start(stream.get());
    blockMaxKernel<<<reduction_grid, kReductionThreads, 0, stream.get()>>>(
        response.data(), pixel_count, maximum_response.data());
    STITCH_CUDA_CHECK_LAUNCH("blockMaxKernel");
    block_max_timer.stop(stream.get());

    nms_timer.start(stream.get());
    if (compact_candidates) {
        nmsSubpixelTiledKernel<true><<<grid, block, 0, stream.get()>>>(
            response.data(), maximum_response.data(), nullptr,
            compact_candidate_records.data(), compact_candidate_count.data(),
            width, height, border, stitch::Config::relative_harris_threshold);
        STITCH_CUDA_CHECK_LAUNCH("nmsSubpixelTiledCompactKernel");
    } else if (use_tiled_nms) {
        nmsSubpixelTiledKernel<false><<<grid, block, 0, stream.get()>>>(
            response.data(), maximum_response.data(), candidate_records.data(),
            nullptr, nullptr, width, height, border,
            stitch::Config::relative_harris_threshold);
        STITCH_CUDA_CHECK_LAUNCH("nmsSubpixelTiledKernel");
    } else {
        nmsSubpixelKernel<<<grid, block, 0, stream.get()>>>(
            response.data(), maximum_response.data(), candidate_records.data(),
            width, height, border, stitch::Config::nms_radius,
            stitch::Config::relative_harris_threshold);
        STITCH_CUDA_CHECK_LAUNCH("nmsSubpixelKernel");
    }
    nms_timer.stop(stream.get());

    download_timer.start(stream.get());
    if (compact_candidates) {
        unsigned int compact_count = 0;
        compact_candidate_count.copyToHost(&compact_count, 1, stream.get());
        stream.synchronize();
        if (static_cast<std::size_t>(compact_count) > pixel_count) {
            throw std::runtime_error(
                "Stage 2 compact-candidate count exceeds the scale pixel count.");
        }
        result.compact_records.resize(compact_count);
        compact_candidate_records.copyToHost(
            result.compact_records.data(), result.compact_records.size(), stream.get());
    } else {
        result.records.resize(pixel_count);
        candidate_records.copyToHost(
            result.records.data(), result.records.size(), stream.get());
    }
    download_timer.stop(stream.get());

    // Synchronization is required before the device buffers leave scope and
    // before host-side candidate sorting reads the copied records.
    stream.synchronize();

    result.timing.sobel_products_ms = sobel_timer.elapsedMilliseconds();
    result.timing.harris_response_ms = harris_timer.elapsedMilliseconds();
    result.timing.block_max_ms = block_max_timer.elapsedMilliseconds();
    result.timing.nms_subpixel_ms = nms_timer.elapsedMilliseconds();
    result.timing.candidate_download_ms = download_timer.elapsedMilliseconds();

    if (compact_candidates) {
        result.timing.candidate_count = result.compact_records.size();
        result.timing.candidate_records_downloaded = result.compact_records.size();
    } else {
        result.timing.candidate_records_downloaded = result.records.size();
        result.timing.candidate_count = 0;
        for (const HarrisCandidateRecord& record : result.records) {
            if (record.valid != 0) {
                ++result.timing.candidate_count;
            }
        }
    }
    return result;
}

} // namespace

HarrisDetectionResultV1 runStage2HarrisDetectionV1(
    const DeviceGrayImage& preprocessed_gray,
    CudaStream& stream,
    bool use_tiled_nms,
    bool compact_candidates) {
    if (preprocessed_gray.empty()) {
        throw std::invalid_argument(
            "Stage 2 received an empty or inconsistent device grayscale image.");
    }
    if (compact_candidates && !use_tiled_nms) {
        throw std::invalid_argument(
            "Stage 2 compact-candidate mode requires the tiled NMS kernel.");
    }

    HarrisDetectionResultV1 output;
    if (preprocessed_gray.width() < 64 || preprocessed_gray.height() < 64) {
        // This is the same early return as stitch::detectHarris() in V0.
        return output;
    }

    double host_selection_ms = 0.0;
    const stitch::RuntimeScaleConfig scale_config =
        stitch::makeRuntimeScaleConfig(
            preprocessed_gray.width(), preprocessed_gray.height());

    std::vector<stitch::Keypoint> all_keypoints;
    all_keypoints.reserve(static_cast<std::size_t>(scale_config.max_features_total));

    // The generated levels own only the additional octave images. The caller's
    // preprocessed grayscale image remains the source for octave zero.
    std::vector<DeviceGrayImage> generated_levels;
    generated_levels.reserve(
        static_cast<std::size_t>(stitch::Config::scale_space_levels - 1));
    const DeviceGrayImage* current_level = &preprocessed_gray;
    float current_scale = 1.0f;

    for (int octave = 0;
         octave < stitch::Config::scale_space_levels;
         ++octave) {
        const int quota = scale_config.octave_feature_quotas[
            static_cast<std::size_t>(octave)];

        LevelCandidatesResult level_result =
            runHarrisLevelOnDevice(
                *current_level, octave, stream, use_tiled_nms, compact_candidates);
        output.timing.total_gpu_ms +=
            level_result.timing.sobel_products_ms +
            level_result.timing.harris_response_ms +
            level_result.timing.block_max_ms +
            level_result.timing.nms_subpixel_ms +
            level_result.timing.candidate_download_ms;

        if (quota > 0 &&
            (!level_result.records.empty() || !level_result.compact_records.empty())) {
            const auto selection_start = std::chrono::steady_clock::now();
            std::vector<stitch::Keypoint> level_keypoints;
            if (compact_candidates) {
                level_keypoints = selectCompactedCandidatesForLevelV0Policy(
                    level_result.compact_records,
                    current_level->width(), current_level->height(),
                    octave, current_scale, quota,
                    scale_config.max_features_per_cell);
            } else {
                level_keypoints = selectCandidatesForLevelV0Policy(
                    level_result.records,
                    current_level->width(), current_level->height(),
                    octave, current_scale, quota,
                    scale_config.max_features_per_cell);
            }
            all_keypoints.insert(all_keypoints.end(),
                                 level_keypoints.begin(), level_keypoints.end());
            const auto selection_end = std::chrono::steady_clock::now();
            host_selection_ms += std::chrono::duration<double, std::milli>(
                selection_end - selection_start).count();
        }
        output.timing.levels.push_back(level_result.timing);

        if (octave + 1 >= stitch::Config::scale_space_levels) {
            break;
        }

        // V0 downsamples the current level only after detecting it. The
        // downsample itself is a fixed 5-tap Gaussian H/V blur followed by
        // bilinear sampling at sqrt(2) spacing. H/V reuse Stage 1's existing
        // kernels; only resampleSqrt2Kernel is new for this operation.
        float blur_ms = 0.0f;
        DeviceGrayImage blurred = gaussianBlurFixed5TapV1(
            *current_level, stream, &blur_ms);

        const float scale_step = stitch::Config::scale_space_step;
        const int next_width = std::max(1, static_cast<int>(std::lround(
            static_cast<float>(current_level->width()) / scale_step)));
        const int next_height = std::max(1, static_cast<int>(std::lround(
            static_cast<float>(current_level->height()) / scale_step)));

        DeviceGrayImage next_level;
        next_level.allocate(next_width, next_height);
        const dim3 block(kBlockWidth, kBlockHeight);
        const dim3 grid(
            (next_width + kBlockWidth - 1) / kBlockWidth,
            (next_height + kBlockHeight - 1) / kBlockHeight);

        CudaEventTimer resample_timer;
        resample_timer.start(stream.get());
        resampleSqrt2Kernel<<<grid, block, 0, stream.get()>>>(
            blurred.data(), next_level.data(),
            current_level->width(), current_level->height(),
            next_width, next_height, scale_step);
        STITCH_CUDA_CHECK_LAUNCH("resampleSqrt2Kernel");
        resample_timer.stop(stream.get());

        // The blurred intermediate is a local RAII image. Wait for resampling
        // to finish before it is destroyed; the next level remains on device.
        stream.synchronize();
        const float resample_ms = resample_timer.elapsedMilliseconds();

        Stage2HarrisLevelTiming& previous_timing = output.timing.levels.back();
        previous_timing.scale_blur_ms = blur_ms;
        previous_timing.resample_ms = resample_ms;
        output.timing.total_gpu_ms += blur_ms + resample_ms;

        generated_levels.push_back(std::move(next_level));
        current_level = &generated_levels.back();
        current_scale *= stitch::Config::scale_space_step;

        // Preserve V0's early-stop condition after constructing the next level.
        const int minimum_level_size =
            2 * stitch::Config::scale_space_border + 5;
        if (current_level->width() < minimum_level_size ||
            current_level->height() < minimum_level_size) {
            break;
        }
    }

    const auto global_selection_start = std::chrono::steady_clock::now();
    applyGlobalV0SelectionPolicy(
        all_keypoints, scale_config.max_features_total);
    output.keypoints = std::move(all_keypoints);
    const auto global_selection_end = std::chrono::steady_clock::now();
    host_selection_ms += std::chrono::duration<double, std::milli>(
        global_selection_end - global_selection_start).count();
    output.timing.host_candidate_selection_ms = host_selection_ms;

    return output;
}

} // namespace stitch_cuda::v1
