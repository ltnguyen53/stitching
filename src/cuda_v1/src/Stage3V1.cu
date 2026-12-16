// ============================================================================
// CUDA V1 - STAGE 3: DESCRIPTION
// ============================================================================
// This translation unit ports stitch::describeGradient128() from
// src/features.cpp. The active V0 configuration uses:
//   - one dominant orientation per keypoint;
//   - no affine shape adaptation (identity shape);
//   - a 16x16 sampling grid;
//   - a 4x4 spatial grid and 8 orientation bins (128 values);
//   - RootSIFT normalization.
//
// Kernel 9, describeKeypointsKernel:
//   One CUDA thread owns one keypoint. It builds the circular 36-bin orientation
//   histogram, smooths it six times, selects the dominant orientation, samples
//   the 16x16 descriptor support, accumulates the 4x4x8 histogram and normalizes
//   the resulting 128 values.
//
// Kernel 10, gatherValidKernel:
//   One CUDA thread copies one valid descriptor into the compact output array.
//   A stable valid-index list is prepared on the host from the small validity
//   flags, preserving V0's keypoint iteration order. The kernel also performs
//   V0's post-description working-to-native coordinate/scale mapping so Stage 4
//   can consume native-space feature metadata without copying descriptors back.
//
// This is Basic CUDA, not a tuned descriptor implementation. Each thread does
// the per-keypoint histogram work sequentially to preserve a clear, auditable
// mapping to V0. More parallel histogram construction can be considered later
// only after profiling and numerical comparison.
// ============================================================================

#include "stitch_cuda/v1/stage3_description.cuh"

#include "stitch/config.hpp"
#include "stitch_cuda/cuda_check.cuh"
#include "stitch_cuda/cuda_timing.cuh"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cfloat>
#include <cmath>
#include <cstddef>
#include <limits>
#include <stdexcept>
#include <vector>

namespace stitch_cuda::v1 {
namespace {

constexpr int kThreadsPerBlock = 128;
constexpr int kOrientationBins = 36;
constexpr int kSpatialCells = 4;
constexpr int kDescriptorOrientationBins = 8;
constexpr int kDescriptorSamples = 16;
constexpr int kDescriptorValues = 128;
constexpr float kPi = 3.14159265358979323846f;
constexpr float kTwoPi = 2.0f * kPi;
constexpr float kSqrt2 = 1.41421356237f;

__device__ __forceinline__ float clampFloat(float value, float low, float high) {
    return value < low ? low : (value > high ? high : value);
}

// This is the device equivalent of features.cpp::sampleBilinear(). The CPU
// function returns zero for coordinates outside the image and otherwise uses
// the same four-neighbour interpolation and operation grouping.
__device__ __forceinline__ float sampleBilinearDevice(
    const float* image, int width, int height, float x, float y) {
    if (x < 0.0f || y < 0.0f ||
        x > static_cast<float>(width - 1) ||
        y > static_cast<float>(height - 1)) {
        return 0.0f;
    }

    const int x0 = static_cast<int>(floorf(x));
    const int y0 = static_cast<int>(floorf(y));
    const int x1 = x0 + 1 < width ? x0 + 1 : width - 1;
    const int y1 = y0 + 1 < height ? y0 + 1 : height - 1;
    const float dx = x - static_cast<float>(x0);
    const float dy = y - static_cast<float>(y0);

    return (1.0f - dy) * (
               (1.0f - dx) * image[static_cast<std::size_t>(y0) * width + x0] +
               dx * image[static_cast<std::size_t>(y0) * width + x1]) +
           dy * (
               (1.0f - dx) * image[static_cast<std::size_t>(y1) * width + x0] +
               dx * image[static_cast<std::size_t>(y1) * width + x1]);
}

// Descriptor gradients deliberately use central differences sampled at
// possibly subpixel positions. Harris detection uses Sobel 3x3 instead; the two
// gradient definitions must not be interchanged.
__device__ __forceinline__ float gradXAtDevice(
    const float* image, int width, int height, float x, float y, float step) {
    return (sampleBilinearDevice(image, width, height, x + step, y) -
            sampleBilinearDevice(image, width, height, x - step, y)) /
           (2.0f * step);
}

__device__ __forceinline__ float gradYAtDevice(
    const float* image, int width, int height, float x, float y, float step) {
    return (sampleBilinearDevice(image, width, height, x, y + step) -
            sampleBilinearDevice(image, width, height, x, y - step)) /
           (2.0f * step);
}

// Computes the single dominant orientation required by V0's active
// multi_orientation=false configuration. The implementation follows the CPU
// order: visit the 17x17 support in row-major order, linearly split each sample
// between adjacent circular bins, then smooth the 36-bin histogram six times.
__device__ __forceinline__ bool dominantOrientationDevice(
    const float* gray,
    int width,
    int height,
    const DeviceKeypoint& keypoint,
    float scale,
    float& output_angle) {
    float histogram[kOrientationBins];
    float smoothed[kOrientationBins];
    for (int bin = 0; bin < kOrientationBins; ++bin) {
        histogram[bin] = 0.0f;
    }

    const float radius = stitch::Config::orientation_support_radius * scale;
    const float sigma = stitch::Config::orientation_gaussian_sigma * scale;
    const float inverse_two_sigma_squared = 1.0f / (2.0f * sigma * sigma);
    const float step = scale;
    const int samples = static_cast<int>(ceilf(radius / step));

    for (int iy = -samples; iy <= samples; ++iy) {
        for (int ix = -samples; ix <= samples; ++ix) {
            const float dx = static_cast<float>(ix) * step;
            const float dy = static_cast<float>(iy) * step;
            const float x = keypoint.x + dx;
            const float y = keypoint.y + dy;
            if (x < 1.0f + step || y < 1.0f + step ||
                x >= static_cast<float>(width) - 1.0f - step ||
                y >= static_cast<float>(height) - 1.0f - step) {
                continue;
            }

            const float gx = gradXAtDevice(gray, width, height, x, y, step);
            const float gy = gradYAtDevice(gray, width, height, x, y, step);
            const float magnitude = hypotf(gx, gy) *
                expf(-(dx * dx + dy * dy) * inverse_two_sigma_squared);

            float angle = atan2f(gy, gx);
            if (angle < 0.0f) {
                angle += kTwoPi;
            }
            const float orientation_bin =
                angle * (static_cast<float>(kOrientationBins) / kTwoPi);
            const float floor_bin = floorf(orientation_bin);
            const int bin0 = static_cast<int>(floor_bin) % kOrientationBins;
            const int bin1 = (bin0 + 1) % kOrientationBins;
            const float interpolation = orientation_bin - floor_bin;
            histogram[bin0] += magnitude * (1.0f - interpolation);
            histogram[bin1] += magnitude * interpolation;
        }
    }

    // Circular 3-tap smoothing. Ping-pong between two arrays so no bin reads a
    // value already modified during the same pass.
    float* current = histogram;
    float* next = smoothed;
    for (int pass = 0; pass < 6; ++pass) {
        for (int bin = 0; bin < kOrientationBins; ++bin) {
            const int left = (bin + kOrientationBins - 1) % kOrientationBins;
            const int right = (bin + 1) % kOrientationBins;
            next[bin] = 0.25f * current[left] +
                        0.50f * current[bin] +
                        0.25f * current[right];
        }
        float* temporary = current;
        current = next;
        next = temporary;
    }

    float maximum = current[0];
    int first_maximum_index = 0;
    for (int bin = 1; bin < kOrientationBins; ++bin) {
        // Strict greater-than preserves std::max_element's first-maximum tie.
        if (current[bin] > maximum) {
            maximum = current[bin];
            first_maximum_index = bin;
        }
    }
    if (!(maximum > 1.0e-10f) || !isfinite(maximum)) {
        return false;
    }

    bool found_local_peak = false;
    float best_strength = -FLT_MAX;
    float best_angle = 0.0f;
    for (int bin = 0; bin < kOrientationBins; ++bin) {
        const float left = current[(bin + kOrientationBins - 1) % kOrientationBins];
        const float center = current[bin];
        const float right = current[(bin + 1) % kOrientationBins];
        const bool local_maximum = center >= left && center >= right &&
                                   (center > left || center > right);
        if (!local_maximum ||
            center < stitch::Config::orientation_secondary_peak_ratio * maximum) {
            continue;
        }

        const float denominator = left - 2.0f * center + right;
        const float offset = fabsf(denominator) > 1.0e-8f
            ? 0.5f * (left - right) / denominator : 0.0f;
        const float angle = fmodf(
            (static_cast<float>(bin) + clampFloat(offset, -0.5f, 0.5f)) *
                (kTwoPi / static_cast<float>(kOrientationBins)) + kTwoPi,
            kTwoPi);

        // V0 stable-sorts peaks by strength descending, then angle ascending.
        // Since multi-orientation is disabled, only the first sorted peak is
        // retained; this comparison is equivalent without storing a peak list.
        if (!found_local_peak || center > best_strength ||
            (center == best_strength && angle < best_angle)) {
            found_local_peak = true;
            best_strength = center;
            best_angle = angle;
        }
    }

    if (found_local_peak) {
        output_angle = best_angle;
    } else {
        // V0 falls back to the first maximum bin when no strict local peak
        // satisfies the peak predicate (for example, a flat plateau).
        output_angle = static_cast<float>(first_maximum_index) *
                       (kTwoPi / static_cast<float>(kOrientationBins));
    }
    return isfinite(output_angle);
}

// Builds V0's 4x4x8 gradient histogram. Shape adaptation is disabled in the
// current V0 configuration, so canonical-to-image and image-to-canonical
// transforms are identity mappings. Sample order and interpolation order match
// features.cpp::buildGradientDescriptor().
__device__ __forceinline__ bool buildDescriptorDevice(
    const float* gray,
    int width,
    int height,
    const DeviceKeypoint& keypoint,
    float scale,
    float angle,
    float* descriptor) {
    const float border = (kSqrt2 * 7.5f + 1.0f) * scale + 1.0f;
    if (keypoint.x < border || keypoint.y < border ||
        keypoint.x >= static_cast<float>(width) - border ||
        keypoint.y >= static_cast<float>(height) - border) {
        return false;
    }

    for (int index = 0; index < kDescriptorValues; ++index) {
        descriptor[index] = 0.0f;
    }

    const float cosine = cosf(angle);
    const float sine = sinf(angle);
    const float step = scale;
    const float sigma = stitch::Config::descriptor_gaussian_sigma * scale;
    const float inverse_two_sigma_squared = 1.0f / (2.0f * sigma * sigma);

    for (int sy = 0; sy < kDescriptorSamples; ++sy) {
        for (int sx = 0; sx < kDescriptorSamples; ++sx) {
            const float px = (static_cast<float>(sx) - 7.5f) * scale;
            const float py = (static_cast<float>(sy) - 7.5f) * scale;
            const float rotated_x = px * cosine - py * sine;
            const float rotated_y = px * sine + py * cosine;
            const float x = keypoint.x + rotated_x;
            const float y = keypoint.y + rotated_y;

            if (x < step + 1.0f || y < step + 1.0f ||
                x >= static_cast<float>(width) - step - 1.0f ||
                y >= static_cast<float>(height) - step - 1.0f) {
                continue;
            }

            const float gx = gradXAtDevice(gray, width, height, x, y, step);
            const float gy = gradYAtDevice(gray, width, height, x, y, step);
            const float magnitude = hypotf(gx, gy) *
                expf(-(rotated_x * rotated_x + rotated_y * rotated_y) *
                     inverse_two_sigma_squared);

            float theta = atan2f(gy, gx) - angle;
            while (theta < 0.0f) {
                theta += kTwoPi;
            }
            while (theta >= kTwoPi) {
                theta -= kTwoPi;
            }

            const float orientation_bin =
                theta * (static_cast<float>(kDescriptorOrientationBins) / kTwoPi);
            const float floor_orientation_bin = floorf(orientation_bin);
            const int orientation0 =
                static_cast<int>(floor_orientation_bin) % kDescriptorOrientationBins;
            const int orientation1 = (orientation0 + 1) % kDescriptorOrientationBins;
            const float orientation_fraction =
                orientation_bin - floor_orientation_bin;

            const float column_bin = (rotated_x / scale + 8.0f) / 4.0f - 0.5f;
            const float row_bin = (rotated_y / scale + 8.0f) / 4.0f - 0.5f;
            const int column0 = static_cast<int>(floorf(column_bin));
            const int row0 = static_cast<int>(floorf(row_bin));
            const float column_fraction = column_bin - static_cast<float>(column0);
            const float row_fraction = row_bin - static_cast<float>(row0);

            for (int row_offset = 0; row_offset <= 1; ++row_offset) {
                for (int column_offset = 0; column_offset <= 1; ++column_offset) {
                    const int row = row0 + row_offset;
                    const int column = column0 + column_offset;
                    if (row < 0 || row >= kSpatialCells ||
                        column < 0 || column >= kSpatialCells) {
                        continue;
                    }

                    const float spatial_weight =
                        (row_offset ? row_fraction : 1.0f - row_fraction) *
                        (column_offset ? column_fraction : 1.0f - column_fraction);
                    const int base =
                        (row * kSpatialCells + column) * kDescriptorOrientationBins;
                    descriptor[base + orientation0] +=
                        magnitude * spatial_weight * (1.0f - orientation_fraction);
                    descriptor[base + orientation1] +=
                        magnitude * spatial_weight * orientation_fraction;
                }
            }
        }
    }
    return true;
}

// V0's RootSIFT path: double-precision L1 sum, elementwise square root,
// double-precision L2 accumulation, then L2 normalization. The ordinary SIFT
// branch is also retained so the kernel follows the shared Config flag.
__device__ __forceinline__ bool normalizeDescriptorDevice(
    float* descriptor, bool root_sift) {
    if (root_sift) {
        double l1 = 0.0;
        for (int index = 0; index < kDescriptorValues; ++index) {
            l1 += fmaxf(0.0f, descriptor[index]);
        }
        if (!(l1 > 1.0e-12) || !isfinite(l1)) {
            return false;
        }

        double l2_squared = 0.0;
        for (int index = 0; index < kDescriptorValues; ++index) {
            descriptor[index] = sqrtf(
                static_cast<float>(fmaxf(0.0f, descriptor[index]) / l1));
            l2_squared += static_cast<double>(descriptor[index]) * descriptor[index];
        }
        const double l2 = sqrt(l2_squared);
        if (!(l2 > 1.0e-12) || !isfinite(l2)) {
            return false;
        }
        for (int index = 0; index < kDescriptorValues; ++index) {
            descriptor[index] = static_cast<float>(descriptor[index] / l2);
        }
        return true;
    }

    double sum = 0.0;
    for (int index = 0; index < kDescriptorValues; ++index) {
        sum += static_cast<double>(descriptor[index]) * descriptor[index];
    }
    const double norm = sqrt(sum);
    if (!(norm > 1.0e-12) || !isfinite(norm)) {
        return false;
    }
    for (int index = 0; index < kDescriptorValues; ++index) {
        descriptor[index] = static_cast<float>(descriptor[index] / norm);
        descriptor[index] = fminf(descriptor[index], 0.2f);
    }

    double clipped_sum = 0.0;
    for (int index = 0; index < kDescriptorValues; ++index) {
        clipped_sum += static_cast<double>(descriptor[index]) * descriptor[index];
    }
    const double clipped_norm = sqrt(clipped_sum);
    if (!(clipped_norm > 1.0e-12) || !isfinite(clipped_norm)) {
        return false;
    }
    for (int index = 0; index < kDescriptorValues; ++index) {
        descriptor[index] = static_cast<float>(descriptor[index] / clipped_norm);
    }
    return true;
}

/*
 * KERNEL 9: describeKeypointsKernel
 *
 * PURPOSE
 * Create one SIFT-like 128-D gradient descriptor for each Harris keypoint.
 *
 * CUDA MAPPING
 * One CUDA thread processes one keypoint. The thread computes the local
 * orientation histogram and all 16x16 descriptor samples sequentially. This
 * keeps each feature's accumulation order deterministic and makes the V0
 * correspondence straightforward to inspect.
 *
 * OUTPUT
 *   feature_records[i] - the keypoint metadata (with the assigned angle) and
 *                        its 128 descriptor values, in original keypoint order.
 *   valid_flags[i]     - 1 if orientation, sampling and normalization succeed;
 *                        otherwise 0. This is compacted by Kernel 10.
 *
 * ACTIVE V0 POLICY
 *   RootSIFT follows Config::use_root_sift_descriptor. Multi-orientation and
 *   affine adaptation are required to be disabled by the host wrapper, matching
 *   the current V0 configuration.
 */
__global__ void describeKeypointsKernel(
    const float* __restrict__ gray,
    const DeviceKeypoint* __restrict__ input_keypoints,
    DeviceFeature* __restrict__ feature_records,
    int* __restrict__ valid_flags,
    int keypoint_count,
    int width,
    int height,
    float scale_min,
    float scale_max,
    bool root_sift) {
    const int keypoint_index = blockIdx.x * blockDim.x + threadIdx.x;
    if (keypoint_index >= keypoint_count) {
        return;
    }

    const DeviceKeypoint input = input_keypoints[keypoint_index];
    DeviceFeature& output = feature_records[keypoint_index];
    output.keypoint = input;
    output.keypoint.scale = clampFloat(input.scale, scale_min, scale_max);
    output.keypoint.angle = 0.0f;
    for (int descriptor_index = 0;
         descriptor_index < kDescriptorValues;
         ++descriptor_index) {
        output.descriptor[descriptor_index] = 0.0f;
    }
    valid_flags[keypoint_index] = 0;

    float angle = 0.0f;
    if (!dominantOrientationDevice(
            gray, width, height, output.keypoint,
            output.keypoint.scale, angle)) {
        return;
    }
    output.keypoint.angle = angle;

    if (!buildDescriptorDevice(
            gray, width, height, output.keypoint,
            output.keypoint.scale, angle, output.descriptor)) {
        return;
    }
    if (!normalizeDescriptorDevice(output.descriptor, root_sift)) {
        return;
    }

    valid_flags[keypoint_index] = 1;
}

/*
 * KERNEL 10: gatherValidKernel
 *
 * PURPOSE
 * Compact valid descriptor records while keeping their original input order.
 *
 * CUDA MAPPING
 * One CUDA thread copies one output descriptor. `valid_indices` is an
 * increasing list prepared by a stable host scan of the small valid_flags
 * array. This avoids nondeterministic atomic compaction and preserves V0's
 * vector insertion order (keypoint 0, keypoint 1, ...).
 *
 * COORDINATE MAPPING
 * V0 calls mapFeaturesToNativeResolution() after describeGradient128(). This
 * kernel applies the same pixel-center coordinate mapping and scale support
 * factor to the compacted device keypoint. Descriptor values are unchanged.
 */
__global__ void gatherValidKernel(
    const DeviceFeature* __restrict__ feature_records,
    const int* __restrict__ valid_indices,
    DeviceFeature* __restrict__ compact_features,
    DeviceKeypoint* __restrict__ compact_keypoints,
    int valid_count,
    int native_width,
    int native_height,
    int working_width,
    int working_height) {
    const int output_index = blockIdx.x * blockDim.x + threadIdx.x;
    if (output_index >= valid_count) {
        return;
    }

    const int source_index = valid_indices[output_index];
    DeviceFeature feature = feature_records[source_index];

    // Keep the same double-precision scale-support calculation as V0.
    const double scale_support = sqrt(
        (static_cast<double>(native_width) / working_width) *
        (static_cast<double>(native_height) / working_height));

    // Same pixel-center transform as mapWorkingToNativeCoordinate().
    feature.keypoint.x = static_cast<float>(
        (static_cast<double>(feature.keypoint.x) + 0.5) * native_width /
            working_width - 0.5);
    feature.keypoint.y = static_cast<float>(
        (static_cast<double>(feature.keypoint.y) + 0.5) * native_height /
            working_height - 0.5);
    feature.keypoint.scale = static_cast<float>(
        static_cast<double>(feature.keypoint.scale) * scale_support);

    compact_features[output_index] = feature;
    compact_keypoints[output_index] = feature.keypoint;
}

} // namespace

DescribedDeviceFeaturesV1 runStage3DescriptionV1(
    const DeviceGrayImage& working_gray,
    const std::vector<stitch::Keypoint>& keypoints,
    int native_width,
    int native_height,
    CudaStream& stream) {
    if (working_gray.empty()) {
        throw std::invalid_argument(
            "Stage 3 received an empty or inconsistent device grayscale image.");
    }
    if (native_width <= 0 || native_height <= 0) {
        throw std::invalid_argument(
            "Stage 3 requires positive native image dimensions.");
    }
    if (stitch::Config::use_multi_orientation_assignment) {
        throw std::logic_error(
            "V1.3 currently follows V0's active single-orientation configuration; "
            "multi-orientation assignment is disabled in Config.");
    }
    if (stitch::Config::use_affine_shape_adaptation) {
        throw std::logic_error(
            "V1.3 currently follows V0's identity-shape configuration; "
            "affine shape adaptation is disabled in Config.");
    }

    DescribedDeviceFeaturesV1 output;
    if (keypoints.empty()) {
        return output;
    }

    const int width = working_gray.width();
    const int height = working_gray.height();
    const std::size_t keypoint_count = keypoints.size();
    if (keypoint_count > static_cast<std::size_t>(std::numeric_limits<int>::max())) {
        throw std::overflow_error("Stage 3 keypoint count exceeds CUDA kernel index range.");
    }

    std::vector<DeviceKeypoint> host_keypoints(keypoint_count);
    for (std::size_t index = 0; index < keypoint_count; ++index) {
        const stitch::Keypoint& source = keypoints[index];
        DeviceKeypoint& destination = host_keypoints[index];
        destination.x = source.x;
        destination.y = source.y;
        destination.response = source.response;
        destination.angle = source.angle;
        destination.scale = source.scale;
        destination.octave = source.octave;
        destination.keypoint_id = static_cast<int>(index);
    }

    DeviceBuffer<DeviceKeypoint> device_keypoints(keypoint_count);
    DeviceBuffer<DeviceFeature> feature_records(keypoint_count);
    DeviceBuffer<int> device_valid_flags(keypoint_count);

    CudaEventTimer keypoint_upload_timer;
    keypoint_upload_timer.start(stream.get());
    device_keypoints.copyFromHost(host_keypoints.data(), keypoint_count, stream.get());
    keypoint_upload_timer.stop(stream.get());

    const int count = static_cast<int>(keypoint_count);
    const int grid_size = (count + kThreadsPerBlock - 1) / kThreadsPerBlock;
    CudaEventTimer describe_timer;
    describe_timer.start(stream.get());
    describeKeypointsKernel<<<grid_size, kThreadsPerBlock, 0, stream.get()>>>(
        working_gray.data(), device_keypoints.data(),
        feature_records.data(), device_valid_flags.data(),
        count, width, height,
        stitch::Config::descriptor_scale_min,
        stitch::Config::descriptor_scale_max,
        stitch::Config::use_root_sift_descriptor);
    STITCH_CUDA_CHECK_LAUNCH("describeKeypointsKernel");
    describe_timer.stop(stream.get());

    // Only one integer validity flag per input keypoint is transferred to the
    // host. The 128-float descriptor records remain device-resident.
    std::vector<int> host_valid_flags(keypoint_count, 0);
    CudaEventTimer valid_download_timer;
    valid_download_timer.start(stream.get());
    device_valid_flags.copyToHost(
        host_valid_flags.data(), keypoint_count, stream.get());
    valid_download_timer.stop(stream.get());
    stream.synchronize();

    const auto compaction_start = std::chrono::steady_clock::now();
    std::vector<int> valid_indices;
    valid_indices.reserve(keypoint_count);
    for (std::size_t index = 0; index < keypoint_count; ++index) {
        if (host_valid_flags[index] != 0) {
            valid_indices.push_back(static_cast<int>(index));
        }
    }
    const auto compaction_end = std::chrono::steady_clock::now();

    output.timing.keypoint_upload_ms = keypoint_upload_timer.elapsedMilliseconds();
    output.timing.describe_kernel_ms = describe_timer.elapsedMilliseconds();
    output.timing.valid_flag_download_ms = valid_download_timer.elapsedMilliseconds();
    output.timing.host_stable_compaction_ms =
        std::chrono::duration<double, std::milli>(
            compaction_end - compaction_start).count();

    if (valid_indices.empty()) {
        output.timing.total_gpu_ms =
            output.timing.keypoint_upload_ms +
            output.timing.describe_kernel_ms +
            output.timing.valid_flag_download_ms;
        return output;
    }

    const std::size_t valid_count = valid_indices.size();
    DeviceBuffer<int> device_valid_indices(valid_count);
    DeviceBuffer<DeviceFeature> compact_features(valid_count);
    DeviceBuffer<DeviceKeypoint> compact_keypoints(valid_count);

    CudaEventTimer index_upload_timer;
    index_upload_timer.start(stream.get());
    device_valid_indices.copyFromHost(
        valid_indices.data(), valid_count, stream.get());
    index_upload_timer.stop(stream.get());

    const int compact_count = static_cast<int>(valid_count);
    const int gather_grid =
        (compact_count + kThreadsPerBlock - 1) / kThreadsPerBlock;
    CudaEventTimer gather_timer;
    gather_timer.start(stream.get());
    gatherValidKernel<<<gather_grid, kThreadsPerBlock, 0, stream.get()>>>(
        feature_records.data(), device_valid_indices.data(),
        compact_features.data(), compact_keypoints.data(), compact_count,
        native_width, native_height, width, height);
    STITCH_CUDA_CHECK_LAUNCH("gatherValidKernel");
    gather_timer.stop(stream.get());

    // Download compact keypoint metadata only. The descriptor matrix itself is
    // deliberately not copied to host; Stage 4 consumes compact_features.
    std::vector<DeviceKeypoint> compact_host_keypoints(valid_count);
    CudaEventTimer metadata_download_timer;
    metadata_download_timer.start(stream.get());
    compact_keypoints.copyToHost(
        compact_host_keypoints.data(), valid_count, stream.get());
    metadata_download_timer.stop(stream.get());
    stream.synchronize();

    output.keypoints.reserve(valid_count);
    output.keypoint_ids.reserve(valid_count);
    for (const DeviceKeypoint& source : compact_host_keypoints) {
        output.keypoint_ids.push_back(source.keypoint_id);
        stitch::Keypoint keypoint;
        keypoint.x = source.x;
        keypoint.y = source.y;
        keypoint.response = source.response;
        keypoint.angle = source.angle;
        keypoint.scale = source.scale;
        keypoint.octave = source.octave;
        output.keypoints.push_back(keypoint);
    }

    output.timing.valid_index_upload_ms = index_upload_timer.elapsedMilliseconds();
    output.timing.gather_kernel_ms = gather_timer.elapsedMilliseconds();
    output.timing.metadata_download_ms = metadata_download_timer.elapsedMilliseconds();
    output.timing.total_gpu_ms =
        output.timing.keypoint_upload_ms +
        output.timing.describe_kernel_ms +
        output.timing.valid_flag_download_ms +
        output.timing.valid_index_upload_ms +
        output.timing.gather_kernel_ms +
        output.timing.metadata_download_ms;

    output.device_features = std::move(compact_features);
    return output;
}

} // namespace stitch_cuda::v1
