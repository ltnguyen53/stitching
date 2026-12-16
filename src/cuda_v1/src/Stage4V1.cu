// ============================================================================
// CUDA V1 - STAGE 4: DESCRIPTOR MATCHING
// ============================================================================
// Kernel 11, pairwiseDistanceKernel:
//   One CUDA thread computes squared L2 distance for one (A feature, B feature)
//   pair over all 128 descriptor values. A double accumulator mirrors V0's
//   l2DistanceSquared() accumulation; the final matrix stores float distances,
//   as V0's helper returns float.
//
// Kernel 12, nearestTwoKernel:
//   One CUDA thread owns one query feature and scans all candidates. It applies
//   the V0 scale-ratio and maximum-distance filters and retains the two best
//   *distinct physical keypoint identities*. The same kernel is launched once
//   for A->B and once for B->A.
//
// CPU post-processing (in Stage4MatchingPolicy.cpp) intentionally retains the
// Lowe ratio tests, mutual cross-check, stable sort, and one-to-one physical
// keypoint filtering, matching the agreed V1 CPU/GPU split.
// ============================================================================

#include "stitch_cuda/v1/stage4_matching.cuh"

#include "stitch/config.hpp"
#include "stitch_cuda/cuda_check.cuh"
#include "stitch_cuda/cuda_timing.cuh"

#include <cuda_runtime.h>
#include <math_constants.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <utility>
#include <vector>

namespace stitch_cuda::v1 {
namespace {

constexpr int kThreadsPerBlock = 256;
constexpr int kDescriptorDimensions = 128;

__device__ __forceinline__ float safePositiveScale(float scale) {
    // Equivalent to std::max(1.0e-6f, scale) for ordinary finite values and
    // for NaN (std::max keeps its first argument when the comparison is false).
    return scale > 1.0e-6f ? scale : 1.0e-6f;
}

__device__ __forceinline__ long long physicalIdentity(
    const DeviceFeature& feature,
    int feature_index) {
    return feature.keypoint.keypoint_id >= 0
        ? static_cast<long long>(feature.keypoint.keypoint_id)
        : -static_cast<long long>(feature_index) - 2LL;
}

/*
 * KERNEL 11: pairwiseDistanceKernel
 *
 * PURPOSE
 * Build the brute-force squared-L2 distance matrix for two 128-D descriptor
 * arrays. Entry (i,j) stores sum_k (A[i,k] - B[j,k])^2.
 *
 * CUDA MAPPING
 * One CUDA thread computes one descriptor pair. Adjacent threads write
 * adjacent matrix entries, giving a contiguous row-major output layout.
 *
 * NUMERICAL POLICY
 * V0 accumulates each squared difference into a double and converts the final
 * result to float. This kernel uses the same accumulator precision and output
 * conversion. The GPU computes complete distances rather than V0's dynamic
 * CPU early-abandon path; distances discarded by nearest-two cannot become a
 * best or second-best candidate, but early-abandon diagnostic counts therefore
 * are not directly comparable between versions.
 */
__global__ void pairwiseDistanceKernel(
    const DeviceFeature* __restrict__ features_a,
    const DeviceFeature* __restrict__ features_b,
    float* __restrict__ distance_matrix,
    int feature_count_a,
    int feature_count_b,
    int pair_count) {
    const int pair_index = blockIdx.x * blockDim.x + threadIdx.x;
    if (pair_index >= pair_count) {
        return;
    }

    const int index_a = pair_index / feature_count_b;
    const int index_b = pair_index - index_a * feature_count_b;
    const DeviceFeature& feature_a = features_a[index_a];
    const DeviceFeature& feature_b = features_b[index_b];

    double sum_squared = 0.0;
    for (int dimension = 0; dimension < kDescriptorDimensions; ++dimension) {
        const double difference =
            static_cast<double>(feature_a.descriptor[dimension]) -
            static_cast<double>(feature_b.descriptor[dimension]);
        sum_squared += difference * difference;
    }

    distance_matrix[pair_index] = static_cast<float>(sum_squared);
}

// Reproduces matching.cpp::updateNearestTwo(). A second candidate must have a
// different physical identity; two orientation variants of one keypoint are
// not allowed to occupy both nearest-neighbor slots.
__device__ __forceinline__ void updateNearestTwoDevice(
    DeviceNearestTwo& nearest,
    int candidate_index,
    long long candidate_identity,
    float distance_squared) {
    if (candidate_identity == nearest.best_identity) {
        if (distance_squared < nearest.best_squared) {
            nearest.best_squared = distance_squared;
            nearest.best_index = candidate_index;
        }
        return;
    }

    if (candidate_identity == nearest.second_identity) {
        if (distance_squared < nearest.second_squared) {
            nearest.second_squared = distance_squared;
        }
        return;
    }

    // Strict comparisons preserve the first candidate in array order on ties,
    // exactly like V0's sequential loop.
    if (distance_squared < nearest.best_squared) {
        nearest.second_squared = nearest.best_squared;
        nearest.second_identity = nearest.best_identity;
        nearest.best_squared = distance_squared;
        nearest.best_index = candidate_index;
        nearest.best_identity = candidate_identity;
    } else if (distance_squared < nearest.second_squared) {
        nearest.second_squared = distance_squared;
        nearest.second_identity = candidate_identity;
    }
}

/*
 * KERNEL 12: nearestTwoKernel
 *
 * PURPOSE
 * For each query descriptor, find the nearest and second-nearest candidate
 * among candidates that pass V0's scale-ratio and maximum-distance filters.
 *
 * CUDA MAPPING
 * One CUDA thread owns one query descriptor and scans the candidate array.
 * This is intentionally a simple Basic CUDA mapping. `reverse_direction=false`
 * scans A queries against B; true scans B queries against A.
 *
 * INPUT/OUTPUT
 * - distance_matrix: row-major [feature_count_a][feature_count_b].
 * - output[query_index]: best and second-best distances plus physical IDs.
 *
 * NOTE
 * Lowe ratio, mutual cross-check, stable match ordering, and duplicate final
 * filtering remain CPU work, as specified in the V1 partition.
 */
__global__ void nearestTwoKernel(
    const DeviceFeature* __restrict__ features_a,
    const DeviceFeature* __restrict__ features_b,
    const float* __restrict__ distance_matrix,
    DeviceNearestTwo* __restrict__ output,
    int feature_count_a,
    int feature_count_b,
    int query_count,
    float maximum_scale_ratio,
    float maximum_distance_squared,
    bool reverse_direction) {
    const int query_index = blockIdx.x * blockDim.x + threadIdx.x;
    if (query_index >= query_count) {
        return;
    }

    DeviceNearestTwo nearest;
    nearest.best_index = -1;
    nearest.best_identity = -1LL;
    nearest.best_squared = CUDART_INF_F;
    nearest.second_identity = -1LL;
    nearest.second_squared = CUDART_INF_F;

    const int candidate_count = reverse_direction ? feature_count_a : feature_count_b;
    const DeviceFeature& query_feature = reverse_direction
        ? features_b[query_index]
        : features_a[query_index];
    const float query_scale = safePositiveScale(query_feature.keypoint.scale);

    for (int candidate_index = 0; candidate_index < candidate_count; ++candidate_index) {
        const DeviceFeature& candidate_feature = reverse_direction
            ? features_a[candidate_index]
            : features_b[candidate_index];
        const float candidate_scale = safePositiveScale(candidate_feature.keypoint.scale);
        const float scale_ratio = fmaxf(query_scale, candidate_scale) /
                                  fminf(query_scale, candidate_scale);
        if (scale_ratio > maximum_scale_ratio) {
            continue;
        }

        // The distance matrix always uses A-major row ordering, regardless of
        // the direction in which this nearest-neighbor scan is performed.
        const int matrix_index = reverse_direction
            ? candidate_index * feature_count_b + query_index
            : query_index * feature_count_b + candidate_index;
        const float distance_squared = distance_matrix[matrix_index];
        if (distance_squared > maximum_distance_squared) {
            continue;
        }

        updateNearestTwoDevice(
            nearest,
            candidate_index,
            physicalIdentity(candidate_feature, candidate_index),
            distance_squared);
    }

    output[query_index] = nearest;
}

} // namespace

Stage4MatchingResultV1 runStage4MatchingV1(
    const DescribedDeviceFeaturesV1& features_a,
    const DescribedDeviceFeaturesV1& features_b,
    CudaStream& stream) {
    const std::size_t count_a = features_a.size();
    const std::size_t count_b = features_b.size();

    if (features_a.keypoints.size() != count_a ||
        features_b.keypoints.size() != count_b ||
        features_a.keypoint_ids.size() != count_a ||
        features_b.keypoint_ids.size() != count_b) {
        throw std::invalid_argument(
            "Stage 4 received inconsistent device feature and host metadata sizes.");
    }

    if (count_a > static_cast<std::size_t>(std::numeric_limits<int>::max()) ||
        count_b > static_cast<std::size_t>(std::numeric_limits<int>::max())) {
        throw std::overflow_error("Stage 4 feature count exceeds CUDA integer index range.");
    }

    // Preserve V0's empty/small-input behavior: matching requires at least two
    // features in each image before a ratio test can be meaningful.
    if (count_a < 2 || count_b < 2) {
        return finalizeStage4MatchingV1(
            std::vector<DeviceNearestTwo>(count_a),
            std::vector<DeviceNearestTwo>(count_b),
            features_a.keypoints, features_b.keypoints,
            features_a.keypoint_ids, features_b.keypoint_ids, 0);
    }

    if (count_a > std::numeric_limits<std::size_t>::max() / count_b) {
        throw std::overflow_error("Stage 4 pairwise distance matrix size overflow.");
    }
    const std::size_t pair_count_size = count_a * count_b;
    if (pair_count_size > static_cast<std::size_t>(std::numeric_limits<int>::max())) {
        throw std::overflow_error(
            "Stage 4 pairwise distance matrix exceeds the current one-dimensional CUDA launch limit.");
    }

    const int feature_count_a = static_cast<int>(count_a);
    const int feature_count_b = static_cast<int>(count_b);
    const int pair_count = static_cast<int>(pair_count_size);
    const int grid_pairs = (pair_count + kThreadsPerBlock - 1) / kThreadsPerBlock;
    const int grid_forward = (feature_count_a + kThreadsPerBlock - 1) / kThreadsPerBlock;
    const int grid_reverse = (feature_count_b + kThreadsPerBlock - 1) / kThreadsPerBlock;

    // At the maximum configured feature budget (4000 x 4000), this float matrix
    // occupies about 61 MiB. It is a deliberate Basic CUDA design choice and
    // leaves later tiled matching optimizations for V2/V3 profiling.
    DeviceBuffer<float> distance_matrix(pair_count_size);
    DeviceBuffer<DeviceNearestTwo> device_forward(count_a);
    DeviceBuffer<DeviceNearestTwo> device_reverse(count_b);

    CudaEventTimer pairwise_timer;
    pairwise_timer.start(stream.get());
    pairwiseDistanceKernel<<<grid_pairs, kThreadsPerBlock, 0, stream.get()>>>(
        features_a.device_features.data(),
        features_b.device_features.data(),
        distance_matrix.data(),
        feature_count_a, feature_count_b, pair_count);
    STITCH_CUDA_CHECK_LAUNCH("pairwiseDistanceKernel");
    pairwise_timer.stop(stream.get());

    const float maximum_distance_squared =
        stitch::Config::max_descriptor_distance *
        stitch::Config::max_descriptor_distance;

    CudaEventTimer forward_timer;
    forward_timer.start(stream.get());
    nearestTwoKernel<<<grid_forward, kThreadsPerBlock, 0, stream.get()>>>(
        features_a.device_features.data(),
        features_b.device_features.data(),
        distance_matrix.data(), device_forward.data(),
        feature_count_a, feature_count_b, feature_count_a,
        stitch::Config::max_match_scale_ratio,
        maximum_distance_squared, false);
    STITCH_CUDA_CHECK_LAUNCH("nearestTwoKernel A-to-B");
    forward_timer.stop(stream.get());

    CudaEventTimer reverse_timer;
    reverse_timer.start(stream.get());
    nearestTwoKernel<<<grid_reverse, kThreadsPerBlock, 0, stream.get()>>>(
        features_a.device_features.data(),
        features_b.device_features.data(),
        distance_matrix.data(), device_reverse.data(),
        feature_count_a, feature_count_b, feature_count_b,
        stitch::Config::max_match_scale_ratio,
        maximum_distance_squared, true);
    STITCH_CUDA_CHECK_LAUNCH("nearestTwoKernel B-to-A");
    reverse_timer.stop(stream.get());

    std::vector<DeviceNearestTwo> host_forward(count_a);
    std::vector<DeviceNearestTwo> host_reverse(count_b);
    CudaEventTimer download_timer;
    download_timer.start(stream.get());
    device_forward.copyToHost(host_forward.data(), count_a, stream.get());
    device_reverse.copyToHost(host_reverse.data(), count_b, stream.get());
    download_timer.stop(stream.get());
    stream.synchronize();

    const float pairwise_ms = pairwise_timer.elapsedMilliseconds();
    const float forward_ms = forward_timer.elapsedMilliseconds();
    const float reverse_ms = reverse_timer.elapsedMilliseconds();
    const float download_ms = download_timer.elapsedMilliseconds();

    Stage4MatchingResultV1 output = finalizeStage4MatchingV1(
        std::move(host_forward), std::move(host_reverse),
        features_a.keypoints, features_b.keypoints,
        features_a.keypoint_ids, features_b.keypoint_ids,
        static_cast<std::uint64_t>(pair_count_size));

    output.timing.pairwise_distance_kernel_ms = pairwise_ms;
    output.timing.forward_nearest_two_kernel_ms = forward_ms;
    output.timing.reverse_nearest_two_kernel_ms = reverse_ms;
    output.timing.nearest_results_download_ms = download_ms;
    output.timing.total_gpu_ms = pairwise_ms + forward_ms + reverse_ms;
    return output;
}

} // namespace stitch_cuda::v1
