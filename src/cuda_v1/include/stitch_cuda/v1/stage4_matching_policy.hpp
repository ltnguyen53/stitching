// Host-side policy for V1 descriptor matching.
// The expensive pairwise distances and nearest-two scans are computed by CUDA.
// This small host layer deliberately retains V0's Lowe ratio, mutual check,
// deterministic ordering, and physical-keypoint duplicate removal.
#pragma once

#include "stitch/types.hpp"
#include "stitch_cuda/v1/cuda_v1_types.cuh"

#include <cstddef>
#include <cstdint>
#include <vector>

namespace stitch_cuda::v1 {

struct Stage4MatchingDiagnosticsV1 {
    std::uint64_t possible_pairs = 0;
    std::uint64_t distance_pairs_computed = 0;
    std::uint64_t scale_compatible_pairs = 0;
    std::uint64_t scale_rejected_pairs = 0;
    std::size_t forward_ratio_pass = 0;
    std::size_t reverse_ratio_pass = 0;
    std::size_t mutual_pass = 0;
    std::size_t physical_duplicate_rejected = 0;
};

struct Stage4MatchingTimingV1 {
    float pairwise_distance_kernel_ms = 0.0f;
    float forward_nearest_two_kernel_ms = 0.0f;
    float reverse_nearest_two_kernel_ms = 0.0f;
    float nearest_results_download_ms = 0.0f;
    double host_finalization_ms = 0.0;
    float total_gpu_ms = 0.0f;
};

struct Stage4MatchingResultV1 {
    // Host copies of the compact nearest-two records. They are small metadata;
    // the descriptor matrices themselves remain resident on the GPU.
    std::vector<DeviceNearestTwo> forward_nearest;
    std::vector<DeviceNearestTwo> reverse_nearest;
    std::vector<stitch::Match> matches;
    Stage4MatchingDiagnosticsV1 diagnostics;
    stitch::MatchingStageDiagnostics stage_diagnostics;
    Stage4MatchingTimingV1 timing;
};

// Applies the CPU-side post-processing that V0 performs after nearest-two:
// squared Lowe ratio in each direction, mutual cross-check, stable quality sort,
// then one-to-one physical-keypoint filtering. It intentionally does not
// recompute descriptor distances on the CPU.
Stage4MatchingResultV1 finalizeStage4MatchingV1(
    std::vector<DeviceNearestTwo> forward_nearest,
    std::vector<DeviceNearestTwo> reverse_nearest,
    const std::vector<stitch::Keypoint>& keypoints_a,
    const std::vector<stitch::Keypoint>& keypoints_b,
    const std::vector<int>& keypoint_ids_a,
    const std::vector<int>& keypoint_ids_b,
    std::uint64_t distance_pairs_computed);

} // namespace stitch_cuda::v1
