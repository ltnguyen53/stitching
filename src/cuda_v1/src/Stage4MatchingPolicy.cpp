// ============================================================================
// CUDA V1 - STAGE 4 HOST POLICY
// ============================================================================
// The GPU computes the all-pairs squared-L2 matrix and bidirectional nearest-two
// records. This file preserves the V0 post-processing policy on the CPU:
//   1. Lowe ratio test in A->B and B->A directions;
//   2. mutual cross-check;
//   3. stable ordering by ratio, distance, index A, index B;
//   4. duplicate physical-keypoint removal.
//
// Keeping these small, list-oriented decisions on the CPU follows the project
// implementation plan and makes the behavior straightforward to audit.
// ============================================================================

#include "stitch_cuda/v1/stage4_matching_policy.hpp"

#include "stitch/config.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <unordered_set>
#include <utility>
#include <vector>

namespace stitch_cuda::v1 {
namespace {

std::int64_t physicalKeypointIdentity(int keypoint_id, std::size_t feature_index) {
    return keypoint_id >= 0
        ? static_cast<std::int64_t>(keypoint_id)
        : -static_cast<std::int64_t>(feature_index) - 2;
}

float safeSecondDistance(float second_squared, float maximum_squared) {
    return std::isfinite(second_squared) ? second_squared : maximum_squared;
}

float safeBestDistance(float best_squared) {
    return std::max(0.0f, best_squared);
}

} // namespace

Stage4MatchingResultV1 finalizeStage4MatchingV1(
    std::vector<DeviceNearestTwo> forward_nearest,
    std::vector<DeviceNearestTwo> reverse_nearest,
    const std::vector<stitch::Keypoint>& keypoints_a,
    const std::vector<stitch::Keypoint>& keypoints_b,
    const std::vector<int>& keypoint_ids_a,
    const std::vector<int>& keypoint_ids_b,
    std::uint64_t distance_pairs_computed) {
    const auto host_start = std::chrono::steady_clock::now();

    if (forward_nearest.size() != keypoints_a.size() ||
        reverse_nearest.size() != keypoints_b.size() ||
        keypoint_ids_a.size() != keypoints_a.size() ||
        keypoint_ids_b.size() != keypoints_b.size()) {
        throw std::invalid_argument(
            "Stage 4 nearest-neighbor arrays and keypoint metadata must have matching sizes.");
    }

    Stage4MatchingResultV1 output;
    output.forward_nearest = std::move(forward_nearest);
    output.reverse_nearest = std::move(reverse_nearest);

    // V0 returns before entering the pair loop when either side has fewer than
    // two features. Preserve its zeroed diagnostics for this edge case.
    if (keypoints_a.size() < 2 || keypoints_b.size() < 2) {
        output.timing.host_finalization_ms =
            std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - host_start).count();
        return output;
    }

    output.diagnostics.distance_pairs_computed = distance_pairs_computed;
    output.diagnostics.possible_pairs =
        static_cast<std::uint64_t>(keypoints_a.size()) *
        static_cast<std::uint64_t>(keypoints_b.size());

    // Count the same scale-incompatible pairs reported by V0. V0 checks scale
    // before descriptor distance, while V1's basic pairwise kernel constructs
    // the complete matrix and the nearest-two kernel skips incompatible pairs.
    for (const stitch::Keypoint& keypoint_a : keypoints_a) {
        const float scale_a = std::max(1.0e-6f, keypoint_a.scale);
        for (const stitch::Keypoint& keypoint_b : keypoints_b) {
            const float scale_b = std::max(1.0e-6f, keypoint_b.scale);
            const float scale_ratio = std::max(scale_a, scale_b) /
                                      std::min(scale_a, scale_b);
            if (scale_ratio > stitch::Config::max_match_scale_ratio) {
                ++output.diagnostics.scale_rejected_pairs;
            }
        }
    }
    output.diagnostics.scale_compatible_pairs =
        output.diagnostics.possible_pairs - output.diagnostics.scale_rejected_pairs;

    // V0 exits before ratio testing unless both feature arrays contain at least
    // two elements. Preserve that edge-case policy even if nearest records exist.
    if (keypoints_a.size() < 2 || keypoints_b.size() < 2) {
        output.timing.host_finalization_ms =
            std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - host_start).count();
        return output;
    }

    const float maximum_distance_squared =
        stitch::Config::max_descriptor_distance *
        stitch::Config::max_descriptor_distance;
    const float ratio_squared = stitch::Config::ratio_threshold *
                                stitch::Config::ratio_threshold;

    std::vector<std::uint8_t> forward_ratio_pass(keypoints_a.size(), 0);
    std::vector<std::uint8_t> reverse_ratio_pass(keypoints_b.size(), 0);

    // Forward A->B ratio test. The second neighbor is a different physical
    // keypoint identity, not necessarily the next feature-array element.
    for (std::size_t index_a = 0; index_a < output.forward_nearest.size(); ++index_a) {
        const DeviceNearestTwo& nearest = output.forward_nearest[index_a];
        if (nearest.best_index < 0) {
            continue;
        }

        const float second = safeSecondDistance(
            nearest.second_squared, maximum_distance_squared);
        const float best = safeBestDistance(nearest.best_squared);
        const float ratio = std::sqrt(best / std::max(1.0e-12f, second));
        const stitch::Match candidate{
            static_cast<int>(index_a), nearest.best_index,
            std::sqrt(best), ratio};
        output.stage_diagnostics.descriptor_best_candidates.push_back(candidate);

        // Equivalent to (d1 / d2) < ratio_threshold without taking square roots.
        if (nearest.best_squared < ratio_squared * second) {
            forward_ratio_pass[index_a] = 1;
            ++output.diagnostics.forward_ratio_pass;
            output.stage_diagnostics.forward_ratio_candidates.push_back(candidate);
        }
    }

    // Reverse B->A ratio test. This independent direction is required for the
    // bidirectional mutual check used by the original V0 implementation.
    for (std::size_t index_b = 0; index_b < output.reverse_nearest.size(); ++index_b) {
        const DeviceNearestTwo& nearest = output.reverse_nearest[index_b];
        if (nearest.best_index < 0) {
            continue;
        }

        const float second = safeSecondDistance(
            nearest.second_squared, maximum_distance_squared);
        const float best = safeBestDistance(nearest.best_squared);
        if (nearest.best_squared < ratio_squared * second) {
            reverse_ratio_pass[index_b] = 1;
            ++output.diagnostics.reverse_ratio_pass;
            const float ratio = std::sqrt(best / std::max(1.0e-12f, second));
            output.stage_diagnostics.reverse_ratio_candidates.push_back({
                nearest.best_index, static_cast<int>(index_b), std::sqrt(best), ratio});
        }
    }

    std::vector<stitch::Match> descriptor_matches;
    descriptor_matches.reserve(std::min(keypoints_a.size(), keypoints_b.size()));

    // Mutual cross-check is performed only after both directional ratio tests.
    for (std::size_t index_a = 0; index_a < output.forward_nearest.size(); ++index_a) {
        if (!forward_ratio_pass[index_a]) {
            continue;
        }

        const DeviceNearestTwo& nearest = output.forward_nearest[index_a];
        const std::size_t index_b = static_cast<std::size_t>(nearest.best_index);
        if (stitch::Config::mutual_cross_check) {
            if (output.reverse_nearest[index_b].best_index !=
                    static_cast<int>(index_a) ||
                !reverse_ratio_pass[index_b]) {
                continue;
            }
        }

        ++output.diagnostics.mutual_pass;
        const float second = safeSecondDistance(
            nearest.second_squared, maximum_distance_squared);
        const float best = safeBestDistance(nearest.best_squared);
        const float ratio = std::sqrt(best / std::max(1.0e-12f, second));
        const stitch::Match accepted{
            static_cast<int>(index_a), nearest.best_index, std::sqrt(best), ratio};
        descriptor_matches.push_back(accepted);
        output.stage_diagnostics.mutual_candidates.push_back(accepted);
    }

    // Stable deterministic ordering is important because V0 feeds the ordered
    // match list to a PROSAC-like RANSAC sample scheduler.
    std::sort(descriptor_matches.begin(), descriptor_matches.end(),
        [](const stitch::Match& lhs, const stitch::Match& rhs) {
            if (lhs.ratio != rhs.ratio) return lhs.ratio < rhs.ratio;
            if (lhs.distance != rhs.distance) return lhs.distance < rhs.distance;
            if (lhs.index_a != rhs.index_a) return lhs.index_a < rhs.index_a;
            return lhs.index_b < rhs.index_b;
        });

    std::unordered_set<std::int64_t> used_a;
    std::unordered_set<std::int64_t> used_b;
    used_a.reserve(descriptor_matches.size() * 2 + 1);
    used_b.reserve(descriptor_matches.size() * 2 + 1);

    output.matches.reserve(descriptor_matches.size());
    for (const stitch::Match& match : descriptor_matches) {
        const std::size_t index_a = static_cast<std::size_t>(match.index_a);
        const std::size_t index_b = static_cast<std::size_t>(match.index_b);
        const std::int64_t identity_a =
            physicalKeypointIdentity(keypoint_ids_a[index_a], index_a);
        const std::int64_t identity_b =
            physicalKeypointIdentity(keypoint_ids_b[index_b], index_b);
        if (used_a.count(identity_a) || used_b.count(identity_b)) {
            ++output.diagnostics.physical_duplicate_rejected;
            continue;
        }
        used_a.insert(identity_a);
        used_b.insert(identity_b);
        output.matches.push_back(match);
    }

    output.timing.host_finalization_ms =
        std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - host_start).count();
    return output;
}

} // namespace stitch_cuda::v1
