
#include "stitch/matching.hpp"
#include "stitch_cuda/v1/stage4_matching_policy.hpp"

#include <algorithm>
#include <cmath>
#include <iostream>
#include <limits>
#include <utility>

namespace {
stitch::Feature makeFeature(float scale, int dominant_bin) {
    stitch::Feature feature;
    feature.keypoint.scale = scale;
    feature.descriptor.values.fill(0.0f);
    feature.descriptor.values[static_cast<std::size_t>(dominant_bin)] = 1.0f;
    return feature;
}

stitch::Feature makeAngleFeature(float angle) {
    stitch::Feature feature;
    feature.keypoint.scale = 1.0f;
    feature.descriptor.values.fill(0.0f);
    feature.descriptor.values[0] = static_cast<float>(std::cos(angle));
    feature.descriptor.values[1] = static_cast<float>(std::sin(angle));
    return feature;
}
}

int main() {
    using namespace stitch;
    std::vector<Feature> a{
        makeFeature(1.0f, 0), makeFeature(2.0f, 1)
    };
    std::vector<Feature> b{
        makeFeature(1.0f, 0), makeFeature(1.0f, 2),
        makeFeature(2.0f, 1), makeFeature(2.0f, 3)
    };
    b[1].descriptor.values.fill(0.0f);
    b[1].descriptor.values[0] = 0.8f;
    b[1].descriptor.values[1] = 0.6f;
    b[3].descriptor.values.fill(0.0f);
    b[3].descriptor.values[1] = 0.8f;
    b[3].descriptor.values[2] = 0.6f;
    MatchingDiagnostics diagnostics;
    MatchingStageDiagnostics stage_diagnostics;
    const auto matches = matchGradient128(a, b, &diagnostics, &stage_diagnostics);
    if (matches.size() != 2) {
        std::cerr << "Expected two correspondence pairs satisfying mutual and scale-consistency checks, but received "
                  << matches.size() << "\n";
        return 1;
    }
    if (matches[0].index_a != 0 || matches[0].index_b != 0 ||
        matches[1].index_a != 1 || matches[1].index_b != 2) {
        std::cerr << "Mutual matching selected an unexpected point pair\n";
        return 2;
    }
    if (diagnostics.scale_rejected_pairs == 0 || diagnostics.mutual_pass != 2 ||
        diagnostics.reverse_ratio_pass == 0) {
        std::cerr << "Matching diagnostics do not record all bidirectional ratio and scale checks\n";
        return 3;
    }
    if (stage_diagnostics.descriptor_best_candidates.size() != 2 ||
        stage_diagnostics.forward_ratio_candidates.size() != 2 ||
        stage_diagnostics.reverse_ratio_candidates.size() != diagnostics.reverse_ratio_pass ||
        stage_diagnostics.mutual_candidates.size() != 2) {
        std::cerr << "Intermediate statistics do not record the four matching steps correctly: best="
                  << stage_diagnostics.descriptor_best_candidates.size() << ", forward="
                  << stage_diagnostics.forward_ratio_candidates.size() << ", reverse="
                  << stage_diagnostics.reverse_ratio_candidates.size() << ", mutual="
                  << stage_diagnostics.mutual_candidates.size() << "\n";
        return 8;
    }

    std::vector<Feature> ambiguous_a{makeAngleFeature(0.0f), makeAngleFeature(0.2f)};
    std::vector<Feature> ambiguous_b{makeAngleFeature(0.1f), makeAngleFeature(1.2f)};
    MatchingDiagnostics ambiguous_diagnostics;
    MatchingStageDiagnostics ambiguous_stages;
    const auto ambiguous_matches = matchGradient128(
        ambiguous_a, ambiguous_b, &ambiguous_diagnostics, &ambiguous_stages);
    if (!ambiguous_matches.empty()) {
        std::cerr << "A reverse-direction ambiguous pair incorrectly passed the bidirectional Lowe ratio test\n";
        return 4;
    }
    if (ambiguous_diagnostics.ratio_pass == 0) {
        std::cerr << "The ambiguity test did not exercise the forward Lowe-ratio branch\n";
        return 5;
    }
    if (ambiguous_stages.forward_ratio_candidates.empty() ||
        !ambiguous_stages.mutual_candidates.empty()) {
        std::cerr << "Intermediate statistics do not separately record pairs rejected by the reverse ratio test\n";
        return 9;
    }

    auto makeIdentityFeature = [](int identity, int variant, int bin) {
        Feature feature = makeFeature(1.0f, bin);
        feature.keypoint_id = identity;
        feature.orientation_variant = variant;
        return feature;
    };
    std::vector<Feature> multi_a{
        makeIdentityFeature(7, 0, 0), makeIdentityFeature(7, 1, 1),
        makeIdentityFeature(8, 0, 2), makeIdentityFeature(9, 0, 3)
    };
    std::vector<Feature> multi_b{
        makeIdentityFeature(10, 0, 0), makeIdentityFeature(10, 1, 1),
        makeIdentityFeature(11, 0, 2), makeIdentityFeature(12, 0, 3)
    };
    MatchingDiagnostics multi_diagnostics;
    MatchingStageDiagnostics multi_stages;
    const auto physical_matches = matchGradient128(multi_a, multi_b, &multi_diagnostics, &multi_stages);
    if (physical_matches.size() != 3 || multi_diagnostics.physical_duplicate_rejected != 1) {
        std::cerr << "Duplicate matches referring to the same physical keypoint were not removed: correspondence count="
                  << physical_matches.size() << ", rejected="
                  << multi_diagnostics.physical_duplicate_rejected << "\n";
        return 6;
    }
    if (multi_stages.mutual_candidates.size() <= physical_matches.size()) {
        std::cerr << "The mutual-matching output must retain directional variants before duplicate removal\n";
        return 10;
    }
    const auto physical_pair_count = std::count_if(
        physical_matches.begin(), physical_matches.end(), [](const Match& match) {
            return match.index_a < 2 && match.index_b < 2;
        });
    if (physical_pair_count != 1) {
        std::cerr << "The two directional variants were counted as multiple geometric correspondences\n";
        return 7;
    }

    // Exercise V1's CPU post-processing independently of CUDA. The distance
    // matrix and nearest-two arrays are treated as GPU outputs; this test checks
    // that ratio, mutual, ordering and physical-ID cleanup match V0's policy.
    auto makeNearest = [](int best_index, long long best_identity,
                          float best_squared, long long second_identity,
                          float second_squared) {
        stitch_cuda::v1::DeviceNearestTwo value{};
        value.best_index = best_index;
        value.best_identity = best_identity;
        value.best_squared = best_squared;
        value.second_identity = second_identity;
        value.second_squared = second_squared;
        return value;
    };
    std::vector<stitch_cuda::v1::DeviceNearestTwo> v1_forward{
        makeNearest(0, -2, 0.0f, -3, 0.4f),
        makeNearest(2, -4, 0.0f, -5, 0.4f)
    };
    std::vector<stitch_cuda::v1::DeviceNearestTwo> v1_reverse{
        makeNearest(0, -2, 0.0f, -1, std::numeric_limits<float>::infinity()),
        makeNearest(0, -2, 0.4f, -1, std::numeric_limits<float>::infinity()),
        makeNearest(1, -3, 0.0f, -1, std::numeric_limits<float>::infinity()),
        makeNearest(1, -3, 0.4f, -1, std::numeric_limits<float>::infinity())
    };
    const auto v1_policy = stitch_cuda::v1::finalizeStage4MatchingV1(
        std::move(v1_forward), std::move(v1_reverse),
        std::vector<Keypoint>{a[0].keypoint, a[1].keypoint},
        std::vector<Keypoint>{b[0].keypoint, b[1].keypoint,
                              b[2].keypoint, b[3].keypoint},
        std::vector<int>{-1, -1}, std::vector<int>{-1, -1, -1, -1}, 8);
    if (v1_policy.matches.size() != matches.size() ||
        v1_policy.matches[0].index_a != matches[0].index_a ||
        v1_policy.matches[0].index_b != matches[0].index_b ||
        v1_policy.matches[1].index_a != matches[1].index_a ||
        v1_policy.matches[1].index_b != matches[1].index_b) {
        std::cerr << "V1 host finalization does not reproduce V0 match identities/order\n";
        return 11;
    }
    if (v1_policy.diagnostics.forward_ratio_pass != diagnostics.ratio_pass ||
        v1_policy.diagnostics.reverse_ratio_pass != diagnostics.reverse_ratio_pass ||
        v1_policy.diagnostics.mutual_pass != diagnostics.mutual_pass ||
        v1_policy.diagnostics.scale_rejected_pairs != diagnostics.scale_rejected_pairs) {
        std::cerr << "V1 host finalization counters disagree with V0 ratio/scale/mutual policy\n";
        return 12;
    }

    // A separate identity test ensures the CPU finalizer treats multiple
    // descriptor variants of one physical keypoint as one geometric point.
    std::vector<stitch_cuda::v1::DeviceNearestTwo> duplicate_forward{
        makeNearest(0, 10, 0.0f, 11, 2.0f),
        makeNearest(1, 10, 0.0f, 11, 2.0f),
        makeNearest(2, 11, 0.0f, 10, 2.0f),
        makeNearest(3, 12, 0.0f, 10, 2.0f)
    };
    std::vector<stitch_cuda::v1::DeviceNearestTwo> duplicate_reverse{
        makeNearest(0, 7, 0.0f, 8, 2.0f),
        makeNearest(1, 7, 0.0f, 8, 2.0f),
        makeNearest(2, 8, 0.0f, 7, 2.0f),
        makeNearest(3, 9, 0.0f, 7, 2.0f)
    };
    const auto duplicate_policy = stitch_cuda::v1::finalizeStage4MatchingV1(
        std::move(duplicate_forward), std::move(duplicate_reverse),
        std::vector<Keypoint>(4, Keypoint{}),
        std::vector<Keypoint>(4, Keypoint{}),
        std::vector<int>{7, 7, 8, 9}, std::vector<int>{10, 10, 11, 12}, 16);
    if (duplicate_policy.matches.size() != 3 ||
        duplicate_policy.diagnostics.physical_duplicate_rejected != 1) {
        std::cerr << "V1 host finalization failed to remove duplicate physical-keypoint pairs\n";
        return 13;
    }

    const auto small_input_policy = stitch_cuda::v1::finalizeStage4MatchingV1(
        std::vector<stitch_cuda::v1::DeviceNearestTwo>(1),
        std::vector<stitch_cuda::v1::DeviceNearestTwo>(1),
        std::vector<Keypoint>(1, Keypoint{}),
        std::vector<Keypoint>(1, Keypoint{}),
        std::vector<int>{0}, std::vector<int>{0}, 0);
    if (!small_input_policy.matches.empty() ||
        small_input_policy.diagnostics.possible_pairs != 0 ||
        small_input_policy.diagnostics.scale_rejected_pairs != 0) {
        std::cerr << "V1 host finalization did not preserve V0's small-input early return\n";
        return 14;
    }

    std::cout << "PASS: bidirectional Lowe ratio and mutual cross-check; forward passes="
              << diagnostics.ratio_pass << ", reverse ratio passes="
              << diagnostics.reverse_ratio_pass << " ; reverse-direction ambiguous pairs were rejected; duplicate physical keypoints were removed\n";
    return 0;
}
