// Matching policy: descriptor distances are squared L2 distances over 128 values. The
// implementation finds the two nearest *physical keypoints* in both A->B and B->A directions.
// Lowe's ratio test rejects ambiguous nearest neighbours; mutual cross-check rejects one-way
// matches; scale and duplicate checks stop incompatible scales or orientation variants from
// producing multiple matches for the same physical point. The accepted list is quality-sorted
// before it is passed to the geometric estimator.

#include "stitch/matching.hpp"
#include "stitch/config.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <unordered_set>
#include <vector>


// MODULE OVERVIEW: Descriptor matching module: applies nearest-neighbour distance, Lowe ratio, scale compatibility, and optional mutual consistency checks. The output retains stable feature identities for diagnostics.
namespace stitch {
namespace {

// Computes squared Euclidean descriptor distance; the square root is unnecessary for ranking neighbors.
float l2DistanceSquared(const GradientDescriptor& a, const GradientDescriptor& b,
                        float abandon_after, bool& abandoned) {
    double sum = 0.0;
    for (std::size_t i = 0; i < a.values.size(); ++i) {
        const double difference = static_cast<double>(a.values[i]) - b.values[i];
        sum += difference * difference;
        if (sum > abandon_after) {
            abandoned = true;
            return static_cast<float>(sum);
        }
    }
    abandoned = false;
    return static_cast<float>(sum);
}

struct NearestTwo {
    int best_index = -1;
    std::int64_t best_identity = -1;
    float best_squared = std::numeric_limits<float>::infinity();
    std::int64_t second_identity = -1;
    float second_squared = std::numeric_limits<float>::infinity();
};

// Identifies orientation variants that originate from the same physical keypoint.
std::int64_t physicalKeypointIdentity(const Feature& feature, std::size_t feature_index) {
    return feature.keypoint_id >= 0
        ? static_cast<std::int64_t>(feature.keypoint_id)
        : -static_cast<std::int64_t>(feature_index) - 2;
}

void updateNearestTwo(NearestTwo& nearest, int index, std::int64_t identity,
                      float distance_squared) {
    if (identity == nearest.best_identity) {
        if (distance_squared < nearest.best_squared) {
            nearest.best_squared = distance_squared;
            nearest.best_index = index;
        }
        return;
    }
    if (identity == nearest.second_identity) {
        if (distance_squared < nearest.second_squared) nearest.second_squared = distance_squared;
        return;
    }
    if (distance_squared < nearest.best_squared) {
        nearest.second_squared = nearest.best_squared;
        nearest.second_identity = nearest.best_identity;
        nearest.best_squared = distance_squared;
        nearest.best_index = index;
        nearest.best_identity = identity;
    } else if (distance_squared < nearest.second_squared) {
        nearest.second_squared = distance_squared;
        nearest.second_identity = identity;
    }
}

} // End anonymous namespace

// Performs nearest-neighbor matching in both directions, then applies ratio, scale, mutual, and duplicate filters.
// For each descriptor, find its nearest and second-nearest candidates. Apply the ratio
// test in both A->B and B->A directions, retain mutual matches, and reject duplicate
// physical keypoints. Returned indices still address the original input feature arrays.
std::vector<Match> matchGradient128(const std::vector<Feature>& a,
                                    const std::vector<Feature>& b,
                                    MatchingDiagnostics* diagnostics,
                                    MatchingStageDiagnostics* stage_diagnostics) {
    MatchingDiagnostics local;
    MatchingDiagnostics& stats = diagnostics ? *diagnostics : local;
    stats = {};
    if (stage_diagnostics) *stage_diagnostics = {};
    if (a.empty() || b.size() < 2 || a.size() < 2) return {};

    const float max_distance_squared = Config::max_descriptor_distance *
                                       Config::max_descriptor_distance;
    const float ratio_squared = Config::ratio_threshold * Config::ratio_threshold;
    std::vector<NearestTwo> forward(a.size());
    std::vector<NearestTwo> reverse(b.size());

    for (std::size_t i = 0; i < a.size(); ++i) {
        const float scale_a = std::max(1e-6f, a[i].keypoint.scale);
        for (std::size_t j = 0; j < b.size(); ++j) {
            ++stats.possible_pairs;
            const float scale_b = std::max(1e-6f, b[j].keypoint.scale);
            const float scale_ratio = std::max(scale_a, scale_b) / std::min(scale_a, scale_b);
            if (scale_ratio > Config::max_match_scale_ratio) {
                ++stats.scale_rejected_pairs;
                continue;
            }

            const float forward_cutoff = std::min(max_distance_squared,
                                                   forward[i].second_squared);
            const float reverse_cutoff = std::min(max_distance_squared,
                                                   reverse[j].second_squared);
            const float safe_cutoff = std::max(forward_cutoff, reverse_cutoff);
            bool abandoned = false;
            const float distance_squared = l2DistanceSquared(
                a[i].descriptor, b[j].descriptor, safe_cutoff, abandoned);
            if (abandoned) {
                ++stats.early_abandoned_pairs;
                continue;
            }
            ++stats.descriptor_evaluations;
            if (distance_squared > max_distance_squared) continue;

            updateNearestTwo(forward[i], static_cast<int>(j),
                             physicalKeypointIdentity(b[j], j), distance_squared);
            updateNearestTwo(reverse[j], static_cast<int>(i),
                             physicalKeypointIdentity(a[i], i), distance_squared);
        }
    }

    std::vector<std::uint8_t> forward_ratio_pass(a.size(), 0);
    std::vector<std::uint8_t> reverse_ratio_pass(b.size(), 0);
    for (std::size_t i = 0; i < forward.size(); ++i) {
        const auto& nearest = forward[i];
        if (nearest.best_index < 0) continue;
        const float second = std::isfinite(nearest.second_squared)
            ? nearest.second_squared : max_distance_squared;
        const float ratio = std::sqrt(std::max(0.0f, nearest.best_squared) /
                                      std::max(1e-12f, second));
        const Match best_match{static_cast<int>(i), nearest.best_index,
                               std::sqrt(std::max(0.0f, nearest.best_squared)), ratio};
        if (stage_diagnostics)
            stage_diagnostics->descriptor_best_candidates.push_back(best_match);
        // (d1 / d2) < ratio is evaluated in squared form to avoid sqrt: d1^2 < ratio^2*d2^2.
        if (nearest.best_squared < ratio_squared * second) {
            forward_ratio_pass[i] = 1;
            ++stats.ratio_pass;
            if (stage_diagnostics)
                stage_diagnostics->forward_ratio_candidates.push_back(best_match);
        }
    }
    for (std::size_t j = 0; j < reverse.size(); ++j) {
        const auto& nearest = reverse[j];
        if (nearest.best_index < 0) continue;
        const float second = std::isfinite(nearest.second_squared)
            ? nearest.second_squared : max_distance_squared;
        if (nearest.best_squared < ratio_squared * second) {
            reverse_ratio_pass[j] = 1;
            ++stats.reverse_ratio_pass;
            if (stage_diagnostics) {
                const float ratio = std::sqrt(std::max(0.0f, nearest.best_squared) /
                                              std::max(1e-12f, second));
                stage_diagnostics->reverse_ratio_candidates.push_back({
                    nearest.best_index, static_cast<int>(j),
                    std::sqrt(std::max(0.0f, nearest.best_squared)), ratio});
            }
        }
    }

    std::vector<Match> descriptor_matches;
    descriptor_matches.reserve(std::min(a.size(), b.size()));
    for (std::size_t i = 0; i < forward.size(); ++i) {
        if (!forward_ratio_pass[i]) continue;
        const auto& nearest = forward[i];
        const std::size_t j = static_cast<std::size_t>(nearest.best_index);
        if (Config::mutual_cross_check) {
            if (reverse[j].best_index != static_cast<int>(i) || !reverse_ratio_pass[j]) continue;
        }
        ++stats.mutual_pass;
        const float second = std::isfinite(nearest.second_squared)
            ? nearest.second_squared : max_distance_squared;
        const float ratio = std::sqrt(std::max(0.0f, nearest.best_squared) /
                                      std::max(1e-12f, second));
        const Match accepted{static_cast<int>(i), nearest.best_index,
                             std::sqrt(std::max(0.0f, nearest.best_squared)), ratio};
        descriptor_matches.push_back(accepted);
        if (stage_diagnostics)
            stage_diagnostics->mutual_candidates.push_back(accepted);
    }
    std::sort(descriptor_matches.begin(), descriptor_matches.end(), [](const Match& lhs, const Match& rhs) {
        if (lhs.ratio != rhs.ratio) return lhs.ratio < rhs.ratio;
        if (lhs.distance != rhs.distance) return lhs.distance < rhs.distance;
        if (lhs.index_a != rhs.index_a) return lhs.index_a < rhs.index_a;
        return lhs.index_b < rhs.index_b;
    });

    std::unordered_set<std::int64_t> used_a;
    std::unordered_set<std::int64_t> used_b;
    used_a.reserve(descriptor_matches.size() * 2 + 1);
    used_b.reserve(descriptor_matches.size() * 2 + 1);
    std::vector<Match> result;
    result.reserve(descriptor_matches.size());
    for (const Match& match : descriptor_matches) {
        const std::size_t ia = static_cast<std::size_t>(match.index_a);
        const std::size_t ib = static_cast<std::size_t>(match.index_b);
        const auto id_a = physicalKeypointIdentity(a[ia], ia);
        const auto id_b = physicalKeypointIdentity(b[ib], ib);
        if (used_a.count(id_a) || used_b.count(id_b)) {
            ++stats.physical_duplicate_rejected;
            continue;
        }
        used_a.insert(id_a);
        used_b.insert(id_b);
        result.push_back(match);
    }
    return result;
}

} // End namespace stitch
