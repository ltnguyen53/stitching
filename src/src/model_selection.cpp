// Model selection deliberately separates estimation from evaluation. A deterministic 4x4
// spatial split reserves a subset of descriptor matches; only the training subset reaches
// Homography RANSAC. The untouched subset is used to compare Global Homography and the
// spherical-camera projection. This reduces (but does not eliminate) optimistic fit bias.
// Lower geometryConsensusScore is better: it penalizes low support most strongly, then RMSE,
// then P90. A spherical candidate must improve the score by a configured minimum margin.

#include "stitch/model_selection.hpp"
#include "stitch/config.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <unordered_set>


// MODULE OVERVIEW: Global geometry selection module: partitions correspondences spatially, scores candidate models on held-out evidence, and applies conservative selection rules.
namespace stitch {
namespace {

// Creates a stable key for one directed feature match, including its source/destination indices.
std::uint64_t matchKey(const Match& match) {
    const auto a = static_cast<std::uint32_t>(match.index_a);
    const auto b = static_cast<std::uint32_t>(match.index_b);
    return (static_cast<std::uint64_t>(a) * 73856093ULL) ^
           (static_cast<std::uint64_t>(b) * 19349663ULL);
}

// Creates an order-independent key for a match pair used to avoid duplicate correspondences.
std::uint64_t pairKey(const Match& match) {
    return (static_cast<std::uint64_t>(static_cast<std::uint32_t>(match.index_a)) << 32) |
           static_cast<std::uint32_t>(match.index_b);
}

} // End anonymous namespace

// Produces a lower-is-better score from held-out support and normalized residual statistics.
double geometryConsensusScore(const ModelSelectionEvidence& evidence,
                              double consistency_threshold_px) {
    if (!evidence.consensus_valid || consistency_threshold_px <= 0.0 ||
        !std::isfinite(consistency_threshold_px) ||
        !std::isfinite(evidence.support_ratio) ||
        !std::isfinite(evidence.consensus_rmse_px) ||
        !std::isfinite(evidence.consensus_p90_px)) {
        return -1.0;
    }
    const double support = std::clamp(evidence.support_ratio, 0.0, 1.0);
    const double rmse_term = std::clamp(
        evidence.consensus_rmse_px / consistency_threshold_px, 0.0, 1.0);
    const double p90_term = std::clamp(
        evidence.consensus_p90_px / consistency_threshold_px, 0.0, 1.0);
    // Lower is better. Support carries 60% of the score; normalized RMSE and P90
    // carry 25% and 15%. Each error term is capped at 1 so one extreme value cannot
    // numerically dominate every other term.
    return 0.60 * (1.0 - support) + 0.25 * rmse_term + 0.15 * p90_term;
}

// Selects spherical projection only when both candidates are valid and its score gain clears the margin.
GlobalModelSelectionDecision selectGlobalGeometryModel(
    const ModelSelectionEvidence& homography,
    const ModelSelectionEvidence& spherical,
    double consistency_threshold_px,
    double minimum_spherical_gain) {
    GlobalModelSelectionDecision decision;
    decision.required_spherical_gain = std::max(0.0, minimum_spherical_gain);
    decision.homography_score = geometryConsensusScore(homography, consistency_threshold_px);
    decision.spherical_score = geometryConsensusScore(spherical, consistency_threshold_px);
    const bool h_valid = decision.homography_score >= 0.0;
    const bool s_valid = decision.spherical_score >= 0.0;

    if (h_valid && !s_valid) {
        decision.use_spherical = false;
        decision.reason = "homography_only_valid_consensus";
    } else if (!h_valid && s_valid) {
        decision.use_spherical = true;
        decision.reason = "spherical_only_valid_consensus";
    } else if (h_valid && s_valid) {
        decision.spherical_score_gain =
            decision.homography_score - decision.spherical_score;
        if (decision.spherical_score_gain >= decision.required_spherical_gain) {
            decision.use_spherical = true;
            decision.reason = "spherical_exceeds_minimum_score_gain";
        } else {
            decision.use_spherical = false;
            decision.reason = "homography_preferred_spherical_gain_below_margin";
        }
    } else {
        decision.use_spherical = false;
        decision.reason = "no_valid_consensus_homography_fallback";
    }
    return decision;
}

// Creates a deterministic spatial hold-out. Validation matches are never passed to RANSAC fitting.
// Reserves deterministic spatial cells for hold-out before any global model is fitted.
SpatialMatchSplit splitMatchesForModelSelection(
    const std::vector<Match>& matches,
    const std::vector<Feature>& features_a,
    const std::vector<Feature>& features_b,
    int width_a, int height_a, int width_b, int height_b,
    int holdout_offset) {
    SpatialMatchSplit split;
    if (matches.size() < 20) {
        split.training = matches;
        return split;
    }

    constexpr int grid_cols = 4;
    constexpr int grid_rows = 4;
    std::array<std::vector<Match>, grid_cols * grid_rows> cells;
    for (const Match& match : matches) {
        if (match.index_a < 0 || match.index_b < 0 ||
            match.index_a >= static_cast<int>(features_a.size()) ||
            match.index_b >= static_cast<int>(features_b.size())) continue;
        const Keypoint& a = features_a[static_cast<std::size_t>(match.index_a)].keypoint;
        const Keypoint& b = features_b[static_cast<std::size_t>(match.index_b)].keypoint;
        const double nx = 0.5 * (a.x / std::max(1, width_a) + b.x / std::max(1, width_b));
        const double ny = 0.5 * (a.y / std::max(1, height_a) + b.y / std::max(1, height_b));
        const int gx = std::clamp(static_cast<int>(nx * grid_cols), 0, grid_cols - 1);
        const int gy = std::clamp(static_cast<int>(ny * grid_rows), 0, grid_rows - 1);
        cells[static_cast<std::size_t>(gy * grid_cols + gx)].push_back(match);
    }

    std::size_t valid_count = 0;
    for (auto& cell : cells) {
        valid_count += cell.size();
        std::sort(cell.begin(), cell.end(), [](const Match& lhs, const Match& rhs) {
            return matchKey(lhs) < matchKey(rhs);
        });
    }
    if (valid_count < 20) {
        split.training = matches;
        return split;
    }

    const std::size_t requested_holdout = std::max<std::size_t>(
        valid_count >= 60 ? Config::model_selection_min_holdout_matches : 4,
        static_cast<std::size_t>(std::lround(
            valid_count * Config::model_selection_holdout_fraction)));
    const std::size_t target = std::min(valid_count - 12, requested_holdout);

    std::array<std::size_t, grid_cols * grid_rows> cursors{};
    std::array<std::size_t, grid_cols * grid_rows> starts{};
    const std::size_t normalized_offset = static_cast<std::size_t>(
        (holdout_offset % static_cast<int>(cells.size()) + static_cast<int>(cells.size())) %
        static_cast<int>(cells.size()));
    for (std::size_t cell_index = 0; cell_index < cells.size(); ++cell_index) {
        const std::size_t size = cells[cell_index].size();
        if (size == 0) continue;
        const std::size_t shift = normalized_offset % size;
        starts[cell_index] = (size - 1 + size - shift) % size;
    }
    std::size_t selected = 0;
    while (selected < target) {
        bool progressed = false;
        for (std::size_t step = 0; step < cells.size() && selected < target; ++step) {
            const std::size_t cell_index = (normalized_offset + step) % cells.size();
            auto& cell = cells[cell_index];
            if (cursors[cell_index] >= cell.size()) continue;
            const std::size_t pick = (starts[cell_index] + cell.size() -
                                      (cursors[cell_index]++ % cell.size())) % cell.size();
            split.validation.push_back(cell[pick]);
            ++selected;
            progressed = true;
        }
        if (!progressed) break;
    }

    std::unordered_set<std::uint64_t> held_out;
    held_out.reserve(split.validation.size() * 2 + 1);
    for (const Match& match : split.validation) held_out.insert(pairKey(match));
    for (const Match& match : matches) {
        if (match.index_a < 0 || match.index_b < 0 ||
            match.index_a >= static_cast<int>(features_a.size()) ||
            match.index_b >= static_cast<int>(features_b.size())) continue;
        if (held_out.find(pairKey(match)) == held_out.end()) split.training.push_back(match);
    }

    if (split.training.size() < 12 || split.validation.size() < 4) {
        split.training = matches;
        split.validation.clear();
    }
    return split;
}

} // End namespace stitch
