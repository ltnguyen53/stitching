
#include "stitch/model_selection.hpp"

#include <cmath>
#include <iostream>

int main() {
    using namespace stitch;
    constexpr double threshold = 4.0;
    constexpr double margin = 0.020;

    const ModelSelectionEvidence homography{true, 0.37, 0.70, 1.10};
    const ModelSelectionEvidence spherical_close{true, 0.39, 0.66, 1.05};
    const auto close = selectGlobalGeometryModel(homography, spherical_close, threshold, margin);
    if (close.use_spherical || close.reason != "homography_preferred_spherical_gain_below_margin") {
        std::cerr << "When the two models are nearly equivalent, prefer the simpler Homography model\n";
        return 1;
    }
    if (!(close.spherical_score_gain > 0.0 && close.spherical_score_gain < margin)) {
        std::cerr << "The near-tie test data must give the spherical camera a positive gain below the required margin\n";
        return 7;
    }
    if (std::abs(close.homography_score - geometryConsensusScore(homography, threshold)) > 1e-12 ||
        std::abs(close.spherical_score_gain - (close.homography_score - close.spherical_score)) > 1e-12) {
        std::cerr << "Model scores and score gains are reported inconsistently\n";
        return 2;
    }

    const ModelSelectionEvidence spherical_clear{true, 0.55, 0.35, 0.65};
    const auto clear = selectGlobalGeometryModel(homography, spherical_clear, threshold, margin);
    if (!clear.use_spherical || clear.reason != "spherical_exceeds_minimum_score_gain" ||
        clear.spherical_score_gain < margin) {
        std::cerr << "Select the spherical camera when its independent-validation score gain exceeds the threshold\n";
        return 3;
    }

    const ModelSelectionEvidence invalid{};
    const auto only_h = selectGlobalGeometryModel(homography, invalid, threshold, margin);
    if (only_h.use_spherical || only_h.reason != "homography_only_valid_consensus") return 4;
    const auto only_s = selectGlobalGeometryModel(invalid, spherical_clear, threshold, margin);
    if (!only_s.use_spherical || only_s.reason != "spherical_only_valid_consensus") return 5;
    const auto none = selectGlobalGeometryModel(invalid, invalid, threshold, margin);
    if (none.use_spherical || none.reason != "no_valid_consensus_homography_fallback") return 6;

    std::cout << "PASS: model scores, improvement margin, single-valid-model case, and no-valid-model case\n";
    return 0;
}
