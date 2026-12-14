// Geometry model-selection API. A spatial hold-out is reserved before fitting candidate models.


#pragma once

#include "stitch/types.hpp"

#include <string>
#include <vector>

namespace stitch {

// Comparable held-out evidence used to score projective and spherical candidates.
struct ModelSelectionEvidence {
    bool consensus_valid = false;
    double support_ratio = 0.0;
    double consensus_rmse_px = 0.0;
    double consensus_p90_px = 0.0;
};

// Final model choice together with scores, support, and a human-readable reason code.
struct GlobalModelSelectionDecision {
    bool use_spherical = false;
    double homography_score = -1.0;
    double spherical_score = -1.0;
    double spherical_score_gain = 0.0; // A positive value means the spherical camera scores better than Homography.
    double required_spherical_gain = 0.0;
    std::string reason = "no_valid_consensus";
};

// Combine normalized residual and support evidence into one conservative model score.
double geometryConsensusScore(const ModelSelectionEvidence& evidence,
                              double consistency_threshold_px);

// Select a global geometry model using held-out evidence, never training residual alone.
GlobalModelSelectionDecision selectGlobalGeometryModel(
    const ModelSelectionEvidence& homography,
    const ModelSelectionEvidence& spherical,
    double consistency_threshold_px,
    double minimum_spherical_gain);

// Spatially stratified training/hold-out split to reduce clustered validation bias.
struct SpatialMatchSplit {
    std::vector<Match> training;
    std::vector<Match> validation;
};

// Splits correspondences spatially so validation points are independent of model fitting.
// holdout_offset changes the deterministic partition; it does not add new image evidence.
// Split matches into model-fit and independent model-selection subsets.
SpatialMatchSplit splitMatchesForModelSelection(
    const std::vector<Match>& matches,
    const std::vector<Feature>& features_a,
    const std::vector<Feature>& features_b,
    int width_a, int height_a, int width_b, int height_b,
    int holdout_offset = 0);

} // End namespace stitch
