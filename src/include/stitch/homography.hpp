// Homography API: robust B-to-A model estimation and independent reprojection evaluation.


#pragma once
#include "stitch/types.hpp"
#include <vector>

namespace stitch {

// Result bundle for robust B-to-A homography estimation, including inliers and diagnostics.
struct HomographyResult {
    Mat3 b_to_a;
    std::vector<int> inlier_match_indices;
    double rmse = 0.0;
};

// Evaluate a fitted homography on correspondences excluded from model fitting.
HomographyValidationSummary evaluateHomographyHoldout(
    const Mat3& b_to_a,
    const std::vector<PointCorrespondence>& points,
    double reprojection_threshold_px);

// Estimates a B-to-A Homography from matched feature indices using robust sampling.
// RANSAC fits only the matches passed by the caller; reserve validation matches before
// calling. The threshold uses the same pixel coordinate system as keypoint.x/y. On success,
// result contains the matrix, indices into the supplied matches vector, and inlier RMSE.
// The reprojection threshold is in the same pixel coordinate system as the keypoint positions.
bool estimateHomographyRansac(const std::vector<Feature>& features_a,
                              const std::vector<Feature>& features_b,
                              const std::vector<Match>& matches,
                              HomographyResult& result,
                              double reprojection_threshold_px = -1.0);

} // End namespace stitch
