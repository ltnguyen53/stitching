// Camera-model validation API. Fit and validation correspondences are kept separate so the
// final stability check is evaluated on points not used to fit camera parameters.


#pragma once

#include "stitch/types.hpp"

#include <vector>

namespace stitch {

// Returns whether LM convergence satisfies the configured camera-candidate acceptance policy.
// Accept an optimizer result only when its convergence state satisfies project policy.
// Inputs: LM convergence flag and whether convergence is mandatory. Output: gate decision.
bool cameraLmPassesCandidateGate(bool lm_converged, bool require_convergence = true);

// Fit/hold-out partition for camera optimization; held-out points must not influence fitting.
struct CameraCorrespondenceSplit {
    std::vector<PointCorrespondence> fit;
    std::vector<PointCorrespondence> validation;
};

// Partitions camera correspondences into fit and independent validation subsets.
// Inputs: paired coordinates and image dimensions. Output: deterministic fit/validation vectors.
// Deterministically partitions camera correspondences into fitting and validation subsets.
CameraCorrespondenceSplit splitCameraCorrespondences(
    const std::vector<PointCorrespondence>& points,
    int width_a, int height_a, int width_b, int height_b,
    double validation_fraction = 0.20,
    std::size_t minimum_validation_points = 12,
    std::size_t minimum_fit_points = 20);

} // End namespace stitch
