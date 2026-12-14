// Internal camera-calibration helpers used by the panorama renderer.
#pragma once

#include "stitch/types.hpp"

#include <limits>

namespace stitch::detail {

struct HomographyFocalPrior {
    bool valid = false;
    double focal_px = 0.0;
    double constraint_error = std::numeric_limits<double>::infinity();
    Mat3 approximate_rotation;
};

// Estimates a focal-length prior from homography rotation constraints.
double homographyRotationConstraintError(const Mat3& homography_b_to_a, double focal_px,
                                        int width_a, int height_a,
                                        int width_b, int height_b,
                                        Mat3* normalized_camera_rotation = nullptr);

HomographyFocalPrior estimateHomographyFocalPrior(const Mat3& homography_b_to_a,
                                                   int width_a, int height_a,
                                                   int width_b, int height_b);

} // namespace stitch::detail
