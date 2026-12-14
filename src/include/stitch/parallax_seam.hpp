// Parallax/seam API: convert correspondence residuals into a spatial seam-risk map.


#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

namespace stitch {

// Local displacement/error observation used to estimate seam parallax risk.
struct ParallaxRiskSample {
    double x = 0.0;          // Coordinates on the panorama canvas.
    double y = 0.0;
    double residual_px = 0.0; // Residual after spherical-camera projection for an inlier correspondence.
};

// Per-pixel or grid-based risk field consumed by adaptive seam and blending logic.
struct ParallaxRiskMap {
    int width = 0;
    int height = 0;
    std::vector<float> values; // Values are in [0, 1]; larger values indicate higher seam risk.
    std::size_t sample_count = 0;
    double residual_median_px = 0.0;
    double residual_p90_px = 0.0;
};

// Converts geometric residual samples into a smoothed [0,1] seam-risk image.
// Build a spatial parallax-risk map from validated correspondence residuals.
ParallaxRiskMap buildParallaxRiskMap(int width, int height,
                                     const std::vector<ParallaxRiskSample>& samples,
                                     double soft_threshold_px,
                                     double hard_threshold_px,
                                     double gaussian_sigma_px);

// Shrinks the blend radius in high-parallax regions while respecting the minimum radius.
// Reduce or enlarge the local blend radius according to estimated parallax risk.
int adaptiveBlendRadius(int base_radius_px, float local_risk,
                        double reduction_fraction = 0.65,
                        int minimum_radius_px = 3);

} // End namespace stitch
