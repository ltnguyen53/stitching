#include "stitch/config.hpp"

#include <cmath>
#include <iostream>
#include <numeric>

int main() {
    using stitch::makeRuntimeScaleConfig;
    const auto small = makeRuntimeScaleConfig(1280, 720);
    const auto medium = makeRuntimeScaleConfig(1920, 1080);
    const auto large = makeRuntimeScaleConfig(3840, 2160);
    const auto sum = [](const auto& quotas) {
        return std::accumulate(quotas.begin(), quotas.end(), 0);
    };

    if (small.max_features_total != 2951 || medium.max_features_total != 3200 ||
        large.max_features_total != 3676) {
        std::cerr << "The runtime feature budget differs from the expected values.\n";
        return 1;
    }
    if (small.blend_max_levels != 4 || medium.blend_max_levels != 5 ||
        large.blend_max_levels != 6) {
        std::cerr << "The multi-band pyramid depth does not scale as expected.\n";
        return 2;
    }
    if (sum(small.octave_feature_quotas) != small.max_features_total ||
        sum(medium.octave_feature_quotas) != medium.max_features_total ||
        sum(large.octave_feature_quotas) != large.max_features_total) {
        std::cerr << "Scale-level feature quotas do not sum to the runtime feature budget.\n";
        return 3;
    }
    const double threshold_small = stitch::scaleReferencePixelThreshold(4.0, 1280.0, 1280.0);
    const double threshold_medium = stitch::scaleReferencePixelThreshold(4.0, 1920.0, 1920.0);
    const double threshold_large = stitch::scaleReferencePixelThreshold(4.0, 3840.0, 3840.0);
    const double threshold_large_at_medium_working =
        stitch::scaleReferencePixelThreshold(4.0, 3840.0, 1920.0);
    if (std::abs(threshold_small - 4.0) > 1e-12 ||
        std::abs(threshold_medium - 4.0) > 1e-12 ||
        std::abs(threshold_large - 4.0) > 1e-12 ||
        std::abs(threshold_large_at_medium_working - 8.0) > 1e-12) {
        std::cerr << "The Homography reprojection threshold does not scale correctly.\n";
        return 4;
    }
    if (!(small.preprocess_sigma_px < medium.preprocess_sigma_px &&
          medium.preprocess_sigma_px < large.preprocess_sigma_px &&
          small.blend_radius_px < medium.blend_radius_px &&
          medium.blend_radius_px < large.blend_radius_px)) {
        std::cerr << "Pixel-dependent preprocessing and blending parameters do not adapt to image size.\n";
        return 5;
    }
    std::cout << "PASS: resolution-aware feature budgets, pyramid levels, Homography threshold, "
              << "preprocessing sigma, and blending radius.\n";
    return 0;
}
