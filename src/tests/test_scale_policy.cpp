
#include "stitch/config.hpp"

#include <cmath>
#include <iostream>
#include <numeric>

int main() {
    using stitch::makeRuntimeScaleConfig;
    const auto small = makeRuntimeScaleConfig(1280, 720);
    const auto medium = makeRuntimeScaleConfig(1920, 1080);
    const auto large = makeRuntimeScaleConfig(3840, 2160);
    const double local_gain_small = stitch::localWarpMinimumGainThresholdPx(1280.0, 1920.0);
    const double local_gain_medium = stitch::localWarpMinimumGainThresholdPx(1920.0, 1920.0);
    const double local_gain_large = stitch::localWarpMinimumGainThresholdPx(3840.0, 1920.0);

    const auto sum = [](const auto& quotas) {
        return std::accumulate(quotas.begin(), quotas.end(), 0);
    };
    if (small.max_features_total != 2951 || medium.max_features_total != 3200 ||
        large.max_features_total != 3676) {
        std::cerr << "The reference feature budget differs from the expected value: "
                  << small.max_features_total << "/" << medium.max_features_total
                  << "/" << large.max_features_total << "\n";
        return 5;
    }
    if (small.blend_max_levels != 4 || medium.blend_max_levels != 5 ||
        large.blend_max_levels != 6) {
        std::cerr << "The number of blend levels for the image size is incorrect\n";
        return 6;
    }
    if (!(small.max_features_total < medium.max_features_total &&
          medium.max_features_total < large.max_features_total)) {
        std::cerr << "The feature budget does not scale consistently with image size\n";
        return 1;
    }
    if (sum(small.octave_feature_quotas) != small.max_features_total ||
        sum(medium.octave_feature_quotas) != medium.max_features_total ||
        sum(large.octave_feature_quotas) != large.max_features_total) {
        std::cerr << "The sum of scale-level quotas does not equal the runtime feature budget\n";
        return 2;
    }
    // pipeline.cpp estimates geometry in native-image coordinates. The actual
    // threshold is scaled from the reference value by native/working dimensions.
    const double tau_small = stitch::scaleReferencePixelThreshold(4.0, 1280.0, 1280.0);
    const double tau_medium = stitch::scaleReferencePixelThreshold(4.0, 1920.0, 1920.0);
    const double tau_large = stitch::scaleReferencePixelThreshold(4.0, 3840.0, 3840.0);
    const double large_at_medium_working =
        stitch::scaleReferencePixelThreshold(4.0, 3840.0, 1920.0);
    if (std::abs(tau_small - 4.0) > 1e-12 ||
        std::abs(tau_medium - 4.0) > 1e-12 ||
        std::abs(tau_large - 4.0) > 1e-12 ||
        std::abs(large_at_medium_working - 8.0) > 1e-12) {
        std::cerr << "The RANSAC threshold does not follow the pipeline's native/working scale formula\\n";
        return 3;
    }
    if (std::abs(local_gain_small - (0.35 * 1280.0 / 1920.0)) > 1e-12 ||
        std::abs(local_gain_medium - 0.35) > 1e-12 ||
        std::abs(local_gain_large - 0.70) > 1e-12) {
        std::cerr << "The minimum local-warp improvement threshold is not normalized by the working dimension\n";
        return 7;
    }
    for (const int dw : {1280, 1920, 2560}) {
        const double expected_huber = 4.0 / dw;
        if (std::abs(stitch::cameraHuberDeltaNormalized(dw) - expected_huber) > 1e-12) {
            std::cerr << "the spherical-camera Huber delta is not scaled by working dimension D_w=" << dw << "\n";
            return 8;
        }
        const auto seam = stitch::makeSeamParallaxThresholds(3840.0, dw);
        if (std::abs(seam.soft_px / 3840.0 - 1.5 / dw) > 1e-12 ||
            std::abs(seam.hard_px / 3840.0 - 8.0 / dw) > 1e-12 ||
            std::abs(seam.sigma_px / 3840.0 - std::clamp(12.0 / dw, 6.0 / 3840.0, 48.0 / 3840.0)) > 1e-12) {
            std::cerr << "The seam threshold does not scale with working dimension D_w=" << dw << "\n";
            return 9;
        }
    }
    if (!(small.preprocess_sigma_px < medium.preprocess_sigma_px &&
          medium.preprocess_sigma_px < large.preprocess_sigma_px &&
          small.blend_radius_px < medium.blend_radius_px &&
          medium.blend_radius_px < large.blend_radius_px)) {
        std::cerr << "Pixel-based parameters do not adapt to image size\n";
        return 4;
    }
    std::cout << "PASS: feature budget=" << small.max_features_total << "/"
              << medium.max_features_total << "/" << large.max_features_total
              << ", RANSAC threshold=" << tau_medium
              << ", blending radius=" << small.blend_radius_px << "/"
              << medium.blend_radius_px << "/" << large.blend_radius_px << " px"
              << ", minimum local-warp improvement=" << local_gain_small << "/"
              << local_gain_medium << "/" << local_gain_large << " px\n";
    return 0;
}
