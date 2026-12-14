#include "camera_calibration.hpp"

#include <cmath>
#include <iostream>

int main() {
    stitch::Mat3 identity;
    const auto prior = stitch::detail::estimateHomographyFocalPrior(
        identity, 640, 480, 640, 480);
    if (!prior.valid || !std::isfinite(prior.focal_px) || prior.focal_px <= 0.0 ||
        !std::isfinite(prior.constraint_error) || prior.constraint_error >= 2.0) {
        std::cerr << "Identity homography should yield a valid focal-length prior\n";
        return 1;
    }
    return 0;
}
