
#include "stitch/parallax_seam.hpp"

#include <cmath>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <vector>

namespace {
void require(bool condition, const char* message) {
    if (!condition) {
        std::cerr << "TEST FAILURE: " << message << '\n';
        std::exit(1);
    }
}
}

int main() {
    using namespace stitch;
    std::vector<ParallaxRiskSample> samples{
        {50.0, 30.0, 8.0},
        {20.0, 15.0, 0.5},
        {std::numeric_limits<double>::quiet_NaN(), 2.0, 20.0}
    };
    const ParallaxRiskMap map = buildParallaxRiskMap(100, 60, samples, 2.0, 10.0, 5.0);
    require(map.width == 100 && map.height == 60, "The risk-map dimensions must match the output image region.");
    require(map.values.size() == 6000, "The risk-map storage size must equal the number of output-region pixels.");
    require(map.sample_count == 2, "Non-finite samples must be ignored.");
    require(map.residual_median_px > 0.0, "The median residual must be computed.");
    const float center = map.values[30 * 100 + 50];
    const float near = map.values[30 * 100 + 55];
    const float far = map.values[30 * 100 + 80];
    require(center > 0.70f, "A high residual must produce a high risk value at the corresponding location.");
    require(center > near, "The risk value must decrease as distance from the residual location increases.");
    require(near > far, "The risk influence must remain localized.");

    require(adaptiveBlendRadius(20, 0.0f) == 20,
            "An aligned region must retain the configured image blending radius");
    require(adaptiveBlendRadius(20, 1.0f) < 20,
            "A high-risk region must narrow the blending band.");
    require(adaptiveBlendRadius(20, 1.0f) >= 3,
            "The image blending radius must respect the configured safety minimum");
    require(adaptiveBlendRadius(7, 1.0f) == 3,
            "A small image must retain a positive and narrow blending radius");

    std::cout << "PASS: parallax-risk map and adaptive image blending radius\n";
    return 0;
}
