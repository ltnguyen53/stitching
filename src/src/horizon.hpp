// Internal interface for robust horizon/line-orientation evidence.
#pragma once

#include "stitch/types.hpp"

namespace stitch::detail {

struct LineOrientationEstimate {
    bool reliable = false;
    double angle_deg = 0.0;
    double confidence = 0.0;
    double band_spread_deg = 0.0;
    int edge_count = 0;
};

// Estimates dominant horizontal-line roll from multiple image bands.
LineOrientationEstimate estimateHorizontalLineOrientation(const Image& image);

} // namespace stitch::detail
