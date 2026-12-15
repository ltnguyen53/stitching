// Quality API for independent Homography validation and panorama creation.
#pragma once

#include "stitch/types.hpp"

namespace stitch {

QualityDiagnostics evaluatePanoramaQuality(
    const HomographyValidationSummary& validation,
    int input_width_a, int input_height_a,
    int input_width_b, int input_height_b,
    bool output_created);

} // namespace stitch
