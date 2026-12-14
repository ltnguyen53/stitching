// Pipeline API: run the six sequential stitching stages and return panorama plus diagnostics.


#pragma once

#include "stitch/types.hpp"

namespace stitch {

// Runs the complete six-stage pipeline. image_a is the reference; image_b is transformed into A.
// working_dimension controls the maximum working-image dimension; holdout_offset selects the split.
PipelineResult runPipeline(const Image& image_a,
                           const Image& image_b,
                           int working_dimension = 1920,
                           int holdout_offset = 0);

// Return a stable short description for CLI/report metadata.
const char* pipelineDescription();

} // End namespace stitch
