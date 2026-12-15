// Public API for the sequential CPU Homography-only panorama pipeline.
#pragma once

#include "stitch/types.hpp"

namespace stitch {

PipelineResult runPipeline(const Image& image_a,
                           const Image& image_b,
                           int working_dimension = 1920,
                           int holdout_offset = 0,
                           const RenderOptions& render_options = RenderOptions{});

const char* pipelineDescription();

} // namespace stitch
