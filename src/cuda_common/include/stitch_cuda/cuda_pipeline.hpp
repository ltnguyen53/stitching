#pragma once

#include "stitch/types.hpp"

namespace stitch::cuda_backend {

// Executes the Basic CUDA panorama pipeline. Image I/O, parameter selection,
// compact host-side bookkeeping and final Quality Gate evaluation remain on CPU.
// Image processing kernels run on the GPU. Independent A/B feature branches use
// separate CUDA streams and join before descriptor matching.
PipelineResult runPipelineCuda(const Image& image_a,
                               const Image& image_b,
                               int working_dimension = 1920,
                               int holdout_offset = 0,
                               const RenderOptions& render_options = RenderOptions{});

} // namespace stitch::cuda_backend
