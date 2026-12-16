// Stage 4 V1 API: all-pairs descriptor distances and bidirectional nearest-two.
// The descriptor matrices stay on the GPU. Only nearest-two metadata returns to
// the CPU for V0-compatible ratio, mutual, ordering, and duplicate policies.
#pragma once

#include "stitch_cuda/cuda_buffer.cuh"
#include "stitch_cuda/cuda_stream.cuh"
#include "stitch_cuda/v1/stage3_description.cuh"
#include "stitch_cuda/v1/stage4_matching_policy.hpp"

namespace stitch_cuda::v1 {

// Compute squared-L2 distances for every descriptor pair, then run nearest-two
// independently in A->B and B->A directions. This function is Stage 4's CUDA
// execution entry point; it does not recompute distances on the CPU.
Stage4MatchingResultV1 runStage4MatchingV1(
    const DescribedDeviceFeaturesV1& features_a,
    const DescribedDeviceFeaturesV1& features_b,
    CudaStream& stream);

} // namespace stitch_cuda::v1
