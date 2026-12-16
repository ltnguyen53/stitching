// CPU-only stubs for CUDA V1. These preserve a CUDA-header-free executable
// while making it impossible to silently fall back to CPU V0 for --version 1.
#include "stitch/cuda_backend.hpp"

namespace stitch {

CudaFoundationStatus initializeCudaV1Foundation() {
    CudaFoundationStatus status;
    status.runtime = queryCudaRuntimeInfo();
    status.foundation_ready = false;
    status.message = status.runtime.error_message;
    return status;
}

PipelineResult runCudaV1Pipeline(
    const Image&, const Image&, int, int, const RenderOptions&, const std::string&) {
    PipelineResult result;
    result.success = false;
    result.failure_reason =
        "CUDA V1 was requested, but this executable was built with STITCH_ENABLE_CUDA=OFF. "
        "Reconfigure with -DSTITCH_ENABLE_CUDA=ON in an environment with the NVIDIA CUDA Toolkit.";
    result.stats.quality.status = "FAIL";
    result.stats.quality.failures.push_back(result.failure_reason);
    return result;
}

} // namespace stitch
