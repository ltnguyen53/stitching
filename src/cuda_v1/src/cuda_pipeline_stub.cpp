// CPU-only stubs for CUDA versions 1-3. These preserve a CUDA-header-free
// executable while preventing silent CPU fallback for a CUDA request.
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
    const Image&, const Image&, int, int, const RenderOptions&, const std::string&,
    bool, bool) {
    PipelineResult result;
    result.success = false;
    result.failure_reason =
        "A CUDA version was requested, but this executable was built with STITCH_ENABLE_CUDA=OFF. "
        "Reconfigure with -DSTITCH_ENABLE_CUDA=ON in an environment with the NVIDIA CUDA Toolkit.";
    result.stats.quality.status = "FAIL";
    result.stats.quality.failures.push_back(result.failure_reason);
    return result;
}

} // namespace stitch
