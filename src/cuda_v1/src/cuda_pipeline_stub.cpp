// Phase-0 CPU-only stub for the V1 initialization entry point.
// No CUDA runtime calls are made in the default V0 build.
#include "stitch/cuda_backend.hpp"

namespace stitch {

CudaFoundationStatus initializeCudaV1Foundation() {
    CudaFoundationStatus status;
    status.runtime = queryCudaRuntimeInfo();
    status.foundation_ready = false;
    status.message = status.runtime.error_message;
    return status;
}

} // namespace stitch
