// CPU-only implementation of the CUDA runtime query.
// It is linked when STITCH_ENABLE_CUDA=OFF, so the V0 executable has no CUDA
// headers or runtime dependency and can explain why --version 1 is unavailable.
#include "stitch/cuda_backend.hpp"

namespace stitch {

CudaRuntimeInfo queryCudaRuntimeInfo() {
    CudaRuntimeInfo info;
    info.backend_compiled = false;
    info.runtime_available = false;
    info.error_message =
        "CUDA backend was not compiled. Configure with -DSTITCH_ENABLE_CUDA=ON "
        "in an environment with the NVIDIA CUDA Toolkit.";
    return info;
}

} // namespace stitch
