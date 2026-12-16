// CUDA V1 foundation entry point.
// Phase 0 intentionally initializes and reports the CUDA runtime only. The six
// stage pipelines and their kernels are added in later implementation phases.
#include "stitch/cuda_backend.hpp"

namespace stitch {

CudaFoundationStatus initializeCudaV1Foundation() {
    CudaFoundationStatus status;
    status.runtime = queryCudaRuntimeInfo();
    status.foundation_ready = status.runtime.backend_compiled &&
                             status.runtime.runtime_available;

    if (!status.runtime.backend_compiled) {
        status.message = "CUDA backend was not compiled.";
    } else if (!status.runtime.runtime_available) {
        status.message = status.runtime.error_message;
    } else {
        status.message =
            "CUDA runtime and device initialized. V1 panorama kernels are not "
            "implemented in Phase 0.";
    }
    return status;
}

} // namespace stitch
