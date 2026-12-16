// CUDA V1 initialization entry point.
// Phase 1.1 has added the three Stage 1 preprocessing kernels. The complete
// six-stage panorama pipeline is still incomplete, so the CLI must not claim a
// successful V1 panorama run until all remaining stages are integrated.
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
            "CUDA runtime and device initialized. Stage 1 preprocessing kernels "
            "and Stage 2 multi-scale Harris detection kernels are implemented; "
            "the full six-stage V1 panorama pipeline is not complete yet.";
    }
    return status;
}

} // namespace stitch
