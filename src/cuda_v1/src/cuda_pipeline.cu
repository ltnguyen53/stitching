// CUDA V1 initialization entry point.
// Stage-level kernel implementations are present for all six stages:
// Preprocessing, Harris, Description, Matching, Homography, and Warp/Blend.
// The stage APIs are not yet composed into one end-to-end V1 pipeline, so the
// CLI must not claim a successful CUDA panorama run until that integration and
// its Colab Tesla T4 verification are complete.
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
            "CUDA runtime and device initialized. Stage-level CUDA APIs and kernels "
            "for all six stages are implemented, including Stage 6 warp, exposure, "
            "seam finding and seam-local multi-band blending. The end-to-end V1 "
            "orchestration across Stages 1-6 and its CUDA runtime verification are "
            "still pending; no CUDA panorama is claimed by this status check.";
    }
    return status;
}

} // namespace stitch
