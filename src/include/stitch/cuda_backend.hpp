// Public, CUDA-header-free interface used by the command-line version dispatcher.
// Keeping this header independent of cuda_runtime.h lets the CPU-only build use
// the same executable and report clearly when CUDA was not enabled at configure time.
#pragma once

#include <cstddef>
#include <string>

namespace stitch {

struct CudaRuntimeInfo {
    bool backend_compiled = false;
    bool runtime_available = false;
    int device_count = 0;
    int device_ordinal = -1;
    std::string device_name;
    int compute_capability_major = 0;
    int compute_capability_minor = 0;
    int runtime_version = 0;
    int driver_version = 0;
    std::size_t total_memory_bytes = 0;
    std::size_t free_memory_bytes = 0;
    std::string error_message;
};

struct CudaFoundationStatus {
    CudaRuntimeInfo runtime;
    // This flag means that the CUDA runtime and a CUDA device can be initialized.
    // It does NOT mean that the panorama kernels or the V1 pipeline are complete.
    bool foundation_ready = false;
    std::string message;
};

// Query the CUDA runtime/device. The CPU-only implementation reports that the
// CUDA backend was not compiled; the CUDA implementation performs real queries.
CudaRuntimeInfo queryCudaRuntimeInfo();

// Phase-0 entry point used by `--version 1`. Later phases will extend the V1
// pipeline behind this stable interface without changing the CPU V0 pipeline.
CudaFoundationStatus initializeCudaV1Foundation();

} // namespace stitch
