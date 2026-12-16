// CUDA runtime/device discovery for the CUDA-enabled build.
#include "stitch/cuda_backend.hpp"
#include "stitch_cuda/cuda_check.cuh"

#include <cuda_runtime.h>

namespace stitch {
namespace {

std::string cudaErrorMessage(cudaError_t error, const char* operation) {
    return std::string(operation) + ": " + cudaGetErrorString(error) +
           " (" + std::to_string(static_cast<int>(error)) + ")";
}

} // namespace

CudaRuntimeInfo queryCudaRuntimeInfo() {
    CudaRuntimeInfo info;
    info.backend_compiled = true;

    cudaError_t error = cudaGetDeviceCount(&info.device_count);
    if (error != cudaSuccess) {
        info.error_message = cudaErrorMessage(error, "cudaGetDeviceCount failed");
        (void)cudaGetLastError(); // Clear the runtime's per-thread last-error state.
        return info;
    }

    if (info.device_count <= 0) {
        info.error_message = "CUDA Toolkit is present, but no CUDA-capable device was detected.";
        return info;
    }

    // Colab T4 is normally device 0. Use the current device if the runtime has
    // already selected a valid one; otherwise initialize device 0 explicitly.
    int device = 0;
    error = cudaGetDevice(&device);
    if (error != cudaSuccess || device < 0 || device >= info.device_count) {
        (void)cudaGetLastError();
        device = 0;
    }

    error = cudaSetDevice(device);
    if (error != cudaSuccess) {
        info.error_message = cudaErrorMessage(error, "cudaSetDevice failed");
        return info;
    }

    cudaDeviceProp properties{};
    error = cudaGetDeviceProperties(&properties, device);
    if (error != cudaSuccess) {
        info.error_message = cudaErrorMessage(error, "cudaGetDeviceProperties failed");
        return info;
    }

    int runtime_version = 0;
    error = cudaRuntimeGetVersion(&runtime_version);
    if (error != cudaSuccess) {
        info.error_message = cudaErrorMessage(error, "cudaRuntimeGetVersion failed");
        return info;
    }

    int driver_version = 0;
    error = cudaDriverGetVersion(&driver_version);
    if (error != cudaSuccess) {
        info.error_message = cudaErrorMessage(error, "cudaDriverGetVersion failed");
        return info;
    }

    std::size_t free_memory = 0;
    std::size_t total_memory = 0;
    error = cudaMemGetInfo(&free_memory, &total_memory);
    if (error != cudaSuccess) {
        info.error_message = cudaErrorMessage(error, "cudaMemGetInfo failed");
        return info;
    }

    info.device_ordinal = device;
    info.device_name = properties.name;
    info.compute_capability_major = properties.major;
    info.compute_capability_minor = properties.minor;
    info.runtime_version = runtime_version;
    info.driver_version = driver_version;
    info.total_memory_bytes = total_memory;
    info.free_memory_bytes = free_memory;
    info.runtime_available = true;
    return info;
}

} // namespace stitch
