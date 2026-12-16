#include "stitch_cuda/cuda_backend.hpp"

#include "stitch_cuda/cuda_check.cuh"

#include <cuda_runtime.h>

#include <cstdint>
#include <stdexcept>

namespace stitch::cuda_backend {

// Query the active GPU before the real V1 panorama pipeline starts. This is
// runtime metadata, not a separate CUDA smoke-test program or benchmark.
DeviceInfo queryActiveDevice() {
    int device_count = 0;
    const cudaError_t device_query_status = cudaGetDeviceCount(&device_count);
    if (device_query_status == cudaErrorNoDevice ||
        device_query_status == cudaErrorInsufficientDriver ||
        (device_query_status == cudaSuccess && device_count <= 0)) {
        (void)cudaGetLastError();
        throw std::runtime_error("CUDA runtime is available, but no CUDA-capable GPU was detected.");
    }
    STITCH_CUDA_CHECK(device_query_status);

    int active_device = 0;
    STITCH_CUDA_CHECK(cudaGetDevice(&active_device));

    cudaDeviceProp properties{};
    STITCH_CUDA_CHECK(cudaGetDeviceProperties(&properties, active_device));

    DeviceInfo info;
    info.device_index = active_device;
    info.name = properties.name;
    info.compute_major = properties.major;
    info.compute_minor = properties.minor;
    info.total_global_memory_bytes = static_cast<std::uint64_t>(properties.totalGlobalMem);
    info.multiprocessor_count = properties.multiProcessorCount;
    info.warp_size = properties.warpSize;
    info.max_threads_per_block = properties.maxThreadsPerBlock;
    STITCH_CUDA_CHECK(cudaDriverGetVersion(&info.driver_version));
    STITCH_CUDA_CHECK(cudaRuntimeGetVersion(&info.runtime_version));
    return info;
}

} // namespace stitch::cuda_backend
