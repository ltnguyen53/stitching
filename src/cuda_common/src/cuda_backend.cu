#include "stitch_cuda/cuda_backend.hpp"

#include "stitch_cuda/cuda_buffer.cuh"
#include "stitch_cuda/cuda_check.cuh"
#include "stitch_cuda/cuda_timing.cuh"

#include <cuda_runtime.h>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <sstream>
#include <stdexcept>
#include <vector>

namespace stitch::cuda_backend {
namespace {

__global__ void smokeTransformKernel(const float* input, float* output, int count) {
    const int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index < count) output[index] = input[index] * 2.0f + 1.0f;
}

} // namespace

DeviceInfo queryActiveDevice() {
    int device_count = 0;
    const cudaError_t device_query_status = cudaGetDeviceCount(&device_count);
    if (device_query_status == cudaErrorNoDevice ||
        device_query_status == cudaErrorInsufficientDriver ||
        (device_query_status == cudaSuccess && device_count <= 0)) {
        // Clear the runtime's sticky error state before reporting an unavailable
        // accelerator. A genuine device/runtime failure remains an exception.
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

SmokeTestResult runSmokeTest() {
    SmokeTestResult result;
    result.device = queryActiveDevice();

    constexpr int element_count = 4096;
    constexpr int threads_per_block = 256;
    std::vector<float> host_input(static_cast<std::size_t>(element_count));
    std::vector<float> host_output(static_cast<std::size_t>(element_count), 0.0f);

    for (int i = 0; i < element_count; ++i)
        host_input[static_cast<std::size_t>(i)] = static_cast<float>(i) * 0.25f - 13.0f;

    DeviceBuffer<float> device_input(static_cast<std::size_t>(element_count));
    DeviceBuffer<float> device_output(static_cast<std::size_t>(element_count));
    device_input.copyFromHost(host_input.data(), host_input.size());

    CudaEventTimer timer;
    timer.start();
    const int blocks = (element_count + threads_per_block - 1) / threads_per_block;
    smokeTransformKernel<<<blocks, threads_per_block>>>(
        device_input.data(), device_output.data(), element_count);
    STITCH_CUDA_CHECK_LAST_KERNEL();
    timer.stop();
    result.kernel_time_ms = timer.elapsedMilliseconds();

    device_output.copyToHost(host_output.data(), host_output.size());

    double sum = 0.0;
    for (int i = 0; i < element_count; ++i) {
        const float expected = host_input[static_cast<std::size_t>(i)] * 2.0f + 1.0f;
        const float actual = host_output[static_cast<std::size_t>(i)];
        if (!std::isfinite(actual) || std::fabs(actual - expected) > 1.0e-6f) {
            std::ostringstream message;
            message << "CUDA smoke test mismatch at element " << i
                    << ": expected " << expected << ", received " << actual << '.';
            throw std::runtime_error(message.str());
        }
        sum += static_cast<double>(actual);
    }

    result.passed = true;
    result.elements_checked = static_cast<std::size_t>(element_count);
    result.output_sum = sum;
    result.message = "CUDA runtime, memory transfers, kernel execution and result validation passed.";
    return result;
}

} // namespace stitch::cuda_backend
