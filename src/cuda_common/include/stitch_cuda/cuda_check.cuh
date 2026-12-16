// Centralized CUDA error handling for host-side CUDA code.
// Kernel launch errors and asynchronous execution errors are different: call
// STITCH_CUDA_CHECK_LAUNCH immediately after a launch, and synchronize/query an
// event at an appropriate pipeline boundary to surface execution failures.
#pragma once

#include <cuda_runtime.h>

#include <sstream>
#include <stdexcept>
#include <string>

namespace stitch_cuda {

inline void checkCuda(cudaError_t result,
                      const char* expression,
                      const char* file,
                      int line) {
    if (result == cudaSuccess) {
        return;
    }

    std::ostringstream message;
    message << "CUDA error: " << cudaGetErrorString(result)
            << " (" << static_cast<int>(result) << ")"
            << " while evaluating " << expression
            << " at " << file << ':' << line;
    throw std::runtime_error(message.str());
}

inline void checkKernelLaunch(const char* kernel_name,
                              const char* file,
                              int line) {
    const cudaError_t result = cudaPeekAtLastError();
    if (result == cudaSuccess) {
        return;
    }

    std::ostringstream message;
    message << "CUDA kernel launch failed for " << kernel_name
            << ": " << cudaGetErrorString(result)
            << " (" << static_cast<int>(result) << ")"
            << " at " << file << ':' << line;
    throw std::runtime_error(message.str());
}

} // namespace stitch_cuda

#define STITCH_CUDA_CHECK(expression) \
    ::stitch_cuda::checkCuda((expression), #expression, __FILE__, __LINE__)

#define STITCH_CUDA_CHECK_LAUNCH(kernel_name) \
    ::stitch_cuda::checkKernelLaunch((kernel_name), __FILE__, __LINE__)
