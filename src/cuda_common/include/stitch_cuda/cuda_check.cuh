#pragma once

#include <cuda_runtime.h>

#include <sstream>
#include <stdexcept>

namespace stitch::cuda_backend {

inline void checkCuda(cudaError_t status,
                      const char* expression,
                      const char* file,
                      int line) {
    if (status == cudaSuccess) return;

    std::ostringstream message;
    message << "CUDA call failed: " << expression
            << " at " << file << ':' << line
            << " (" << cudaGetErrorName(status) << ": "
            << cudaGetErrorString(status) << ')';
    throw std::runtime_error(message.str());
}

} // namespace stitch::cuda_backend

#define STITCH_CUDA_CHECK(expression) \
    ::stitch::cuda_backend::checkCuda((expression), #expression, __FILE__, __LINE__)

#define STITCH_CUDA_CHECK_LAST_KERNEL() \
    STITCH_CUDA_CHECK(cudaGetLastError())
