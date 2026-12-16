#pragma once

#include <cstddef>
#include <cstdint>
#include <string>

namespace stitch::cuda_backend {

struct DeviceInfo {
    int device_index = 0;
    std::string name;
    int compute_major = 0;
    int compute_minor = 0;
    std::uint64_t total_global_memory_bytes = 0;
    int multiprocessor_count = 0;
    int warp_size = 0;
    int max_threads_per_block = 0;
    int driver_version = 0;
    int runtime_version = 0;
};

struct SmokeTestResult {
    DeviceInfo device;
    bool passed = false;
    std::size_t elements_checked = 0;
    double output_sum = 0.0;
    float kernel_time_ms = 0.0f;
    std::string message;
};

// Throws std::runtime_error when no usable CUDA device is available.
DeviceInfo queryActiveDevice();

// Exercises runtime discovery, allocation, H2D/D2H copies, a kernel launch,
// CUDA-event timing, synchronization and numerical validation.
SmokeTestResult runSmokeTest();

} // namespace stitch::cuda_backend
