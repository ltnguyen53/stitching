#include "stitch_cuda/cuda_backend.hpp"

#include <exception>
#include <iostream>
#include <string>

int main() {
    try {
        const stitch::cuda_backend::SmokeTestResult result =
            stitch::cuda_backend::runSmokeTest();
        if (!result.passed) {
            std::cerr << "CUDA backend smoke test did not pass.\n";
            return 1;
        }
        std::cout << "CUDA backend smoke test: PASS ("
                  << result.elements_checked << " values, kernel "
                  << result.kernel_time_ms << " ms).\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "CUDA backend smoke test failed: " << error.what() << '\n';
        if (std::string(error.what()).find("no CUDA-capable GPU") != std::string::npos)
            return 77; // CTest marks the test as skipped when no GPU is attached.
        return 1;
    }
}
