// Stage 1 V1 API: RGB-to-gray conversion followed by separable Gaussian blur.
// This header is included only by CUDA-enabled code because DeviceImage,
// DeviceGrayImage and CudaStream intentionally wrap CUDA runtime types.
#pragma once

#include "stitch_cuda/cuda_image.cuh"
#include "stitch_cuda/cuda_stream.cuh"
#include "stitch/types.hpp"
#include "stitch/config.hpp"

namespace stitch_cuda::v1 {

// Per-operation GPU timings for Stage 1. Times are measured with CUDA events
// recorded in the same stream as the corresponding copy or kernel.
struct Stage1PreprocessTiming {
    float host_to_device_ms = 0.0f;
    float rgb_to_gray_ms = 0.0f;
    float gaussian_horizontal_ms = 0.0f;
    float gaussian_vertical_ms = 0.0f;
    float total_gpu_ms = 0.0f;
};

// Owns the grayscale output on the GPU. The RGB input, horizontal-pass buffer
// and Gaussian weights are temporary and are released after this function has
// completed the stream work. Later stages can read gray.data() directly.
struct PreprocessedDeviceImage {
    DeviceGrayImage gray;
    Stage1PreprocessTiming timing;
    double sigma_px = 0.0;
    int gaussian_radius = 0;
};

// Runs Stage 1 on an already-resampled working-resolution RGB image.
// The runtime sigma is derived internally with makeRuntimeScaleConfig() from
// this working image's dimensions, exactly as the CPU V0 function does.
//
// The function retains the grayscale result on the GPU and does not copy it
// back to host memory. It synchronizes only the supplied stream before returning
// because its temporary buffers are local owners and must remain alive until the
// final vertical convolution has completed.
PreprocessedDeviceImage runStage1PreprocessingV1(
    const stitch::Image& working_rgb,
    CudaStream& stream);

// Reuses Stage 1's separable convolution kernels with the fixed five-tap
// [1, 4, 6, 4, 1] / 16 filter used by V0's Harris scale-space construction.
// This is deliberately a host wrapper around the existing horizontal and
// vertical kernels; it does not introduce extra CUDA kernels into the V1 plan.
// The returned image is ready for a subsequent operation in the same stream.
// The wrapper synchronizes before returning because its horizontal temporary
// buffer and device weights are local RAII objects.
DeviceGrayImage gaussianBlurFixed5TapV1(
    const DeviceGrayImage& input,
    CudaStream& stream,
    float* elapsed_gpu_ms = nullptr);

} // namespace stitch_cuda::v1
