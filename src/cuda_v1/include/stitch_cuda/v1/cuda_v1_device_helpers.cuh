#pragma once

// Small device helpers shared by multiple stages. They are deliberately inline
// so each stage translation unit can compile the helper into its own kernels.
#include <cuda_runtime.h>
#include <cmath>

namespace stitch::cuda_backend::v1_detail {

__device__ __forceinline__ int clampInt(int value, int lower, int upper) {
    return value < lower ? lower : (value > upper ? upper : value);
}

// IEEE-754 constants expressed through CUDA bit-cast intrinsics. These avoid
// depending on optional CUDART_* macro declarations across toolkit versions.
__device__ __forceinline__ float positiveInfinityF() {
    return __int_as_float(0x7f800000);
}
__device__ __forceinline__ float quietNaNF() {
    return __int_as_float(0x7fc00000);
}
__device__ __forceinline__ double positiveInfinityD() {
    return __longlong_as_double(0x7ff0000000000000LL);
}

// Bilinear sampler for normalized grayscale images. Coordinates outside the
// source image return zero, matching the descriptor's boundary convention.
__device__ __forceinline__ float sampleGray(const float* image, int width, int height,
                                             float x, float y) {
    if (x < 0.0f || y < 0.0f || x > width - 1.0f || y > height - 1.0f) return 0.0f;
    const int x0 = static_cast<int>(floorf(x));
    const int y0 = static_cast<int>(floorf(y));
    const int x1 = min(x0 + 1, width - 1);
    const int y1 = min(y0 + 1, height - 1);
    const float dx = x - x0, dy = y - y0;
    const float p00 = image[y0 * width + x0];
    const float p10 = image[y0 * width + x1];
    const float p01 = image[y1 * width + x0];
    const float p11 = image[y1 * width + x1];
    return (1.0f - dy) * ((1.0f - dx) * p00 + dx * p10) +
           dy * ((1.0f - dx) * p01 + dx * p11);
}

// Central-difference gradient sampled at subpixel coordinates.
__device__ __forceinline__ float grayGradX(const float* image, int width, int height,
                                            float x, float y, float step) {
    return (sampleGray(image, width, height, x + step, y) -
            sampleGray(image, width, height, x - step, y)) / (2.0f * step);
}
__device__ __forceinline__ float grayGradY(const float* image, int width, int height,
                                            float x, float y, float step) {
    return (sampleGray(image, width, height, x, y + step) -
            sampleGray(image, width, height, x, y - step)) / (2.0f * step);
}

// OpenCV-style BORDER_REFLECT_101 index mapping used by the blend pyramid.
__device__ __forceinline__ int reflect101Device(int p, int length) {
    if (length <= 1) return 0;
    while (p < 0 || p >= length) {
        if (p < 0) p = -p;
        else p = 2 * length - p - 2;
    }
    return p;
}

} // namespace stitch::cuda_backend::v1_detail
