// ============================================================================
// CUDA V1 - STAGE 1: PREPROCESSING
// ============================================================================
// This file contains the three Basic CUDA kernels used by the V0 preprocessing
// function to convert an interleaved RGB image into a normalized grayscale
// image and then apply a separable Gaussian blur.
//
// V0 reference: src/preprocess.cpp / stitch::toGrayAndBlur()
//
// V1 mapping:
//   1. rgbToGrayKernel       - one CUDA thread computes one output pixel.
//   2. convHorizontalKernel - one CUDA thread computes one blurred pixel in X.
//   3. convVerticalKernel   - one CUDA thread computes one blurred pixel in Y.
//
// Important parity rules copied from V0:
//   - RGB channel order is R, G, B (interleaved in memory).
//   - Luminance coefficients are 0.299f, 0.587f and 0.114f.
//   - Grayscale values are normalized to [0, 1] by division by 255.0f.
//   - Sigma is supplied by the same RuntimeScaleConfig as V0.
//   - Radius is clamp(ceil(3 * sigma), 1, 5).
//   - Gaussian weights are calculated on the host in double precision, summed
//     in double precision, then stored as float, matching V0's construction.
//   - Convolution accumulators are float and border coordinates are clamped to
//     the nearest valid pixel (replicate border policy).
//
// No resize kernel is included here. V1 keeps resizeToWorkingDimension() on the
// CPU as agreed; this stage receives the already-resampled working RGB image.
// ============================================================================

#include "stitch_cuda/v1/stage1_preprocess.cuh"

#include "stitch_cuda/cuda_timing.cuh"
#include "stitch_cuda/cuda_check.cuh"

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <stdexcept>
#include <vector>

namespace stitch_cuda::v1 {
namespace {

constexpr int kBlockWidth = 16;
constexpr int kBlockHeight = 16;
constexpr int kMaximumGaussianRadius = 5;
constexpr int kMaximumGaussianTaps = 2 * kMaximumGaussianRadius + 1;

// Clamp a coordinate to the image interval. This is the same replicate-border
// behavior as std::clamp(x + k, 0, width - 1) in the V0 CPU implementation.
__device__ __forceinline__ int clampCoordinate(int coordinate, int limit) {
    return coordinate < 0 ? 0 : (coordinate >= limit ? limit - 1 : coordinate);
}

/*
 * KERNEL 1: rgbToGrayKernel
 *
 * PURPOSE
 * Convert interleaved 8-bit RGB pixels into normalized single-channel
 * luminance values. Harris detection and descriptor construction both consume
 * this grayscale image in later stages.
 *
 * CUDA MAPPING
 * One thread computes exactly one output pixel. The 2-D grid maps thread
 * coordinates directly to image coordinates (x, y).
 *
 * INPUT
 *   rgb       - packed RGB bytes: R0,G0,B0,R1,G1,B1,...
 *   width     - image width in pixels
 *   height    - image height in pixels
 *
 * OUTPUT
 *   gray      - row-major float array with width * height elements
 *
 * MATHEMATICS (identical coefficients and operation order to V0)
 *   Y = (0.299 * R + 0.587 * G + 0.114 * B) / 255
 *
 * BOUNDARY
 * Threads whose x or y coordinate falls outside the image return without
 * accessing memory. No neighborhood sampling occurs in this kernel.
 */
__global__ void rgbToGrayKernel(const unsigned char* __restrict__ rgb,
                                float* __restrict__ gray,
                                int width,
                                int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) {
        return;
    }

    const std::size_t pixel_index =
        static_cast<std::size_t>(y) * static_cast<std::size_t>(width) +
        static_cast<std::size_t>(x);
    const std::size_t rgb_index = pixel_index * 3;

    const unsigned char red = rgb[rgb_index + 0];
    const unsigned char green = rgb[rgb_index + 1];
    const unsigned char blue = rgb[rgb_index + 2];

    // Keep the same float coefficients and arithmetic ordering as V0.
    const float luminance =
        (0.299f * red + 0.587f * green + 0.114f * blue) / 255.0f;
    gray[pixel_index] = luminance;
}

/*
 * KERNEL 2: convHorizontalKernel
 *
 * PURPOSE
 * Apply the first 1-D Gaussian convolution pass along image rows. Separability
 * lets V0 and V1 replace one 2-D convolution with two 1-D passes.
 *
 * CUDA MAPPING
 * One thread computes one output pixel. The thread reads the center pixel and
 * up to radius neighbors on both sides along X, multiplies each sample by its
 * Gaussian weight, and writes one float to the temporary image.
 *
 * INPUT
 *   gray        - normalized grayscale image
 *   weights     - normalized 1-D Gaussian coefficients, ordered from -r to +r
 *   radius      - Gaussian support radius (V0 clamps this to [1, 5])
 *
 * OUTPUT
 *   horizontal  - intermediate image after horizontal filtering
 *
 * BOUNDARY
 * For x + k outside [0, width - 1], the nearest border pixel is reused. This
 * exactly mirrors the clamp-based border handling in V0.
 */
__global__ void convHorizontalKernel(const float* __restrict__ gray,
                                     const float* __restrict__ weights,
                                     float* __restrict__ horizontal,
                                     int width,
                                     int height,
                                     int radius) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) {
        return;
    }

    const std::size_t row_offset =
        static_cast<std::size_t>(y) * static_cast<std::size_t>(width);

    float sum = 0.0f;
    for (int offset = -radius; offset <= radius; ++offset) {
        const int sample_x = clampCoordinate(x + offset, width);
        const std::size_t sample_index =
            row_offset + static_cast<std::size_t>(sample_x);
        const float weight = weights[offset + radius];
        sum += weight * gray[sample_index];
    }

    horizontal[row_offset + static_cast<std::size_t>(x)] = sum;
}

/*
 * KERNEL 3: convVerticalKernel
 *
 * PURPOSE
 * Apply the second 1-D Gaussian convolution pass along image columns. This
 * produces the same separable Gaussian smoothing layout used by V0.
 *
 * CUDA MAPPING
 * One thread computes one final grayscale pixel. It reads the horizontal-pass
 * image at y-radius ... y+radius, accumulates the weighted sum and writes the
 * result to the final grayscale device image.
 *
 * INPUT
 *   horizontal  - output of convHorizontalKernel
 *   weights     - the same normalized Gaussian weights used in the X pass
 *   radius      - same radius as the X pass
 *
 * OUTPUT
 *   blurred     - final normalized grayscale image after Gaussian smoothing
 *
 * BOUNDARY
 * For y + k outside [0, height - 1], the nearest border row is reused, matching
 * V0's std::clamp(y + k, 0, height - 1) implementation.
 */
__global__ void convVerticalKernel(const float* __restrict__ horizontal,
                                   const float* __restrict__ weights,
                                   float* __restrict__ blurred,
                                   int width,
                                   int height,
                                   int radius) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) {
        return;
    }

    float sum = 0.0f;
    for (int offset = -radius; offset <= radius; ++offset) {
        const int sample_y = clampCoordinate(y + offset, height);
        const std::size_t sample_index =
            static_cast<std::size_t>(sample_y) * static_cast<std::size_t>(width) +
            static_cast<std::size_t>(x);
        const float weight = weights[offset + radius];
        sum += weight * horizontal[sample_index];
    }

    const std::size_t output_index =
        static_cast<std::size_t>(y) * static_cast<std::size_t>(width) +
        static_cast<std::size_t>(x);
    blurred[output_index] = sum;
}

// Reproduce V0's Gaussian kernel construction. The exponential and kernel sum
// are evaluated in double precision; each normalized coefficient is stored as
// float before being uploaded to the GPU.
std::vector<float> buildGaussianWeightsV0(double sigma_px, int& radius_out) {
    if (!std::isfinite(sigma_px) || sigma_px <= 0.0) {
        throw std::invalid_argument(
            "Stage 1 requires a finite positive preprocessing sigma.");
    }

    radius_out = std::clamp(
        static_cast<int>(std::ceil(3.0 * sigma_px)), 1, kMaximumGaussianRadius);

    std::vector<float> weights(
        static_cast<std::size_t>(2 * radius_out + 1), 0.0f);
    double kernel_sum = 0.0;

    for (int offset = -radius_out; offset <= radius_out; ++offset) {
        const double offset_double = static_cast<double>(offset);
        const double value = std::exp(
            -(offset_double * offset_double) / (2.0 * sigma_px * sigma_px));
        weights[static_cast<std::size_t>(offset + radius_out)] =
            static_cast<float>(value);
        kernel_sum += value;
    }

    for (float& weight : weights) {
        weight = static_cast<float>(weight / kernel_sum);
    }

    return weights;
}

} // namespace

PreprocessedDeviceImage runStage1PreprocessingV1(
    const stitch::Image& working_rgb,
    CudaStream& stream) {
    if (working_rgb.empty()) {
        throw std::invalid_argument(
            "Stage 1 received an empty or inconsistent RGB working image.");
    }

    // V0 derives preprocessing sigma from the dimensions of this already-resampled
    // working image inside toGrayAndBlur(). Repeat that same policy here rather
    // than accepting an externally supplied sigma that could belong to another size.
    const stitch::RuntimeScaleConfig runtime_config =
        stitch::makeRuntimeScaleConfig(working_rgb.width, working_rgb.height);

    int gaussian_radius = 0;
    const std::vector<float> host_weights = buildGaussianWeightsV0(
        runtime_config.preprocess_sigma_px, gaussian_radius);

    const std::size_t pixel_count =
        static_cast<std::size_t>(working_rgb.width) *
        static_cast<std::size_t>(working_rgb.height);

    // Temporary input and intermediate buffers live until stream synchronization
    // below. The final grayscale output is moved into the returned result.
    DeviceImage device_rgb;
    device_rgb.allocateRgb(working_rgb.width, working_rgb.height);

    DeviceBuffer<float> device_weights(host_weights.size());
    DeviceBuffer<float> horizontal(pixel_count);

    PreprocessedDeviceImage result;
    result.gray.allocate(working_rgb.width, working_rgb.height);
    result.sigma_px = runtime_config.preprocess_sigma_px;
    result.gaussian_radius = gaussian_radius;

    const dim3 block(kBlockWidth, kBlockHeight);
    const dim3 grid(
        (working_rgb.width + kBlockWidth - 1) / kBlockWidth,
        (working_rgb.height + kBlockHeight - 1) / kBlockHeight);

    CudaEventTimer total_timer;
    CudaEventTimer upload_timer;
    CudaEventTimer grayscale_timer;
    CudaEventTimer horizontal_timer;
    CudaEventTimer vertical_timer;

    total_timer.start(stream.get());

    // The source image and host_weights remain alive until the stream completes.
    // A future multi-stream implementation can replace these pageable pointers
    // with pinned staging buffers when transfer overlap is measured to be useful.
    upload_timer.start(stream.get());
    device_rgb.upload(working_rgb.pixels.data(), stream.get());
    device_weights.copyFromHost(
        host_weights.data(), host_weights.size(), stream.get());
    upload_timer.stop(stream.get());

    grayscale_timer.start(stream.get());
    rgbToGrayKernel<<<grid, block, 0, stream.get()>>>(
        device_rgb.data(), result.gray.data(),
        working_rgb.width, working_rgb.height);
    STITCH_CUDA_CHECK(cudaGetLastError());
    grayscale_timer.stop(stream.get());

    horizontal_timer.start(stream.get());
    convHorizontalKernel<<<grid, block, 0, stream.get()>>>(
        result.gray.data(), device_weights.data(), horizontal.data(),
        working_rgb.width, working_rgb.height, gaussian_radius);
    STITCH_CUDA_CHECK(cudaGetLastError());
    horizontal_timer.stop(stream.get());

    vertical_timer.start(stream.get());
    convVerticalKernel<<<grid, block, 0, stream.get()>>>(
        horizontal.data(), device_weights.data(), result.gray.data(),
        working_rgb.width, working_rgb.height, gaussian_radius);
    STITCH_CUDA_CHECK(cudaGetLastError());
    vertical_timer.stop(stream.get());

    total_timer.stop(stream.get());

    // CUDA events synchronize only the recorded points in this stream. The
    // explicit stream synchronization then surfaces any asynchronous kernel
    // failure before temporary device buffers leave scope.
    result.timing.host_to_device_ms = upload_timer.elapsedMilliseconds();
    result.timing.rgb_to_gray_ms = grayscale_timer.elapsedMilliseconds();
    result.timing.gaussian_horizontal_ms = horizontal_timer.elapsedMilliseconds();
    result.timing.gaussian_vertical_ms = vertical_timer.elapsedMilliseconds();
    result.timing.total_gpu_ms = total_timer.elapsedMilliseconds();
    stream.synchronize();

    return result;
}

DeviceGrayImage gaussianBlurFixed5TapV1(
    const DeviceGrayImage& input,
    CudaStream& stream,
    float* elapsed_gpu_ms) {
    if (input.empty()) {
        throw std::invalid_argument(
            "The fixed five-tap Gaussian blur received an empty grayscale image.");
    }

    // V0's downsampleSqrt2() uses this exact five-tap separable filter before
    // bilinear resampling. Keep the coefficients as float, just as in V0.
    static constexpr std::array<float, 5> kWeights{{
        1.0f / 16.0f, 4.0f / 16.0f, 6.0f / 16.0f,
        4.0f / 16.0f, 1.0f / 16.0f
    }};

    const std::size_t pixel_count =
        static_cast<std::size_t>(input.width()) *
        static_cast<std::size_t>(input.height());

    DeviceBuffer<float> device_weights(kWeights.size());
    DeviceBuffer<float> horizontal(pixel_count);
    DeviceGrayImage blurred;
    blurred.allocate(input.width(), input.height());

    device_weights.copyFromHost(kWeights.data(), kWeights.size(), stream.get());

    const dim3 block(kBlockWidth, kBlockHeight);
    const dim3 grid(
        (input.width() + kBlockWidth - 1) / kBlockWidth,
        (input.height() + kBlockHeight - 1) / kBlockHeight);

    CudaEventTimer timer;
    timer.start(stream.get());

    convHorizontalKernel<<<grid, block, 0, stream.get()>>>(
        input.data(), device_weights.data(), horizontal.data(),
        input.width(), input.height(), 2);
    STITCH_CUDA_CHECK_LAUNCH("convHorizontalKernel (Harris scale-space)");

    convVerticalKernel<<<grid, block, 0, stream.get()>>>(
        horizontal.data(), device_weights.data(), blurred.data(),
        input.width(), input.height(), 2);
    STITCH_CUDA_CHECK_LAUNCH("convVerticalKernel (Harris scale-space)");

    timer.stop(stream.get());
    // The temporary horizontal image and weights must remain alive until both
    // convolution passes have finished. elapsedMilliseconds waits for this
    // timer's stop event; synchronize explicitly when the caller does not ask
    // for timing so the same lifetime guarantee always holds.
    if (elapsed_gpu_ms != nullptr) {
        *elapsed_gpu_ms = timer.elapsedMilliseconds();
    } else {
        stream.synchronize();
    }

    return blurred;
}

} // namespace stitch_cuda::v1
