// Owning device-side image containers. Pixel storage is contiguous and row-major.
// RGB data is interleaved (RGBRGB...), matching stitch::Image; grayscale data is
// one float per pixel. These are host-side owners, not POD kernel arguments.
#pragma once

#include "stitch_cuda/cuda_buffer.cuh"

#include <cstddef>
#include <limits>
#include <stdexcept>

namespace stitch_cuda {

inline std::size_t checkedPixelCount(int width, int height, std::size_t channels) {
    if (width <= 0 || height <= 0 || channels == 0) {
        throw std::invalid_argument("Device image dimensions and channels must be positive.");
    }
    const std::size_t w = static_cast<std::size_t>(width);
    const std::size_t h = static_cast<std::size_t>(height);
    if (w > std::numeric_limits<std::size_t>::max() / h ||
        w * h > std::numeric_limits<std::size_t>::max() / channels) {
        throw std::overflow_error("Device image dimensions overflow the addressable size.");
    }
    return w * h * channels;
}

class DeviceImage {
public:
    void allocateRgb(int width, int height) {
        const std::size_t count = checkedPixelCount(width, height, 3);
        pixels_.allocate(count);
        width_ = width;
        height_ = height;
        channels_ = 3;
        row_stride_bytes_ = static_cast<std::size_t>(width) * 3;
    }

    // The caller should use pinned host memory when transfer overlap is needed.
    void upload(const unsigned char* host_rgb, cudaStream_t stream = nullptr) {
        pixels_.copyFromHost(host_rgb, pixels_.size(), stream);
    }

    void download(unsigned char* host_rgb, cudaStream_t stream = nullptr) const {
        pixels_.copyToHost(host_rgb, pixels_.size(), stream);
    }

    void reset() noexcept {
        pixels_.reset();
        width_ = height_ = channels_ = 0;
        row_stride_bytes_ = 0;
    }

    unsigned char* data() noexcept { return pixels_.data(); }
    const unsigned char* data() const noexcept { return pixels_.data(); }
    int width() const noexcept { return width_; }
    int height() const noexcept { return height_; }
    int channels() const noexcept { return channels_; }
    std::size_t rowStrideBytes() const noexcept { return row_stride_bytes_; }
    std::size_t bytes() const noexcept { return pixels_.bytes(); }
    bool empty() const noexcept { return pixels_.empty(); }

private:
    DeviceBuffer<unsigned char> pixels_;
    int width_ = 0;
    int height_ = 0;
    int channels_ = 0;
    std::size_t row_stride_bytes_ = 0;
};

class DeviceGrayImage {
public:
    void allocate(int width, int height) {
        const std::size_t count = checkedPixelCount(width, height, 1);
        pixels_.allocate(count);
        width_ = width;
        height_ = height;
        row_stride_elements_ = static_cast<std::size_t>(width);
    }

    // The caller should use pinned host memory when transfer overlap is needed.
    void upload(const float* host_gray, cudaStream_t stream = nullptr) {
        pixels_.copyFromHost(host_gray, pixels_.size(), stream);
    }

    void download(float* host_gray, cudaStream_t stream = nullptr) const {
        pixels_.copyToHost(host_gray, pixels_.size(), stream);
    }

    void reset() noexcept {
        pixels_.reset();
        width_ = height_ = 0;
        row_stride_elements_ = 0;
    }

    float* data() noexcept { return pixels_.data(); }
    const float* data() const noexcept { return pixels_.data(); }
    int width() const noexcept { return width_; }
    int height() const noexcept { return height_; }
    std::size_t rowStrideElements() const noexcept { return row_stride_elements_; }
    std::size_t bytes() const noexcept { return pixels_.bytes(); }
    bool empty() const noexcept { return pixels_.empty(); }

private:
    DeviceBuffer<float> pixels_;
    int width_ = 0;
    int height_ = 0;
    std::size_t row_stride_elements_ = 0;
};

} // namespace stitch_cuda
