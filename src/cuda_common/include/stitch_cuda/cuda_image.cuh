#pragma once

#include "stitch_cuda/cuda_buffer.cuh"

#include <cstddef>
#include <limits>
#include <stdexcept>

namespace stitch::cuda_backend {

// Non-owning, packed/interleaved image view. row_stride is measured in T
// elements, not bytes. Kernels receive this small descriptor by value.
template <typename T>
struct DeviceImageView {
    T* data = nullptr;
    int width = 0;
    int height = 0;
    int channels = 0;
    std::size_t row_stride = 0;
};

// Owning contiguous image storage. V1 initially keeps RGB input packed to
// match stitch::Image; later stages can use DeviceImage<float> for planes.
template <typename T>
class DeviceImage {
public:
    DeviceImage() = default;
    DeviceImage(int width, int height, int channels) { resize(width, height, channels); }

    void resize(int width, int height, int channels) {
        if (width <= 0 || height <= 0 || channels <= 0)
            throw std::invalid_argument("DeviceImage dimensions and channel count must be positive.");

        const auto w = static_cast<std::size_t>(width);
        const auto h = static_cast<std::size_t>(height);
        const auto c = static_cast<std::size_t>(channels);
        if (w > std::numeric_limits<std::size_t>::max() / c ||
            w * c > std::numeric_limits<std::size_t>::max() / h)
            throw std::length_error("DeviceImage allocation size overflow.");

        storage_.resize(w * h * c);
        width_ = width;
        height_ = height;
        channels_ = channels;
        row_stride_ = w * c;
    }

    DeviceImageView<T> view() noexcept {
        return {storage_.data(), width_, height_, channels_, row_stride_};
    }
    DeviceImageView<const T> view() const noexcept {
        return {storage_.data(), width_, height_, channels_, row_stride_};
    }

    DeviceBuffer<T>& storage() noexcept { return storage_; }
    const DeviceBuffer<T>& storage() const noexcept { return storage_; }
    int width() const noexcept { return width_; }
    int height() const noexcept { return height_; }
    int channels() const noexcept { return channels_; }

private:
    DeviceBuffer<T> storage_;
    int width_ = 0;
    int height_ = 0;
    int channels_ = 0;
    std::size_t row_stride_ = 0;
};

} // namespace stitch::cuda_backend
