#pragma once

#include "stitch_cuda/cuda_check.cuh"

#include <cstddef>
#include <limits>
#include <stdexcept>
#include <type_traits>
#include <utility>

namespace stitch::cuda_backend {

// Move-only RAII owner for a contiguous allocation in device memory.
// The class deliberately owns storage only; image/feature semantics live in
// the higher-level CUDA data structures.
template <typename T>
class DeviceBuffer {
    static_assert(std::is_trivially_copyable<T>::value,
                  "DeviceBuffer requires a trivially copyable element type.");

public:
    DeviceBuffer() = default;
    explicit DeviceBuffer(std::size_t count) { resize(count); }

    ~DeviceBuffer() noexcept { reset(); }

    DeviceBuffer(const DeviceBuffer&) = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;

    DeviceBuffer(DeviceBuffer&& other) noexcept
        : data_(std::exchange(other.data_, nullptr)),
          size_(std::exchange(other.size_, 0)) {}

    DeviceBuffer& operator=(DeviceBuffer&& other) noexcept {
        if (this == &other) return *this;
        reset();
        data_ = std::exchange(other.data_, nullptr);
        size_ = std::exchange(other.size_, 0);
        return *this;
    }

    void resize(std::size_t count) {
        if (count == size_) return;
        if (count == 0) {
            reset();
            return;
        }
        if (count > std::numeric_limits<std::size_t>::max() / sizeof(T))
            throw std::length_error("DeviceBuffer allocation size overflow.");

        T* replacement = nullptr;
        STITCH_CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&replacement),
                                     count * sizeof(T)));
        if (data_ != nullptr) {
            // Destructors must not throw. A failed free is surfaced by CUDA's
            // later synchronization/error checks rather than during cleanup.
            (void)cudaFree(data_);
        }
        data_ = replacement;
        size_ = count;
    }

    void reset() noexcept {
        if (data_ != nullptr) (void)cudaFree(data_);
        data_ = nullptr;
        size_ = 0;
    }

    void zero() {
        if (size_ == 0) return;
        STITCH_CUDA_CHECK(cudaMemset(data_, 0, size_ * sizeof(T)));
    }

    void copyFromHost(const T* source,
                      std::size_t count,
                      std::size_t destination_offset = 0) {
        validateRange(count, destination_offset);
        if (count == 0) return;
        if (source == nullptr) throw std::invalid_argument("Null host source in DeviceBuffer::copyFromHost.");
        STITCH_CUDA_CHECK(cudaMemcpy(data_ + destination_offset, source,
                                     count * sizeof(T), cudaMemcpyHostToDevice));
    }

    void copyToHost(T* destination,
                    std::size_t count,
                    std::size_t source_offset = 0) const {
        validateRange(count, source_offset);
        if (count == 0) return;
        if (destination == nullptr) throw std::invalid_argument("Null host destination in DeviceBuffer::copyToHost.");
        STITCH_CUDA_CHECK(cudaMemcpy(destination, data_ + source_offset,
                                     count * sizeof(T), cudaMemcpyDeviceToHost));
    }

    void copyFromDevice(const DeviceBuffer<T>& source,
                        std::size_t count,
                        std::size_t destination_offset = 0,
                        std::size_t source_offset = 0) {
        validateRange(count, destination_offset);
        source.validateRange(count, source_offset);
        if (count == 0) return;
        STITCH_CUDA_CHECK(cudaMemcpy(data_ + destination_offset,
                                     source.data_ + source_offset,
                                     count * sizeof(T), cudaMemcpyDeviceToDevice));
    }

    T* data() noexcept { return data_; }
    const T* data() const noexcept { return data_; }
    std::size_t size() const noexcept { return size_; }
    std::size_t bytes() const noexcept { return size_ * sizeof(T); }
    bool empty() const noexcept { return size_ == 0; }

private:
    void validateRange(std::size_t count, std::size_t offset) const {
        if (offset > size_ || count > size_ - offset)
            throw std::out_of_range("DeviceBuffer copy range exceeds allocated capacity.");
        if (count > 0 && data_ == nullptr)
            throw std::logic_error("DeviceBuffer has no allocation for a non-empty copy.");
    }

    T* data_ = nullptr;
    std::size_t size_ = 0;
};

} // namespace stitch::cuda_backend
