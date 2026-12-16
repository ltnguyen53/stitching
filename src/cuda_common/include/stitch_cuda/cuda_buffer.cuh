// Move-only RAII wrappers for device and pinned-host allocations.
// These wrappers own memory only; they deliberately do not decide when a
// pipeline buffer may be reused or released. The caller must respect stream work.
#pragma once

#include "stitch_cuda/cuda_check.cuh"

#include <cstddef>
#include <limits>
#include <type_traits>
#include <utility>

namespace stitch_cuda {

template <typename T>
class DeviceBuffer {
    static_assert(std::is_trivially_copyable<T>::value,
                  "DeviceBuffer requires a trivially copyable element type.");

public:
    DeviceBuffer() = default;
    explicit DeviceBuffer(std::size_t count) { allocate(count); }
    ~DeviceBuffer() { reset(); }

    DeviceBuffer(const DeviceBuffer&) = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;

    DeviceBuffer(DeviceBuffer&& other) noexcept { swap(other); }
    DeviceBuffer& operator=(DeviceBuffer&& other) noexcept {
        if (this != &other) {
            reset();
            swap(other);
        }
        return *this;
    }

    void allocate(std::size_t count) {
        if (count == count_) {
            return;
        }
        reset();
        if (count == 0) {
            return;
        }
        if (count > std::numeric_limits<std::size_t>::max() / sizeof(T)) {
            throw std::overflow_error("DeviceBuffer allocation size overflow.");
        }
        T* new_data = nullptr;
        STITCH_CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&new_data), count * sizeof(T)));
        data_ = new_data;
        count_ = count;
    }

    // Destructors must not throw. Explicit release errors should be checked at
    // synchronization points during development; reset is best-effort cleanup.
    void reset() noexcept {
        if (data_ != nullptr) {
            (void)cudaFree(data_);
            data_ = nullptr;
        }
        count_ = 0;
    }

    void zero(cudaStream_t stream = nullptr) {
        if (count_ != 0) {
            STITCH_CUDA_CHECK(cudaMemsetAsync(data_, 0, count_ * sizeof(T), stream));
        }
    }

    void copyFromHost(const T* source,
                      std::size_t count,
                      cudaStream_t stream = nullptr) {
        checkCopyArguments(source, count);
        if (count != 0) {
            STITCH_CUDA_CHECK(cudaMemcpyAsync(data_, source, count * sizeof(T),
                                              cudaMemcpyHostToDevice, stream));
        }
    }

    void copyToHost(T* destination,
                    std::size_t count,
                    cudaStream_t stream = nullptr) const {
        checkCopyArguments(destination, count);
        if (count != 0) {
            STITCH_CUDA_CHECK(cudaMemcpyAsync(destination, data_, count * sizeof(T),
                                              cudaMemcpyDeviceToHost, stream));
        }
    }

    T* data() noexcept { return data_; }
    const T* data() const noexcept { return data_; }
    std::size_t size() const noexcept { return count_; }
    std::size_t bytes() const noexcept { return count_ * sizeof(T); }
    bool empty() const noexcept { return count_ == 0; }

    void swap(DeviceBuffer& other) noexcept {
        using std::swap;
        swap(data_, other.data_);
        swap(count_, other.count_);
    }

private:
    template <typename Pointer>
    void checkCopyArguments(Pointer pointer, std::size_t count) const {
        if (count > count_) {
            throw std::out_of_range("DeviceBuffer copy exceeds allocated element count.");
        }
        if (count != 0 && pointer == nullptr) {
            throw std::invalid_argument("DeviceBuffer copy received a null host pointer.");
        }
    }

    T* data_ = nullptr;
    std::size_t count_ = 0;
};

template <typename T>
class PinnedHostBuffer {
    static_assert(std::is_trivially_copyable<T>::value,
                  "PinnedHostBuffer requires a trivially copyable element type.");

public:
    PinnedHostBuffer() = default;
    explicit PinnedHostBuffer(std::size_t count) { allocate(count); }
    ~PinnedHostBuffer() { reset(); }

    PinnedHostBuffer(const PinnedHostBuffer&) = delete;
    PinnedHostBuffer& operator=(const PinnedHostBuffer&) = delete;

    PinnedHostBuffer(PinnedHostBuffer&& other) noexcept { swap(other); }
    PinnedHostBuffer& operator=(PinnedHostBuffer&& other) noexcept {
        if (this != &other) {
            reset();
            swap(other);
        }
        return *this;
    }

    void allocate(std::size_t count) {
        if (count == count_) {
            return;
        }
        reset();
        if (count == 0) {
            return;
        }
        if (count > std::numeric_limits<std::size_t>::max() / sizeof(T)) {
            throw std::overflow_error("PinnedHostBuffer allocation size overflow.");
        }
        T* new_data = nullptr;
        STITCH_CUDA_CHECK(cudaHostAlloc(reinterpret_cast<void**>(&new_data),
                                        count * sizeof(T), cudaHostAllocDefault));
        data_ = new_data;
        count_ = count;
    }

    void reset() noexcept {
        if (data_ != nullptr) {
            (void)cudaFreeHost(data_);
            data_ = nullptr;
        }
        count_ = 0;
    }

    T* data() noexcept { return data_; }
    const T* data() const noexcept { return data_; }
    std::size_t size() const noexcept { return count_; }
    std::size_t bytes() const noexcept { return count_ * sizeof(T); }
    bool empty() const noexcept { return count_ == 0; }

    void swap(PinnedHostBuffer& other) noexcept {
        using std::swap;
        swap(data_, other.data_);
        swap(count_, other.count_);
    }

private:
    T* data_ = nullptr;
    std::size_t count_ = 0;
};

} // namespace stitch_cuda
