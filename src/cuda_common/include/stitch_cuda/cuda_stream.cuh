// RAII wrappers for CUDA streams and events.
// Stream ordering is the primary dependency mechanism. Events connect work in
// different streams and measure GPU elapsed time; neither wrapper synchronizes
// the whole device automatically.
#pragma once

#include "stitch_cuda/cuda_check.cuh"

namespace stitch_cuda {

class CudaEvent;

class CudaStream {
public:
    explicit CudaStream(unsigned int flags = cudaStreamNonBlocking) {
        STITCH_CUDA_CHECK(cudaStreamCreateWithFlags(&stream_, flags));
    }
    ~CudaStream() { reset(); }

    CudaStream(const CudaStream&) = delete;
    CudaStream& operator=(const CudaStream&) = delete;

    CudaStream(CudaStream&& other) noexcept : stream_(other.stream_) {
        other.stream_ = nullptr;
    }
    CudaStream& operator=(CudaStream&& other) noexcept {
        if (this != &other) {
            reset();
            stream_ = other.stream_;
            other.stream_ = nullptr;
        }
        return *this;
    }

    cudaStream_t get() const noexcept { return stream_; }

    void synchronize() const {
        if (stream_ != nullptr) {
            STITCH_CUDA_CHECK(cudaStreamSynchronize(stream_));
        }
    }

    // Add a dependency on an event recorded by another stream. This is the
    // primitive used later to make the coordinator wait for image A and B.
    void waitFor(const CudaEvent& event) const;

    void reset() noexcept {
        if (stream_ != nullptr) {
            (void)cudaStreamDestroy(stream_);
            stream_ = nullptr;
        }
    }

private:
    cudaStream_t stream_ = nullptr;
};

class CudaEvent {
public:
    explicit CudaEvent(unsigned int flags = cudaEventDefault) {
        STITCH_CUDA_CHECK(cudaEventCreateWithFlags(&event_, flags));
    }
    ~CudaEvent() { reset(); }

    CudaEvent(const CudaEvent&) = delete;
    CudaEvent& operator=(const CudaEvent&) = delete;

    CudaEvent(CudaEvent&& other) noexcept : event_(other.event_) {
        other.event_ = nullptr;
    }
    CudaEvent& operator=(CudaEvent&& other) noexcept {
        if (this != &other) {
            reset();
            event_ = other.event_;
            other.event_ = nullptr;
        }
        return *this;
    }

    cudaEvent_t get() const noexcept { return event_; }

    void record(cudaStream_t stream = nullptr) const {
        STITCH_CUDA_CHECK(cudaEventRecord(event_, stream));
    }

    void synchronize() const {
        STITCH_CUDA_CHECK(cudaEventSynchronize(event_));
    }

    void reset() noexcept {
        if (event_ != nullptr) {
            (void)cudaEventDestroy(event_);
            event_ = nullptr;
        }
    }

private:
    cudaEvent_t event_ = nullptr;
};

inline void CudaStream::waitFor(const CudaEvent& event) const {
    STITCH_CUDA_CHECK(cudaStreamWaitEvent(stream_, event.get(), 0));
}

} // namespace stitch_cuda
