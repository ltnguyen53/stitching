#pragma once

#include "stitch_cuda/cuda_check.cuh"

namespace stitch::cuda_backend {

// CUDA-event timer for work submitted to one stream. elapsedMilliseconds()
// synchronizes the stop event, so the returned measurement is complete.
class CudaEventTimer {
public:
    CudaEventTimer() {
        STITCH_CUDA_CHECK(cudaEventCreate(&start_event_));
        try {
            STITCH_CUDA_CHECK(cudaEventCreate(&stop_event_));
        } catch (...) {
            (void)cudaEventDestroy(start_event_);
            start_event_ = nullptr;
            throw;
        }
    }

    ~CudaEventTimer() noexcept {
        if (start_event_ != nullptr) (void)cudaEventDestroy(start_event_);
        if (stop_event_ != nullptr) (void)cudaEventDestroy(stop_event_);
    }

    CudaEventTimer(const CudaEventTimer&) = delete;
    CudaEventTimer& operator=(const CudaEventTimer&) = delete;

    void start(cudaStream_t stream = nullptr) {
        stream_ = stream;
        started_ = true;
        stopped_ = false;
        STITCH_CUDA_CHECK(cudaEventRecord(start_event_, stream_));
    }

    void stop() {
        if (!started_) throw std::logic_error("CudaEventTimer::stop called before start.");
        STITCH_CUDA_CHECK(cudaEventRecord(stop_event_, stream_));
        stopped_ = true;
    }

    float elapsedMilliseconds() const {
        if (!started_ || !stopped_)
            throw std::logic_error("CudaEventTimer requires start() and stop() before reading elapsed time.");
        STITCH_CUDA_CHECK(cudaEventSynchronize(stop_event_));
        float milliseconds = 0.0f;
        STITCH_CUDA_CHECK(cudaEventElapsedTime(&milliseconds, start_event_, stop_event_));
        return milliseconds;
    }

private:
    cudaEvent_t start_event_ = nullptr;
    cudaEvent_t stop_event_ = nullptr;
    cudaStream_t stream_ = nullptr;
    bool started_ = false;
    bool stopped_ = false;
};

} // namespace stitch::cuda_backend
