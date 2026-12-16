// GPU timer based on CUDA events.
// Record start and stop in the same stream to measure the elapsed GPU timeline
// for that stream. elapsedMilliseconds() waits only for the stop event, not for
// unrelated work on the device.
#pragma once

#include "stitch_cuda/cuda_stream.cuh"

namespace stitch_cuda {

class CudaEventTimer {
public:
    CudaEventTimer() = default;
    CudaEventTimer(const CudaEventTimer&) = delete;
    CudaEventTimer& operator=(const CudaEventTimer&) = delete;

    void start(cudaStream_t stream = nullptr) {
        start_event_.record(stream);
        started_ = true;
        stopped_ = false;
    }

    void stop(cudaStream_t stream = nullptr) {
        if (!started_) {
            throw std::logic_error("CudaEventTimer::stop called before start.");
        }
        stop_event_.record(stream);
        stopped_ = true;
    }

    float elapsedMilliseconds() const {
        if (!started_ || !stopped_) {
            throw std::logic_error("CudaEventTimer requires start() and stop() before reading.");
        }
        stop_event_.synchronize();
        float milliseconds = 0.0f;
        STITCH_CUDA_CHECK(cudaEventElapsedTime(&milliseconds,
                                               start_event_.get(),
                                               stop_event_.get()));
        return milliseconds;
    }

private:
    CudaEvent start_event_;
    CudaEvent stop_event_;
    bool started_ = false;
    bool stopped_ = false;
};

} // namespace stitch_cuda
