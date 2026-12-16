// Basic CUDA implementation of the six panorama stages.
// A/B branches run on independent streams through feature description. The streams
// join at descriptor matching; geometry and rendering then run on a coordinator stream.
#include "stitch_cuda/cuda_pipeline.hpp"

#include "stitch_cuda/cuda_buffer.cuh"
#include "stitch_cuda/cuda_check.cuh"
#include "stitch_cuda/cuda_timing.cuh"
#include "stitch/config.hpp"
#include "stitch/homography.hpp"
#include "stitch/quality.hpp"
#include "stitch/validation_split.hpp"

#include <cuda_runtime.h>
#include <cub/cub.cuh>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <numeric>
#include <random>
#include <set>
#include <stdexcept>
#include <string>
#include <unordered_set>
#include <utility>
#include <vector>

namespace stitch::cuda_backend {
namespace {

using Clock = std::chrono::steady_clock;
constexpr float kPi = 3.14159265358979323846f;
constexpr float kTwoPi = 2.0f * kPi;
constexpr int kThreads = 256;

struct EventPair {
    cudaEvent_t begin = nullptr;
    cudaEvent_t end = nullptr;
    EventPair() {
        STITCH_CUDA_CHECK(cudaEventCreate(&begin));
        try { STITCH_CUDA_CHECK(cudaEventCreate(&end)); }
        catch (...) { (void)cudaEventDestroy(begin); begin = nullptr; throw; }
    }
    ~EventPair() noexcept {
        if (begin) (void)cudaEventDestroy(begin);
        if (end) (void)cudaEventDestroy(end);
    }
    EventPair(const EventPair&) = delete;
    EventPair& operator=(const EventPair&) = delete;
    void start(cudaStream_t stream) { STITCH_CUDA_CHECK(cudaEventRecord(begin, stream)); }
    void stop(cudaStream_t stream) { STITCH_CUDA_CHECK(cudaEventRecord(end, stream)); }
    float elapsed() const {
        STITCH_CUDA_CHECK(cudaEventSynchronize(end));
        float value = 0.0f;
        STITCH_CUDA_CHECK(cudaEventElapsedTime(&value, begin, end));
        return value;
    }
};

// Page-locked host staging enables genuine asynchronous copies and overlap
// between the two independent A/B image streams.
template <typename T>
class PinnedHostBuffer {
public:
    PinnedHostBuffer() = default;
    explicit PinnedHostBuffer(std::size_t count) { resize(count); }
    ~PinnedHostBuffer() noexcept { reset(); }
    PinnedHostBuffer(const PinnedHostBuffer&) = delete;
    PinnedHostBuffer& operator=(const PinnedHostBuffer&) = delete;
    void resize(std::size_t count) {
        if (count == count_) return;
        reset();
        if (count == 0) return;
        if (count > std::numeric_limits<std::size_t>::max() / sizeof(T))
            throw std::length_error("Pinned host allocation size overflow.");
        void* allocation = nullptr;
        STITCH_CUDA_CHECK(cudaHostAlloc(&allocation, count * sizeof(T), cudaHostAllocPortable));
        pointer_ = static_cast<T*>(allocation);
        count_ = count;
    }
    void reset() noexcept {
        if (pointer_) (void)cudaFreeHost(pointer_);
        pointer_ = nullptr; count_ = 0;
    }
    T* data() noexcept { return pointer_; }
    std::size_t size() const noexcept { return count_; }
private:
    T* pointer_ = nullptr;
    std::size_t count_ = 0;
};

float maxElapsed(EventPair& a, EventPair& b) {
    const float ta = a.elapsed();
    const float tb = b.elapsed();
    return std::max(ta, tb);
}

struct StreamOwner {
    cudaStream_t value = nullptr;
    StreamOwner() { STITCH_CUDA_CHECK(cudaStreamCreateWithFlags(&value, cudaStreamNonBlocking)); }
    ~StreamOwner() noexcept { if (value) (void)cudaStreamDestroy(value); }
    StreamOwner(const StreamOwner&) = delete;
    StreamOwner& operator=(const StreamOwner&) = delete;
};

struct DeviceKeypoint {
    float x, y, response, angle, scale;
    int octave;
};

struct DeviceFeature {
    float x, y, response, angle, scale;
    int octave;
    int keypoint_id;
    int valid;
    float descriptor[128];
};

struct DeviceCandidate {
    int x, y;
    float response, offset_x, offset_y;
};

struct DeviceNearest {
    int best_index;
    float best_squared;
    int second_index;
    float second_squared;
    int ratio_pass;
};

struct DeviceMatch {
    int index_a;
    int index_b;
    float distance;
    float ratio;
    int forward_ratio_pass;
    int reverse_ratio_pass;
    int mutual_pass;
    int valid;
};

struct DevicePoint {
    double ax, ay, bx, by;
};

struct DeviceSample {
    int index[4];
    int valid;
};

struct DeviceHypothesis {
    double h[9];
    int inliers;
    double squared_error;
    int valid;
};

__device__ __forceinline__ int clampInt(int v, int lo, int hi) {
    return v < lo ? lo : (v > hi ? hi : v);
}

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

__device__ __forceinline__ int reflect101Device(int p, int length) {
    if (length <= 1) return 0;
    while (p < 0 || p >= length) {
        if (p < 0) p = -p;
        else p = 2 * length - p - 2;
    }
    return p;
}

// -----------------------------------------------------------------------------
// Stage 1: resampling and preprocessing
// -----------------------------------------------------------------------------
__global__ void resizeRgbKernel(const std::uint8_t* src, int src_w, int src_h,
                                std::uint8_t* dst, int dst_w, int dst_h,
                                int use_area) {
    const int out_index = blockIdx.x * blockDim.x + threadIdx.x;
    const int out_pixels = dst_w * dst_h;
    if (out_index >= out_pixels) return;
    const int ox = out_index % dst_w;
    const int oy = out_index / dst_w;
    std::uint8_t* out = dst + static_cast<std::size_t>(out_index) * 3;

    if (!use_area) {
        const double sx = fmin(fmax((ox + 0.5) * src_w / dst_w - 0.5, 0.0), src_w - 1.0);
        const double sy = fmin(fmax((oy + 0.5) * src_h / dst_h - 0.5, 0.0), src_h - 1.0);
        const int x0 = static_cast<int>(floor(sx));
        const int y0 = static_cast<int>(floor(sy));
        const int x1 = min(x0 + 1, src_w - 1);
        const int y1 = min(y0 + 1, src_h - 1);
        const double fx = sx - x0, fy = sy - y0;
        const std::uint8_t* p00 = src + (static_cast<std::size_t>(y0) * src_w + x0) * 3;
        const std::uint8_t* p10 = src + (static_cast<std::size_t>(y0) * src_w + x1) * 3;
        const std::uint8_t* p01 = src + (static_cast<std::size_t>(y1) * src_w + x0) * 3;
        const std::uint8_t* p11 = src + (static_cast<std::size_t>(y1) * src_w + x1) * 3;
        for (int c = 0; c < 3; ++c) {
            const double top = (1.0 - fx) * p00[c] + fx * p10[c];
            const double bottom = (1.0 - fx) * p01[c] + fx * p11[c];
            out[c] = static_cast<std::uint8_t>(clampInt(static_cast<int>(round((1.0 - fy) * top + fy * bottom)), 0, 255));
        }
        return;
    }

    const double sx = static_cast<double>(src_w) / dst_w;
    const double sy = static_cast<double>(src_h) / dst_h;
    const double xb = ox * sx, xe = (ox + 1) * sx;
    const double yb = oy * sy, ye = (oy + 1) * sy;
    const int ix0 = max(0, static_cast<int>(floor(xb)));
    const int ix1 = min(src_w - 1, static_cast<int>(ceil(xe)) - 1);
    const int iy0 = max(0, static_cast<int>(floor(yb)));
    const int iy1 = min(src_h - 1, static_cast<int>(ceil(ye)) - 1);
    double sums[3] = {0.0, 0.0, 0.0};
    double weight_sum = 0.0;
    for (int iy = iy0; iy <= iy1; ++iy) {
        const double wy = fmax(0.0, fmin(ye, static_cast<double>(iy + 1)) - fmax(yb, static_cast<double>(iy)));
        for (int ix = ix0; ix <= ix1; ++ix) {
            const double wx = fmax(0.0, fmin(xe, static_cast<double>(ix + 1)) - fmax(xb, static_cast<double>(ix)));
            const double weight = wx * wy;
            if (weight <= 0.0) continue;
            const std::uint8_t* p = src + (static_cast<std::size_t>(iy) * src_w + ix) * 3;
            sums[0] += weight * p[0]; sums[1] += weight * p[1]; sums[2] += weight * p[2];
            weight_sum += weight;
        }
    }
    const double inv = weight_sum > 0.0 ? 1.0 / weight_sum : 0.0;
    for (int c = 0; c < 3; ++c)
        out[c] = static_cast<std::uint8_t>(clampInt(static_cast<int>(round(sums[c] * inv)), 0, 255));
}

__global__ void rgbToGrayKernel(const std::uint8_t* rgb, float* gray, int count) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    const std::uint8_t* p = rgb + static_cast<std::size_t>(i) * 3;
    gray[i] = (0.299f * p[0] + 0.587f * p[1] + 0.114f * p[2]) / 255.0f;
}

__global__ void gaussianHorizontalKernel(const float* src, float* dst,
                                         int width, int height,
                                         const float* weights, int radius) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int count = width * height;
    if (i >= count) return;
    const int x = i % width, y = i / width;
    float sum = 0.0f;
    for (int k = -radius; k <= radius; ++k) {
        const int xx = clampInt(x + k, 0, width - 1);
        sum += weights[k + radius] * src[y * width + xx];
    }
    dst[i] = sum;
}

__global__ void gaussianVerticalKernel(const float* src, float* dst,
                                       int width, int height,
                                       const float* weights, int radius) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int count = width * height;
    if (i >= count) return;
    const int x = i % width, y = i / width;
    float sum = 0.0f;
    for (int k = -radius; k <= radius; ++k) {
        const int yy = clampInt(y + k, 0, height - 1);
        sum += weights[k + radius] * src[yy * width + x];
    }
    dst[i] = sum;
}

__global__ void pyramidDownsampleKernel(const float* blurred, float* output,
                                        int src_w, int src_h, int dst_w, int dst_h,
                                        float scale_step) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= dst_w * dst_h) return;
    const int x = i % dst_w, y = i / dst_w;
    const float sx = (x + 0.5f) * scale_step - 0.5f;
    const float sy = (y + 0.5f) * scale_step - 0.5f;
    output[i] = sampleGray(blurred, src_w, src_h, sx, sy);
}

// -----------------------------------------------------------------------------
// Stage 2: multi-scale Harris detection. Feature ranking and the V0 cell quota
// policy are compact host-side bookkeeping; gradient, response and NMS are GPU.
// -----------------------------------------------------------------------------
__global__ void gradientProductsKernel(const float* gray, float* ix2, float* iy2,
                                       float* ixy, int width, int height) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= width * height) return;
    const int x = i % width, y = i / width;
    if (x <= 0 || y <= 0 || x >= width - 1 || y >= height - 1) {
        ix2[i] = iy2[i] = ixy[i] = 0.0f;
        return;
    }
    const float a = gray[(y - 1) * width + x - 1];
    const float b = gray[(y - 1) * width + x];
    const float c = gray[(y - 1) * width + x + 1];
    const float d = gray[y * width + x - 1];
    const float f = gray[y * width + x + 1];
    const float g = gray[(y + 1) * width + x - 1];
    const float h = gray[(y + 1) * width + x];
    const float q = gray[(y + 1) * width + x + 1];
    const float gx = (-a + c - 2.0f * d + 2.0f * f - g + q) * 0.125f;
    const float gy = (-a - 2.0f * b - c + g + 2.0f * h + q) * 0.125f;
    ix2[i] = gx * gx;
    iy2[i] = gy * gy;
    ixy[i] = gx * gy;
}

__global__ void harrisResponseKernel(const float* ix2, const float* iy2,
                                     const float* ixy, float* response,
                                     int width, int height, int border,
                                     int radius, float k) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= width * height) return;
    const int x = i % width, y = i / width;
    if (x < border || y < border || x >= width - border || y >= height - border) {
        response[i] = 0.0f;
        return;
    }
    double xx = 0.0, yy = 0.0, xy = 0.0;
    for (int dy = -radius; dy <= radius; ++dy) {
        for (int dx = -radius; dx <= radius; ++dx) {
            const int j = (y + dy) * width + x + dx;
            xx += ix2[j]; yy += iy2[j]; xy += ixy[j];
        }
    }
    const double trace = xx + yy;
    response[i] = static_cast<float>(xx * yy - xy * xy - k * trace * trace);
}

__device__ void refinePeakDevice(const float* response, int width, int height,
                                 int x, int y, float& out_dx, float& out_dy) {
    out_dx = out_dy = 0.0f;
    if (x <= 0 || y <= 0 || x >= width - 1 || y >= height - 1) return;
    const double center = response[y * width + x];
    const double gx = 0.5 * (response[y * width + x + 1] - response[y * width + x - 1]);
    const double gy = 0.5 * (response[(y + 1) * width + x] - response[(y - 1) * width + x]);
    const double hxx = response[y * width + x + 1] - 2.0 * center + response[y * width + x - 1];
    const double hyy = response[(y + 1) * width + x] - 2.0 * center + response[(y - 1) * width + x];
    const double hxy = 0.25 * (response[(y + 1) * width + x + 1] - response[(y - 1) * width + x + 1]
                              - response[(y + 1) * width + x - 1] + response[(y - 1) * width + x - 1]);
    const double det = hxx * hyy - hxy * hxy;
    if (!isfinite(det) || fabs(det) < 1e-18) return;
    const double dx = -(hyy * gx - hxy * gy) / det;
    const double dy = -(-hxy * gx + hxx * gy) / det;
    if (!isfinite(dx) || !isfinite(dy) || fabs(dx) > 0.5 || fabs(dy) > 0.5) return;
    out_dx = static_cast<float>(dx);
    out_dy = static_cast<float>(dy);
}

__global__ void harrisNmsCandidateKernel(const float* response, const float* max_response,
                                         DeviceCandidate* candidates, int* candidate_count,
                                         int width, int height, int border, int nms_radius,
                                         float relative_threshold) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= width * height) return;
    const int x = i % width, y = i / width;
    if (x < border || y < border || x >= width - border || y >= height - border) return;
    const float maximum = *max_response;
    if (!(maximum > 0.0f)) return;
    const float score = response[i];
    if (score < maximum * relative_threshold) return;
    for (int dy = -nms_radius; dy <= nms_radius; ++dy) {
        for (int dx = -nms_radius; dx <= nms_radius; ++dx) {
            if (dx == 0 && dy == 0) continue;
            const float other = response[(y + dy) * width + x + dx];
            if (other > score || (other == score && (dy < 0 || (dy == 0 && dx < 0)))) return;
        }
    }
    float ox = 0.0f, oy = 0.0f;
    refinePeakDevice(response, width, height, x, y, ox, oy);
    const int slot = atomicAdd(candidate_count, 1);
    candidates[slot] = {x, y, score / maximum, ox, oy};
}

struct HostCandidate {
    int x = 0, y = 0;
    float response = 0.0f, offset_x = 0.0f, offset_y = 0.0f;
};

struct HarrisLevelWork {
    int width = 0, height = 0, octave = 0, quota = 0;
    float scale = 1.0f;
    DeviceBuffer<float> ix2, iy2, ixy, response, maximum;
    DeviceBuffer<std::uint8_t> reduce_temp;
    std::size_t reduce_temp_bytes = 0;
    DeviceBuffer<DeviceCandidate> candidates;
    DeviceBuffer<int> candidate_count;
    int host_candidate_count = 0;
    std::vector<HostCandidate> host_candidates;
};

struct FeatureBranch {
    int native_width = 0, native_height = 0;
    int working_width = 0, working_height = 0;
    DeviceBuffer<std::uint8_t> d_native_rgb;
    DeviceBuffer<std::uint8_t> d_working_rgb;
    DeviceBuffer<float> d_gray;
    DeviceBuffer<float> d_preprocess_temp;
    DeviceBuffer<float> d_preprocess_blurred;
    DeviceBuffer<float> d_gaussian_weights;
    DeviceBuffer<float> d_pyramid_weights;
    // Page-locked staging buffers allow true asynchronous copies on each branch.
    std::vector<float> host_gaussian_weights;
    PinnedHostBuffer<float> pinned_gaussian_weights;
    std::array<float, 5> host_pyramid_weights{{1.0f/16.0f, 4.0f/16.0f, 6.0f/16.0f, 4.0f/16.0f, 1.0f/16.0f}};
    PinnedHostBuffer<float> pinned_pyramid_weights;
    PinnedHostBuffer<DeviceKeypoint> host_keypoints_for_upload;
    std::vector<DeviceBuffer<float>> pyramid;
    std::vector<DeviceBuffer<float>> pyramid_temp;
    std::vector<DeviceBuffer<float>> pyramid_blurred;
    std::vector<HarrisLevelWork> harris_levels;
    std::vector<Keypoint> selected_keypoints;
    std::vector<Feature> host_features;
    DeviceBuffer<DeviceKeypoint> d_keypoints;
    DeviceBuffer<DeviceFeature> d_features;
    DeviceBuffer<DeviceFeature> d_compact_features;
    DeviceBuffer<int> d_selected_count;
    DeviceBuffer<std::uint8_t> d_select_temp;
    std::size_t select_temp_bytes = 0;
    int feature_count = 0;
};

void selectCandidatesForLevel(const HarrisLevelWork& level,
                               int max_features_per_cell,
                               std::vector<Keypoint>& output) {
    const int width = level.width, height = level.height;
    if (width < 2 * Config::scale_space_border + 5 ||
        height < 2 * Config::scale_space_border + 5 || level.quota <= 0) return;
    const int cell_width = (width + Config::grid_cols - 1) / Config::grid_cols;
    const int cell_height = (height + Config::grid_rows - 1) / Config::grid_rows;
    std::vector<std::vector<HostCandidate>> cells(
        static_cast<std::size_t>(Config::grid_cols * Config::grid_rows));
    for (const HostCandidate& candidate : level.host_candidates) {
        const int gx = std::min(Config::grid_cols - 1, candidate.x / cell_width);
        const int gy = std::min(Config::grid_rows - 1, candidate.y / cell_height);
        cells[static_cast<std::size_t>(gy * Config::grid_cols + gx)].push_back(candidate);
    }
    for (auto& cell : cells) {
        std::sort(cell.begin(), cell.end(), [](const HostCandidate& a, const HostCandidate& b) {
            if (a.response != b.response) return a.response > b.response;
            if (a.y != b.y) return a.y < b.y;
            return a.x < b.x;
        });
    }
    std::vector<std::size_t> cursors(cells.size(), 0);
    const std::size_t cap = static_cast<std::size_t>(std::max(1, max_features_per_cell));
    std::size_t selected = 0;
    bool added = true;
    while (selected < static_cast<std::size_t>(level.quota) && added) {
        added = false;
        for (std::size_t cell = 0; cell < cells.size() && selected < static_cast<std::size_t>(level.quota); ++cell) {
            if (cursors[cell] >= cells[cell].size() || cursors[cell] >= cap) continue;
            const HostCandidate& c = cells[cell][cursors[cell]++];
            Keypoint kp;
            kp.x = (c.x + c.offset_x + 0.5f) * level.scale - 0.5f;
            kp.y = (c.y + c.offset_y + 0.5f) * level.scale - 0.5f;
            kp.response = c.response;
            kp.scale = level.scale;
            kp.octave = level.octave;
            output.push_back(kp);
            ++selected;
            added = true;
        }
    }
}

// Allocate every A/B scale-space buffer before either stream starts its Harris
// kernels. This avoids cudaMalloc-induced device synchronization between the
// independent image branches.
void allocateScaleSpaceAndHarris(FeatureBranch& branch,
                                 const RuntimeScaleConfig& policy) {
    branch.harris_levels.clear();
    branch.pyramid.clear();
    branch.pyramid_temp.clear();
    branch.pyramid_blurred.clear();
    branch.d_pyramid_weights.resize(branch.host_pyramid_weights.size());
    branch.pinned_pyramid_weights.resize(branch.host_pyramid_weights.size());
    std::copy(branch.host_pyramid_weights.begin(), branch.host_pyramid_weights.end(),
              branch.pinned_pyramid_weights.data());

    float scale = 1.0f;
    int current_w = branch.working_width;
    int current_h = branch.working_height;
    for (int octave = 0; octave < Config::scale_space_levels; ++octave) {
        if (current_w < 2 * Config::scale_space_border + 5 ||
            current_h < 2 * Config::scale_space_border + 5) break;

        HarrisLevelWork level;
        level.width = current_w;
        level.height = current_h;
        level.octave = octave;
        level.scale = scale;
        level.quota = policy.octave_feature_quotas[static_cast<std::size_t>(octave)];
        const std::size_t count = static_cast<std::size_t>(current_w) * current_h;
        level.ix2.resize(count);
        level.iy2.resize(count);
        level.ixy.resize(count);
        level.response.resize(count);
        level.maximum.resize(1);
        level.candidates.resize(count);
        level.candidate_count.resize(1);

        // CUB's temporary-storage query is host-side and does not enqueue work.
        STITCH_CUDA_CHECK(cub::DeviceReduce::Max(nullptr, level.reduce_temp_bytes,
            level.response.data(), level.maximum.data(), static_cast<int>(count), nullptr));
        level.reduce_temp.resize(level.reduce_temp_bytes);
        branch.harris_levels.push_back(std::move(level));

        if (octave + 1 < Config::scale_space_levels) {
            const int next_w = std::max(1, static_cast<int>(std::lround(current_w / Config::scale_space_step)));
            const int next_h = std::max(1, static_cast<int>(std::lround(current_h / Config::scale_space_step)));
            branch.pyramid_temp.emplace_back(static_cast<std::size_t>(current_w) * current_h);
            branch.pyramid_blurred.emplace_back(static_cast<std::size_t>(current_w) * current_h);
            branch.pyramid.emplace_back(static_cast<std::size_t>(next_w) * next_h);
            current_w = next_w;
            current_h = next_h;
            scale *= Config::scale_space_step;
        }
    }
}

void enqueueScaleSpaceAndHarris(FeatureBranch& branch, cudaStream_t stream) {
    STITCH_CUDA_CHECK(cudaMemcpyAsync(branch.d_pyramid_weights.data(), branch.pinned_pyramid_weights.data(),
        branch.pinned_pyramid_weights.size() * sizeof(float), cudaMemcpyHostToDevice, stream));

    const float* current = branch.d_gray.data();
    for (std::size_t octave = 0; octave < branch.harris_levels.size(); ++octave) {
        HarrisLevelWork& level = branch.harris_levels[octave];
        const int current_w = level.width;
        const int current_h = level.height;
        const int count = current_w * current_h;
        const int blocks = (count + kThreads - 1) / kThreads;
        STITCH_CUDA_CHECK(cudaMemsetAsync(level.candidate_count.data(), 0, sizeof(int), stream));
        gradientProductsKernel<<<blocks, kThreads, 0, stream>>>(
            current, level.ix2.data(), level.iy2.data(), level.ixy.data(), current_w, current_h);
        STITCH_CUDA_CHECK_LAST_KERNEL();
        harrisResponseKernel<<<blocks, kThreads, 0, stream>>>(
            level.ix2.data(), level.iy2.data(), level.ixy.data(), level.response.data(),
            current_w, current_h, Config::scale_space_border,
            Config::harris_window_radius, Config::harris_k);
        STITCH_CUDA_CHECK_LAST_KERNEL();
        STITCH_CUDA_CHECK(cub::DeviceReduce::Max(level.reduce_temp.data(), level.reduce_temp_bytes,
            level.response.data(), level.maximum.data(), count, stream));
        harrisNmsCandidateKernel<<<blocks, kThreads, 0, stream>>>(
            level.response.data(), level.maximum.data(), level.candidates.data(),
            level.candidate_count.data(), current_w, current_h,
            Config::scale_space_border, Config::nms_radius,
            Config::relative_harris_threshold);
        STITCH_CUDA_CHECK_LAST_KERNEL();

        if (octave + 1 < branch.harris_levels.size()) {
            const int next_w = branch.harris_levels[octave + 1].width;
            const int next_h = branch.harris_levels[octave + 1].height;
            DeviceBuffer<float>& temp = branch.pyramid_temp[octave];
            DeviceBuffer<float>& blurred = branch.pyramid_blurred[octave];
            DeviceBuffer<float>& next = branch.pyramid[octave];
            gaussianHorizontalKernel<<<blocks, kThreads, 0, stream>>>(
                current, temp.data(), current_w, current_h, branch.d_pyramid_weights.data(), 2);
            STITCH_CUDA_CHECK_LAST_KERNEL();
            gaussianVerticalKernel<<<blocks, kThreads, 0, stream>>>(
                temp.data(), blurred.data(), current_w, current_h, branch.d_pyramid_weights.data(), 2);
            STITCH_CUDA_CHECK_LAST_KERNEL();
            const int next_count = next_w * next_h;
            pyramidDownsampleKernel<<<(next_count + kThreads - 1) / kThreads, kThreads, 0, stream>>>(
                blurred.data(), next.data(), current_w, current_h, next_w, next_h,
                Config::scale_space_step);
            STITCH_CUDA_CHECK_LAST_KERNEL();
            current = next.data();
        }
    }
}

void retrieveHarrisCandidates(FeatureBranch& branch, cudaStream_t stream,
                              const RuntimeScaleConfig& policy) {
    // First collect candidate counts from both A and B streams. Counts are tiny; the
    // candidate payloads are copied only after exact sizes are known.
    std::vector<int> counts(branch.harris_levels.size(), 0);
    for (std::size_t i = 0; i < branch.harris_levels.size(); ++i) {
        auto& level = branch.harris_levels[i];
        STITCH_CUDA_CHECK(cudaMemcpyAsync(&counts[i], level.candidate_count.data(), sizeof(int),
                                           cudaMemcpyDeviceToHost, stream));
    }
    STITCH_CUDA_CHECK(cudaStreamSynchronize(stream));
    for (std::size_t i = 0; i < branch.harris_levels.size(); ++i) {
        auto& level = branch.harris_levels[i];
        level.host_candidate_count = std::clamp(counts[i], 0, level.width * level.height);
        level.host_candidates.resize(static_cast<std::size_t>(level.host_candidate_count));
        if (level.host_candidate_count > 0) {
            STITCH_CUDA_CHECK(cudaMemcpyAsync(level.host_candidates.data(), level.candidates.data(),
                static_cast<std::size_t>(level.host_candidate_count) * sizeof(DeviceCandidate),
                cudaMemcpyDeviceToHost, stream));
        }
    }
    STITCH_CUDA_CHECK(cudaStreamSynchronize(stream));

    const int max_cell = policy.max_features_per_cell;
    branch.selected_keypoints.clear();
    branch.selected_keypoints.reserve(static_cast<std::size_t>(policy.max_features_total));
    for (const auto& level : branch.harris_levels) {
        const std::size_t start = branch.selected_keypoints.size();
        std::vector<Keypoint> level_points;
        selectCandidatesForLevel(level, max_cell, level_points);
        branch.selected_keypoints.insert(branch.selected_keypoints.end(), level_points.begin(), level_points.end());
        (void)start;
    }

    // Preserve V0's global response ordering and greedy cross-scale duplicate filter.
    std::sort(branch.selected_keypoints.begin(), branch.selected_keypoints.end(),
        [](const Keypoint& a, const Keypoint& b) {
            if (a.response != b.response) return a.response > b.response;
            return a.scale < b.scale;
        });
    std::vector<Keypoint> selected;
    selected.reserve(std::min<std::size_t>(branch.selected_keypoints.size(),
                                           static_cast<std::size_t>(policy.max_features_total)));
    for (const Keypoint& candidate : branch.selected_keypoints) {
        bool duplicate = false;
        for (const Keypoint& kept : selected) {
            const float ratio = std::max(candidate.scale, kept.scale) /
                                std::max(1e-6f, std::min(candidate.scale, kept.scale));
            if (ratio > 1.55f) continue;
            const float radius = std::min(candidate.scale, kept.scale);
            const float dx = candidate.x - kept.x, dy = candidate.y - kept.y;
            if (dx * dx + dy * dy < radius * radius) { duplicate = true; break; }
        }
        if (!duplicate) selected.push_back(candidate);
        if (selected.size() >= static_cast<std::size_t>(policy.max_features_total)) break;
    }
    branch.selected_keypoints.swap(selected);
}

// Stable device-side compaction keeps only descriptors accepted by V0's
// descriptor validity checks. CUB DeviceSelect preserves the input order, so
// match indices remain aligned with the host-side keypoint metadata.
struct IsValidDeviceFeature {
    __host__ __device__ bool operator()(const DeviceFeature& feature) const {
        return feature.valid != 0;
    }
};

__global__ void mapFeaturesToNativeKernel(DeviceFeature* features, int count,
                                          float scale_x, float scale_y,
                                          float scale_support) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    features[i].x = (features[i].x + 0.5f) * scale_x - 0.5f;
    features[i].y = (features[i].y + 0.5f) * scale_y - 0.5f;
    features[i].scale *= scale_support;
}

// -----------------------------------------------------------------------------
// Stage 3: SIFT-like orientation, 4x4x8 descriptor and RootSIFT normalization.
// One CUDA thread handles one keypoint in this intentionally straightforward V1.
// -----------------------------------------------------------------------------
__global__ void describeKeypointsKernel(const float* gray, int width, int height,
                                        const DeviceKeypoint* keypoints, int count,
                                        DeviceFeature* features) {
    const int id = blockIdx.x * blockDim.x + threadIdx.x;
    if (id >= count) return;
    DeviceFeature feature{};
    const DeviceKeypoint kp = keypoints[id];
    feature.x = kp.x; feature.y = kp.y; feature.response = kp.response;
    feature.scale = fminf(fmaxf(kp.scale, 1.0f), 4.0f);
    feature.octave = kp.octave;
    feature.keypoint_id = id;
    feature.valid = 0;
    // Write a deterministic invalid record before any early return. The host
    // later compacts only valid descriptors after copying the result array.
    features[id] = feature;

    const float scale = feature.scale;
    const float radius = 8.0f * scale;
    const float sigma = 5.0f * scale;
    const float inv2sigma2 = 1.0f / (2.0f * sigma * sigma);
    const int samples = static_cast<int>(ceilf(radius / scale));
    float hist[36] = {};
    for (int iy = -samples; iy <= samples; ++iy) {
        for (int ix = -samples; ix <= samples; ++ix) {
            const float dx = ix * scale, dy = iy * scale;
            const float x = kp.x + dx, y = kp.y + dy;
            if (x < 1.0f + scale || y < 1.0f + scale ||
                x >= width - 1.0f - scale || y >= height - 1.0f - scale) continue;
            const float gx = grayGradX(gray, width, height, x, y, scale);
            const float gy = grayGradY(gray, width, height, x, y, scale);
            const float magnitude = hypotf(gx, gy) * expf(-(dx * dx + dy * dy) * inv2sigma2);
            float angle = atan2f(gy, gx);
            if (angle < 0.0f) angle += kTwoPi;
            const float bin = angle * (36.0f / kTwoPi);
            const int b0 = static_cast<int>(floorf(bin)) % 36;
            const int b1 = (b0 + 1) % 36;
            const float t = bin - floorf(bin);
            hist[b0] += magnitude * (1.0f - t);
            hist[b1] += magnitude * t;
        }
    }
    float smooth[36];
    for (int pass = 0; pass < 6; ++pass) {
        for (int i = 0; i < 36; ++i)
            smooth[i] = 0.25f * hist[(i + 35) % 36] + 0.50f * hist[i] + 0.25f * hist[(i + 1) % 36];
        for (int i = 0; i < 36; ++i) hist[i] = smooth[i];
    }
    float maximum = 0.0f;
    int best_bin = -1;
    for (int i = 0; i < 36; ++i) {
        if (hist[i] > maximum) { maximum = hist[i]; best_bin = i; }
    }
    if (!(maximum > 1e-10f) || best_bin < 0 || !isfinite(maximum)) return;

    // V0 keeps one dominant orientation. It orders local peaks by strength then angle;
    // the highest histogram bin is the deterministic fallback when there is no peak.
    int chosen = -1;
    float chosen_strength = -1.0f;
    for (int i = 0; i < 36; ++i) {
        const float left = hist[(i + 35) % 36];
        const float center = hist[i];
        const float right = hist[(i + 1) % 36];
        const bool local = center >= left && center >= right && (center > left || center > right);
        if (local && center >= 0.80f * maximum && center > chosen_strength) {
            chosen = i; chosen_strength = center;
        }
    }
    if (chosen < 0) chosen = best_bin;
    const float left = hist[(chosen + 35) % 36];
    const float center = hist[chosen];
    const float right = hist[(chosen + 1) % 36];
    const float denominator = left - 2.0f * center + right;
    const float offset = fabsf(denominator) > 1e-8f
        ? fminf(0.5f, fmaxf(-0.5f, 0.5f * (left - right) / denominator)) : 0.0f;
    float orientation = fmodf((chosen + offset) * (kTwoPi / 36.0f) + kTwoPi, kTwoPi);
    feature.angle = orientation;

    constexpr float kSqrt2 = 1.41421356237f;
    const float border = (kSqrt2 * 7.5f + 1.0f) * scale + 1.0f;
    if (kp.x < border || kp.y < border || kp.x >= width - border || kp.y >= height - border) return;

    float descriptor[128] = {};
    const float cosine = cosf(orientation), sine = sinf(orientation);
    const float sigma_desc = 8.0f * scale;
    const float inv_desc = 1.0f / (2.0f * sigma_desc * sigma_desc);
    for (int sy = 0; sy < 16; ++sy) {
        for (int sx = 0; sx < 16; ++sx) {
            const float px = (sx - 7.5f) * scale;
            const float py = (sy - 7.5f) * scale;
            const float rx = px * cosine - py * sine;
            const float ry = px * sine + py * cosine;
            const float x = kp.x + rx, y = kp.y + ry;
            if (x < scale + 1.0f || y < scale + 1.0f ||
                x >= width - scale - 1.0f || y >= height - scale - 1.0f) continue;
            const float gx = grayGradX(gray, width, height, x, y, scale);
            const float gy = grayGradY(gray, width, height, x, y, scale);
            const float magnitude = hypotf(gx, gy) * expf(-(rx * rx + ry * ry) * inv_desc);
            float theta = atan2f(gy, gx) - orientation;
            while (theta < 0.0f) theta += kTwoPi;
            while (theta >= kTwoPi) theta -= kTwoPi;
            const float obin = theta * (8.0f / kTwoPi);
            const int o0 = static_cast<int>(floorf(obin)) % 8;
            const int o1 = (o0 + 1) % 8;
            const float ot = obin - floorf(obin);
            const float cbin = (rx / scale + 8.0f) / 4.0f - 0.5f;
            const float rbin = (ry / scale + 8.0f) / 4.0f - 0.5f;
            const int c0 = static_cast<int>(floorf(cbin));
            const int r0 = static_cast<int>(floorf(rbin));
            const float ct = cbin - c0, rt = rbin - r0;
            for (int dr = 0; dr <= 1; ++dr) {
                for (int dc = 0; dc <= 1; ++dc) {
                    const int rr = r0 + dr, cc = c0 + dc;
                    if (rr < 0 || rr >= 4 || cc < 0 || cc >= 4) continue;
                    const float sw = (dr ? rt : 1.0f - rt) * (dc ? ct : 1.0f - ct);
                    const int base = (rr * 4 + cc) * 8;
                    descriptor[base + o0] += magnitude * sw * (1.0f - ot);
                    descriptor[base + o1] += magnitude * sw * ot;
                }
            }
        }
    }

    double l1 = 0.0;
    for (int i = 0; i < 128; ++i) l1 += fmaxf(0.0f, descriptor[i]);
    if (!(l1 > 1e-12) || !isfinite(l1)) return;
    double l2sq = 0.0;
    for (int i = 0; i < 128; ++i) {
        descriptor[i] = sqrtf(static_cast<float>(fmaxf(0.0f, descriptor[i]) / l1));
        l2sq += static_cast<double>(descriptor[i]) * descriptor[i];
    }
    const double l2 = sqrt(l2sq);
    if (!(l2 > 1e-12) || !isfinite(l2)) return;
    for (int i = 0; i < 128; ++i) feature.descriptor[i] = static_cast<float>(descriptor[i] / l2);
    feature.valid = 1;
    features[id] = feature;
}

// -----------------------------------------------------------------------------
// Stage 4: brute-force squared-L2 matching, nearest two in both directions,
// Lowe ratio and mutual cross-check. Sorting and duplicate bookkeeping are host-side.
// -----------------------------------------------------------------------------
__global__ void pairwiseDistanceKernel(const DeviceFeature* a, int na,
                                       const DeviceFeature* b, int nb,
                                       float* distances, unsigned long long* scale_rejected) {
    const int pair = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = na * nb;
    if (pair >= total) return;
    const int i = pair / nb, j = pair % nb;
    const float sa = fmaxf(a[i].scale, 1e-6f);
    const float sb = fmaxf(b[j].scale, 1e-6f);
    const float scale_ratio = fmaxf(sa, sb) / fminf(sa, sb);
    if (!a[i].valid || !b[j].valid || scale_ratio > Config::max_match_scale_ratio) {
        distances[pair] = CUDART_INF_F;
        if (scale_ratio > Config::max_match_scale_ratio) atomicAdd(scale_rejected, 1ULL);
        return;
    }
    // CPU V0 accumulates squared L2 in double precision before returning float.
    double sum = 0.0;
    for (int k = 0; k < 128; ++k) {
        const double diff = static_cast<double>(a[i].descriptor[k]) -
                            static_cast<double>(b[j].descriptor[k]);
        sum += diff * diff;
    }
    const double max_d2 = static_cast<double>(Config::max_descriptor_distance) *
                          Config::max_descriptor_distance;
    distances[pair] = sum <= max_d2 ? static_cast<float>(sum) : CUDART_INF_F;
}

__global__ void nearestTwoKernel(const float* distances, int na, int nb,
                                 DeviceNearest* nearest, int reverse) {
    const int query = blockIdx.x * blockDim.x + threadIdx.x;
    const int query_count = reverse ? nb : na;
    const int candidate_count = reverse ? na : nb;
    if (query >= query_count) return;
    DeviceNearest best{-1, CUDART_INF_F, -1, CUDART_INF_F, 0};
    for (int j = 0; j < candidate_count; ++j) {
        const float d = reverse ? distances[static_cast<std::size_t>(j) * nb + query]
                                : distances[static_cast<std::size_t>(query) * nb + j];
        if (!isfinite(d)) continue;
        if (d < best.best_squared) {
            best.second_squared = best.best_squared;
            best.second_index = best.best_index;
            best.best_squared = d;
            best.best_index = j;
        } else if (d < best.second_squared) {
            best.second_squared = d;
            best.second_index = j;
        }
    }
    const float max_d2 = Config::max_descriptor_distance * Config::max_descriptor_distance;
    const float second = isfinite(best.second_squared) ? best.second_squared : max_d2;
    const float ratio2 = Config::ratio_threshold * Config::ratio_threshold;
    best.ratio_pass = (best.best_index >= 0 && best.best_squared < ratio2 * second) ? 1 : 0;
    nearest[query] = best;
}

__global__ void ratioMutualKernel(const DeviceNearest* forward,
                                  const DeviceNearest* reverse,
                                  DeviceMatch* output, int na, int nb) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= na) return;
    DeviceMatch match{-1, -1, 0.0f, 1.0f, 0, 0, 0, 0};
    const DeviceNearest f = forward[i];
    if (f.best_index < 0 || !f.ratio_pass) { output[i] = match; return; }
    match.forward_ratio_pass = 1;
    const int j = f.best_index;
    if (j < 0 || j >= nb) { output[i] = match; return; }
    const DeviceNearest r = reverse[j];
    match.reverse_ratio_pass = r.ratio_pass;
    if (Config::mutual_cross_check && (r.best_index != i || !r.ratio_pass)) {
        output[i] = match; return;
    }
    match.index_a = i;
    match.index_b = j;
    match.distance = sqrtf(fmaxf(0.0f, f.best_squared));
    const float max_d2 = Config::max_descriptor_distance * Config::max_descriptor_distance;
    const float second = isfinite(f.second_squared) ? f.second_squared : max_d2;
    match.ratio = sqrtf(fmaxf(0.0f, f.best_squared) / fmaxf(1e-12f, second));
    match.mutual_pass = 1;
    match.valid = 1;
    output[i] = match;
}

// -----------------------------------------------------------------------------
// Stage 5: normalized four-point DLT and RANSAC scoring on GPU.
// The host creates the deterministic PROSAC-like sample schedule and applies the
// early-stop decision in iteration order. Each hypothesis fit and its symmetric
// transfer-error scoring are performed by a CUDA thread.
// -----------------------------------------------------------------------------
__device__ bool normalizePointSetDevice(const DevicePoint* points,
                                        const int* indices, int count, bool source_b,
                                        double& cx, double& cy, double& scale) {
    cx = cy = 0.0;
    for (int i = 0; i < count; ++i) {
        const DevicePoint p = points[indices ? indices[i] : i];
        cx += source_b ? p.bx : p.ax;
        cy += source_b ? p.by : p.ay;
    }
    cx /= count; cy /= count;
    double mean_distance = 0.0;
    for (int i = 0; i < count; ++i) {
        const DevicePoint p = points[indices ? indices[i] : i];
        const double x = (source_b ? p.bx : p.ax) - cx;
        const double y = (source_b ? p.by : p.ay) - cy;
        mean_distance += sqrt(x * x + y * y);
    }
    mean_distance /= count;
    if (!(mean_distance >= 1e-9) || !isfinite(mean_distance)) return false;
    scale = sqrt(2.0) / mean_distance;
    return isfinite(scale) && scale > 0.0;
}

__device__ bool smallestEigenvector9Device(double* matrix, double* eigenvector) {
    double vectors[81];
    for (int r = 0; r < 9; ++r)
        for (int c = 0; c < 9; ++c)
            vectors[r * 9 + c] = (r == c) ? 1.0 : 0.0;
    for (int iteration = 0; iteration < 2000; ++iteration) {
        int p = 0, q = 1;
        double largest = 0.0;
        for (int r = 0; r < 9; ++r) {
            for (int c = r + 1; c < 9; ++c) {
                const double value = fabs(matrix[r * 9 + c]);
                if (value > largest) { largest = value; p = r; q = c; }
            }
        }
        if (largest < 1e-13) break;
        const double app = matrix[p * 9 + p];
        const double aqq = matrix[q * 9 + q];
        const double apq = matrix[p * 9 + q];
        if (fabs(apq) < 1e-18) continue;
        const double tau = (aqq - app) / (2.0 * apq);
        const double t = (tau >= 0.0 ? 1.0 : -1.0) / (fabs(tau) + sqrt(1.0 + tau * tau));
        const double cosine = 1.0 / sqrt(1.0 + t * t);
        const double sine = t * cosine;
        for (int k = 0; k < 9; ++k) {
            if (k == p || k == q) continue;
            const double akp = matrix[k * 9 + p];
            const double akq = matrix[k * 9 + q];
            matrix[k * 9 + p] = matrix[p * 9 + k] = cosine * akp - sine * akq;
            matrix[k * 9 + q] = matrix[q * 9 + k] = sine * akp + cosine * akq;
        }
        matrix[p * 9 + p] = app - t * apq;
        matrix[q * 9 + q] = aqq + t * apq;
        matrix[p * 9 + q] = matrix[q * 9 + p] = 0.0;
        for (int k = 0; k < 9; ++k) {
            const double vkp = vectors[k * 9 + p];
            const double vkq = vectors[k * 9 + q];
            vectors[k * 9 + p] = cosine * vkp - sine * vkq;
            vectors[k * 9 + q] = sine * vkp + cosine * vkq;
        }
    }
    int smallest = 0;
    for (int i = 1; i < 9; ++i)
        if (matrix[i * 9 + i] < matrix[smallest * 9 + smallest]) smallest = i;
    double norm2 = 0.0;
    for (int i = 0; i < 9; ++i) {
        eigenvector[i] = vectors[i * 9 + smallest];
        norm2 += eigenvector[i] * eigenvector[i];
    }
    const double norm = sqrt(norm2);
    if (!(norm > 1e-12) || !isfinite(norm)) return false;
    for (int i = 0; i < 9; ++i) eigenvector[i] /= norm;
    return true;
}

__device__ void multiply3Device(const double* a, const double* b, double* c) {
    for (int r = 0; r < 3; ++r)
        for (int col = 0; col < 3; ++col) {
            c[r * 3 + col] = 0.0;
            for (int k = 0; k < 3; ++k) c[r * 3 + col] += a[r * 3 + k] * b[k * 3 + col];
        }
}

__device__ bool invert3Device(const double* m, double* inverse) {
    const double a=m[0], b=m[1], c=m[2], d=m[3], e=m[4], f=m[5], g=m[6], h=m[7], i=m[8];
    const double det = a*(e*i-f*h)-b*(d*i-f*g)+c*(d*h-e*g);
    if (!isfinite(det) || fabs(det) < 1e-14) return false;
    const double s = 1.0 / det;
    inverse[0]=(e*i-f*h)*s; inverse[1]=(c*h-b*i)*s; inverse[2]=(b*f-c*e)*s;
    inverse[3]=(f*g-d*i)*s; inverse[4]=(a*i-c*g)*s; inverse[5]=(c*d-a*f)*s;
    inverse[6]=(d*h-e*g)*s; inverse[7]=(b*g-a*h)*s; inverse[8]=(a*e-b*d)*s;
    return true;
}

__device__ bool fitNormalizedDltDevice(const DevicePoint* points,
                                       const int* indices, int count, double* h) {
    double cxs, cys, ss, cxd, cyd, sd;
    if (!normalizePointSetDevice(points, indices, count, true, cxs, cys, ss) ||
        !normalizePointSetDevice(points, indices, count, false, cxd, cyd, sd)) return false;
    double ata[81];
    for (int i = 0; i < 81; ++i) ata[i] = 0.0;
    for (int n = 0; n < count; ++n) {
        const DevicePoint p = points[indices ? indices[n] : n];
        const double sx = (p.bx - cxs) * ss;
        const double sy = (p.by - cys) * ss;
        const double dx = (p.ax - cxd) * sd;
        const double dy = (p.ay - cyd) * sd;
        const double row_u[9] = {-sx,-sy,-1.0,0.0,0.0,0.0,dx*sx,dx*sy,dx};
        const double row_v[9] = {0.0,0.0,0.0,-sx,-sy,-1.0,dy*sx,dy*sy,dy};
        for (int r = 0; r < 9; ++r) {
            for (int c = 0; c < 9; ++c) {
                ata[r * 9 + c] += row_u[r] * row_u[c] + row_v[r] * row_v[c];
            }
        }
    }
    double eigen[9];
    if (!smallestEigenvector9Device(ata, eigen)) return false;
    const double hn[9] = {eigen[0],eigen[1],eigen[2],eigen[3],eigen[4],eigen[5],eigen[6],eigen[7],eigen[8]};
    const double inv_dst[9] = {1.0/sd,0.0,cxd,0.0,1.0/sd,cyd,0.0,0.0,1.0};
    const double src_norm[9] = {ss,0.0,-ss*cxs,0.0,ss,-ss*cys,0.0,0.0,1.0};
    double temp[9];
    multiply3Device(hn, src_norm, temp);
    multiply3Device(inv_dst, temp, h);
    double scale = h[8];
    if (fabs(scale) < 1e-10) {
        double norm2 = 0.0;
        for (int i = 0; i < 9; ++i) norm2 += h[i] * h[i];
        scale = sqrt(norm2);
    }
    if (!isfinite(scale) || fabs(scale) < 1e-12) return false;
    for (int i = 0; i < 9; ++i) {
        h[i] /= scale;
        if (!isfinite(h[i])) return false;
    }
    return true;
}

__device__ __forceinline__ double transferErrorDevice(const double* h,
                                                       double x, double y,
                                                       double tx, double ty) {
    const double z = h[6] * x + h[7] * y + h[8];
    if (!isfinite(z) || fabs(z) < 1e-12) return 1e12;
    const double px = (h[0] * x + h[1] * y + h[2]) / z;
    const double py = (h[3] * x + h[4] * y + h[5]) / z;
    if (!isfinite(px) || !isfinite(py)) return 1e12;
    const double dx = px - tx, dy = py - ty;
    return sqrt(dx * dx + dy * dy);
}

__global__ void fitAndScoreHypothesesKernel(const DevicePoint* points, int point_count,
                                            const DeviceSample* samples, int sample_count,
                                            double threshold, DeviceHypothesis* results) {
    const int iteration = blockIdx.x * blockDim.x + threadIdx.x;
    if (iteration >= sample_count) return;
    DeviceHypothesis output{};
    output.valid = 0;
    output.inliers = 0;
    output.squared_error = 0.0;
    const DeviceSample sample = samples[iteration];
    if (!sample.valid) { results[iteration] = output; return; }
    double h[9], inverse[9];
    if (!fitNormalizedDltDevice(points, sample.index, 4, h) || !invert3Device(h, inverse)) {
        results[iteration] = output; return;
    }
    int count = 0;
    double sum = 0.0;
    for (int i = 0; i < point_count; ++i) {
        const DevicePoint p = points[i];
        const double ef = transferErrorDevice(h, p.bx, p.by, p.ax, p.ay);
        const double eb = transferErrorDevice(inverse, p.ax, p.ay, p.bx, p.by);
        const double error = sqrt(0.5 * (ef * ef + eb * eb));
        if (error <= threshold) { ++count; sum += error * error; }
    }
    for (int i = 0; i < 9; ++i) output.h[i] = h[i];
    output.inliers = count;
    output.squared_error = sum;
    output.valid = 1;
    results[iteration] = output;
}

__global__ void classifyHomographyInliersKernel(const DevicePoint* points, int count,
                                                const double* h, const double* inverse,
                                                double threshold, int* flags) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    const DevicePoint p = points[i];
    const double ef = transferErrorDevice(h, p.bx, p.by, p.ax, p.ay);
    const double eb = transferErrorDevice(inverse, p.ax, p.ay, p.bx, p.by);
    const double error = sqrt(0.5 * (ef * ef + eb * eb));
    flags[i] = (error <= threshold) ? 1 : 0;
}

__global__ void refitHomographyKernel(const DevicePoint* points, const int* inlier_indices,
                                      int inlier_count, double* output_h, int* success) {
    if (blockIdx.x != 0 || threadIdx.x != 0) return;
    *success = 0;
    double h[9];
    if (!fitNormalizedDltDevice(points, inlier_indices, inlier_count, h)) return;
    for (int i = 0; i < 9; ++i) output_h[i] = h[i];
    *success = 1;
}

// -----------------------------------------------------------------------------
// Stage 6: projective inverse warp, exposure gain, DP seam and multi-band blend.
// -----------------------------------------------------------------------------
__global__ void inverseWarpKernel(const std::uint8_t* src_a, int aw, int ah,
                                  const std::uint8_t* src_b, int bw, int bh,
                                  std::uint8_t* warped_a, std::uint8_t* warped_b,
                                  std::uint8_t* valid_a, std::uint8_t* valid_b,
                                  int canvas_w, int canvas_h,
                                  const double* canvas_to_a, const double* canvas_to_b) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= canvas_w * canvas_h) return;
    const int x = i % canvas_w, y = i / canvas_w;
    double za = canvas_to_a[6] * x + canvas_to_a[7] * y + canvas_to_a[8];
    double zb = canvas_to_b[6] * x + canvas_to_b[7] * y + canvas_to_b[8];
    double ax = 0.0, ay = 0.0, bx = 0.0, by = 0.0;
    bool va = false, vb = false;
    if (isfinite(za) && fabs(za) > 1e-12) {
        ax = (canvas_to_a[0] * x + canvas_to_a[1] * y + canvas_to_a[2]) / za;
        ay = (canvas_to_a[3] * x + canvas_to_a[4] * y + canvas_to_a[5]) / za;
        va = isfinite(ax) && isfinite(ay) && ax >= 0.0 && ay >= 0.0 && ax <= aw - 1.0 && ay <= ah - 1.0;
    }
    if (isfinite(zb) && fabs(zb) > 1e-12) {
        bx = (canvas_to_b[0] * x + canvas_to_b[1] * y + canvas_to_b[2]) / zb;
        by = (canvas_to_b[3] * x + canvas_to_b[4] * y + canvas_to_b[5]) / zb;
        vb = isfinite(bx) && isfinite(by) && bx >= 0.0 && by >= 0.0 && bx <= bw - 1.0 && by <= bh - 1.0;
    }
    valid_a[i] = va ? 1 : 0;
    valid_b[i] = vb ? 1 : 0;
    std::uint8_t* out_a = warped_a + static_cast<std::size_t>(i) * 3;
    std::uint8_t* out_b = warped_b + static_cast<std::size_t>(i) * 3;
    for (int c = 0; c < 3; ++c) { out_a[c] = 0; out_b[c] = 0; }
    if (va) {
        const int x0 = static_cast<int>(floor(ax)), y0 = static_cast<int>(floor(ay));
        const int x1 = min(x0 + 1, aw - 1), y1 = min(y0 + 1, ah - 1);
        const double dx = ax - x0, dy = ay - y0;
        const std::uint8_t* p00 = src_a + (static_cast<std::size_t>(y0) * aw + x0) * 3;
        const std::uint8_t* p10 = src_a + (static_cast<std::size_t>(y0) * aw + x1) * 3;
        const std::uint8_t* p01 = src_a + (static_cast<std::size_t>(y1) * aw + x0) * 3;
        const std::uint8_t* p11 = src_a + (static_cast<std::size_t>(y1) * aw + x1) * 3;
        for (int c = 0; c < 3; ++c) {
            const double top = (1.0 - dx) * p00[c] + dx * p10[c];
            const double bottom = (1.0 - dx) * p01[c] + dx * p11[c];
            out_a[c] = static_cast<std::uint8_t>(clampInt(static_cast<int>(round((1.0 - dy) * top + dy * bottom)), 0, 255));
        }
    }
    if (vb) {
        const int x0 = static_cast<int>(floor(bx)), y0 = static_cast<int>(floor(by));
        const int x1 = min(x0 + 1, bw - 1), y1 = min(y0 + 1, bh - 1);
        const double dx = bx - x0, dy = by - y0;
        const std::uint8_t* p00 = src_b + (static_cast<std::size_t>(y0) * bw + x0) * 3;
        const std::uint8_t* p10 = src_b + (static_cast<std::size_t>(y0) * bw + x1) * 3;
        const std::uint8_t* p01 = src_b + (static_cast<std::size_t>(y1) * bw + x0) * 3;
        const std::uint8_t* p11 = src_b + (static_cast<std::size_t>(y1) * bw + x1) * 3;
        for (int c = 0; c < 3; ++c) {
            const double top = (1.0 - dx) * p00[c] + dx * p10[c];
            const double bottom = (1.0 - dx) * p01[c] + dx * p11[c];
            out_b[c] = static_cast<std::uint8_t>(clampInt(static_cast<int>(round((1.0 - dy) * top + dy * bottom)), 0, 255));
        }
    }
}

__global__ void collectExposureRatiosKernel(const std::uint8_t* a, const std::uint8_t* b,
                                            const std::uint8_t* valid_a, const std::uint8_t* valid_b,
                                            int width, int height, float* ratios, int sample_w, int sample_h) {
    const int s = blockIdx.x * blockDim.x + threadIdx.x;
    if (s >= sample_w * sample_h) return;
    const int x = 2 + (s % sample_w) * 6;
    const int y = 2 + (s / sample_w) * 6;
    if (x >= width || y >= height) { ratios[s] = CUDART_NAN_F; return; }
    const int i = y * width + x;
    if (!valid_a[i] || !valid_b[i]) { ratios[s] = CUDART_NAN_F; return; }
    const std::uint8_t* pa = a + static_cast<std::size_t>(i) * 3;
    const std::uint8_t* pb = b + static_cast<std::size_t>(i) * 3;
    const float la = 0.299f * pa[0] + 0.587f * pa[1] + 0.114f * pa[2];
    const float lb = 0.299f * pb[0] + 0.587f * pb[1] + 0.114f * pb[2];
    const float colour_distance = (abs(static_cast<int>(pa[0]) - static_cast<int>(pb[0])) +
                                   abs(static_cast<int>(pa[1]) - static_cast<int>(pb[1])) +
                                   abs(static_cast<int>(pa[2]) - static_cast<int>(pb[2]))) / 3.0f;
    if (la < 25.0f || la > 230.0f || lb < 25.0f || lb > 230.0f || colour_distance > 32.0f) {
        ratios[s] = CUDART_NAN_F; return;
    }
    ratios[s] = la / fmaxf(lb, 1.0f);
}

__global__ void applyExposureGainKernel(std::uint8_t* image, const std::uint8_t* mask,
                                        int count, float gain) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count || !mask[i] || fabsf(gain - 1.0f) < 1e-4f) return;
    std::uint8_t* p = image + static_cast<std::size_t>(i) * 3;
    for (int c = 0; c < 3; ++c)
        p[c] = static_cast<std::uint8_t>(clampInt(static_cast<int>(roundf(p[c] * gain)), 0, 255));
}

__global__ void seamGrayKernel(const std::uint8_t* image, float* gray, int count) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    const std::uint8_t* p = image + static_cast<std::size_t>(i) * 3;
    gray[i] = 0.299f * p[0] + 0.587f * p[1] + 0.114f * p[2];
}

__global__ void seamGradientFromGrayKernel(const float* gray, float* gx, float* gy,
                                           int width, int height) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= width * height) return;
    const int x = i % width, y = i / width;
    if (x <= 0 || y <= 0 || x >= width - 1 || y >= height - 1) {
        gx[i] = gy[i] = 0.0f;
    } else {
        gx[i] = 0.5f * (gray[i + 1] - gray[i - 1]);
        gy[i] = 0.5f * (gray[i + width] - gray[i - width]);
    }
}

__global__ void rowOverlapBoundsKernel(const std::uint8_t* va, const std::uint8_t* vb,
                                       int width, int height, int* row_min, int* row_max) {
    const int y = blockIdx.x * blockDim.x + threadIdx.x;
    if (y >= height) return;
    int lo = width, hi = -1;
    for (int x = 0; x < width; ++x) {
        const int i = y * width + x;
        if (va[i] && vb[i]) { lo = min(lo, x); hi = max(hi, x); }
    }
    row_min[y] = lo;
    row_max[y] = hi;
}

__global__ void seamEnergyKernel(const std::uint8_t* a, const std::uint8_t* b,
                                 const std::uint8_t* va, const std::uint8_t* vb,
                                 const float* gxa, const float* gya,
                                 const float* gxb, const float* gyb,
                                 const int* row_min, const int* row_max,
                                 float* energy, int width, int height) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= width * height) return;
    if (!va[i] || !vb[i]) { energy[i] = static_cast<float>(Config::seam_invalid_overlap_penalty); return; }
    const int x = i % width, y = i / width;
    const std::uint8_t* pa = a + static_cast<std::size_t>(i) * 3;
    const std::uint8_t* pb = b + static_cast<std::size_t>(i) * 3;
    const float colour = (abs(static_cast<int>(pa[0])-static_cast<int>(pb[0])) +
                          abs(static_cast<int>(pa[1])-static_cast<int>(pb[1])) +
                          abs(static_cast<int>(pa[2])-static_cast<int>(pb[2]))) / 3.0f;
    const float grad_diff = fabsf(gxa[i] - gxb[i]) + fabsf(gya[i] - gyb[i]);
    const float edge = fabsf(gxa[i]) + fabsf(gya[i]) + fabsf(gxb[i]) + fabsf(gyb[i]);
    const int distance_to_edge = min(x - row_min[y], row_max[y] - x);
    const float boundary = 8.0f / (distance_to_edge + 4.0f);
    energy[i] = colour + 0.22f * grad_diff + 0.018f * edge + boundary;
}

__global__ void seamDynamicProgrammingKernel(const float* energy,
                                              const int* row_min, const int* row_max,
                                              int min_y, int max_y, int min_x, int roi_width,
                                              double* cost_a, double* cost_b,
                                              double* final_cost, signed char* backtrack,
                                              int width) {
    if (blockIdx.x != 0) return;
    double* previous = cost_a;
    double* current = cost_b;
    for (int ry = 0; ry <= max_y - min_y; ++ry) {
        const int y = min_y + ry;
        const int row_l = row_min[y], row_r = row_max[y];
        for (int rx = threadIdx.x; rx < roi_width; rx += blockDim.x) {
            if (row_r < row_l) {
                current[rx] = (ry == 0) ? CUDART_INF : previous[rx];
                if (ry > 0) backtrack[static_cast<std::size_t>(ry) * roi_width + rx] = 0;
                continue;
            }
            const int x = min_x + rx;
            if (x < row_l || x > row_r) { current[rx] = CUDART_INF; continue; }
            const double e = energy[y * width + x];
            // V0 skips invalid overlap pixels entirely (their DP cost remains +inf).
            // Do not treat the large energy sentinel as a valid path cost.
            if (e >= static_cast<double>(Config::seam_invalid_overlap_penalty)) {
                current[rx] = CUDART_INF;
                if (ry > 0) backtrack[static_cast<std::size_t>(ry) * roi_width + rx] = 0;
                continue;
            }
            if (ry == 0) { current[rx] = e; continue; }
            double best = CUDART_INF;
            int best_dx = 0;
            for (int dx = -2; dx <= 2; ++dx) {
                const int px = rx + dx;
                if (px < 0 || px >= roi_width) continue;
                const double candidate = previous[px] + 0.20 * abs(dx);
                if (candidate < best) { best = candidate; best_dx = dx; }
            }
            current[rx] = isfinite(best) ? e + best : CUDART_INF;
            backtrack[static_cast<std::size_t>(ry) * roi_width + rx] = static_cast<signed char>(best_dx);
        }
        __syncthreads();
        double* swap = previous; previous = current; current = swap;
        __syncthreads();
    }
    for (int rx = threadIdx.x; rx < roi_width; rx += blockDim.x) final_cost[rx] = previous[rx];
}

__global__ void seamBacktrackKernel(const double* final_cost, const signed char* backtrack,
                                    int min_y, int max_y, int min_x, int roi_width,
                                    int width, int height, int* seam) {
    if (blockIdx.x != 0 || threadIdx.x != 0) return;
    for (int y = 0; y < height; ++y) seam[y] = width / 2;
    if (max_y < min_y || roi_width <= 0) return;
    int end = 0;
    for (int x = 1; x < roi_width; ++x)
        if (final_cost[x] < final_cost[end]) end = x;
    if (!isfinite(final_cost[end])) return;
    int rx = end;
    for (int ry = max_y - min_y; ry >= 0; --ry) {
        seam[min_y + ry] = min_x + rx;
        if (ry > 0) {
            const int dx = backtrack[static_cast<std::size_t>(ry) * roi_width + rx];
            rx = clampInt(rx + dx, 0, roi_width - 1);
        }
    }
    for (int y = 0; y < min_y; ++y) seam[y] = seam[min_y];
    for (int y = max_y + 1; y < height; ++y) seam[y] = seam[max_y];
}

__global__ void seamMedianKernel(const int* input, int* output, int height,
                                 int min_y, int max_y) {
    const int y = blockIdx.x * blockDim.x + threadIdx.x;
    if (y >= height) return;
    // Match V0: smooth only the interior rows of the valid overlap interval.
    if (y < min_y + 2 || y > max_y - 2) { output[y] = input[y]; return; }
    int v[5] = {input[y-2], input[y-1], input[y], input[y+1], input[y+2]};
    for (int i = 0; i < 5; ++i)
        for (int j = i + 1; j < 5; ++j)
            if (v[j] < v[i]) { const int t = v[i]; v[i] = v[j]; v[j] = t; }
    output[y] = v[2];
}

__global__ void composePanoramaKernel(const std::uint8_t* a, const std::uint8_t* b,
                                      const std::uint8_t* va, const std::uint8_t* vb,
                                      const int* seam, std::uint8_t* panorama,
                                      int width, int height) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= width * height) return;
    const int x = i % width, y = i / width;
    const bool has_a = va[i] != 0, has_b = vb[i] != 0;
    const std::uint8_t* src = nullptr;
    if (has_b && (!has_a || x > seam[y])) src = b + static_cast<std::size_t>(i) * 3;
    else if (has_a) src = a + static_cast<std::size_t>(i) * 3;
    std::uint8_t* dst = panorama + static_cast<std::size_t>(i) * 3;
    for (int c = 0; c < 3; ++c) dst[c] = src ? src[c] : 0;
}

__global__ void featherBlendPatchKernel(const std::uint8_t* a, const std::uint8_t* b,
                                        const std::uint8_t* va, const std::uint8_t* vb,
                                        const int* seam, std::uint8_t* patch,
                                        int full_width, int patch_x, int patch_y,
                                        int patch_width, int patch_height, int blend_radius) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= patch_width * patch_height) return;
    const int x = patch_x + i % patch_width;
    const int y = patch_y + i / patch_width;
    const int full_index = y * full_width + x;
    const bool has_a = va[full_index] != 0;
    const bool has_b = vb[full_index] != 0;
    const std::uint8_t* pa = has_a ? a + static_cast<std::size_t>(full_index) * 3 :
                             (has_b ? b + static_cast<std::size_t>(full_index) * 3 : nullptr);
    const std::uint8_t* pb = has_b ? b + static_cast<std::size_t>(full_index) * 3 :
                             (has_a ? a + static_cast<std::size_t>(full_index) * 3 : nullptr);
    float t = 0.0f;
    if (has_a && has_b) {
        const float safe_radius = static_cast<float>(max(1, blend_radius));
        const float signed_distance = static_cast<float>(x - seam[y]);
        t = fminf(1.0f, fmaxf(0.0f, 0.5f + signed_distance / (2.0f * safe_radius)));
        t = t * t * (3.0f - 2.0f * t);
    } else if (has_b) t = 1.0f;
    std::uint8_t* dst = patch + static_cast<std::size_t>(i) * 3;
    for (int c = 0; c < 3; ++c) {
        const float av = pa ? static_cast<float>(pa[c]) : 0.0f;
        const float bv = pb ? static_cast<float>(pb[c]) : av;
        dst[c] = static_cast<std::uint8_t>(clampInt(static_cast<int>(roundf(av * (1.0f - t) + bv * t)), 0, 255));
    }
}

__global__ void buildBlendPatchKernel(const std::uint8_t* a, const std::uint8_t* b,
                                      const std::uint8_t* va, const std::uint8_t* vb,
                                      const int* seam, float* base_a, float* base_b, float* mask,
                                      int full_width, int patch_x, int patch_width, int height,
                                      int blend_radius) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= patch_width * height) return;
    const int x = patch_x + i % patch_width, y = i / patch_width;
    const int full_i = y * full_width + x;
    const bool has_a = va[full_i] != 0, has_b = vb[full_i] != 0;
    const std::uint8_t* pa = has_a ? a + static_cast<std::size_t>(full_i) * 3 :
                             (has_b ? b + static_cast<std::size_t>(full_i) * 3 : nullptr);
    const std::uint8_t* pb = has_b ? b + static_cast<std::size_t>(full_i) * 3 :
                             (has_a ? a + static_cast<std::size_t>(full_i) * 3 : nullptr);
    for (int c = 0; c < 3; ++c) {
        base_a[static_cast<std::size_t>(i) * 3 + c] = pa ? static_cast<float>(pa[c]) : 0.0f;
        base_b[static_cast<std::size_t>(i) * 3 + c] = pb ? static_cast<float>(pb[c]) : 0.0f;
    }
    float t = 0.0f;
    if (has_a && has_b) {
        t = fminf(1.0f, fmaxf(0.0f, 0.5f + static_cast<float>(x - seam[y]) / (2.0f * blend_radius)));
        t = t * t * (3.0f - 2.0f * t);
    } else if (has_b) t = 1.0f;
    mask[i] = t;
}

__global__ void gaussianDownsampleFloatHorizontalKernel(const float* src, float* temp,
                                                        int width, int height, int channels) {
    const int index = blockIdx.x * blockDim.x + threadIdx.x;
    const int count = width * height * channels;
    if (index >= count) return;
    const int c = index % channels;
    const int pixel = index / channels;
    const int x = pixel % width, y = pixel / width;
    const float k[5] = {1.0f/16.0f,4.0f/16.0f,6.0f/16.0f,4.0f/16.0f,1.0f/16.0f};
    float sum = 0.0f;
    for (int t = -2; t <= 2; ++t) {
        const int xx = reflect101Device(x + t, width);
        sum += k[t + 2] * src[(static_cast<std::size_t>(y) * width + xx) * channels + c];
    }
    temp[index] = sum;
}

__global__ void gaussianDownsampleFloatVerticalKernel(const float* temp, float* output,
                                                      int width, int height, int out_w, int out_h,
                                                      int channels) {
    const int index = blockIdx.x * blockDim.x + threadIdx.x;
    const int count = out_w * out_h * channels;
    if (index >= count) return;
    const int c = index % channels;
    const int pixel = index / channels;
    const int x = pixel % out_w, y = pixel / out_w;
    const int sx = 2 * x, sy = 2 * y;
    const float k[5] = {1.0f/16.0f,4.0f/16.0f,6.0f/16.0f,4.0f/16.0f,1.0f/16.0f};
    float sum = 0.0f;
    for (int t = -2; t <= 2; ++t) {
        const int yy = reflect101Device(sy + t, height);
        sum += k[t + 2] * temp[(static_cast<std::size_t>(yy) * width + sx) * channels + c];
    }
    output[index] = sum;
}

__global__ void upsampleFloatKernel(const float* src, float* dst,
                                    int src_w, int src_h, int dst_w, int dst_h,
                                    int channels) {
    const int index = blockIdx.x * blockDim.x + threadIdx.x;
    const int count = dst_w * dst_h * channels;
    if (index >= count) return;
    const int c = index % channels;
    const int pixel = index / channels;
    const int x = pixel % dst_w, y = pixel / dst_w;
    const double sy = (y + 0.5) * static_cast<double>(src_h) / dst_h - 0.5;
    const double sx = (x + 0.5) * static_cast<double>(src_w) / dst_w - 0.5;
    const int y0u = static_cast<int>(floor(sy)), x0u = static_cast<int>(floor(sx));
    const int y0 = clampInt(y0u, 0, src_h - 1), y1 = clampInt(y0u + 1, 0, src_h - 1);
    const int x0 = clampInt(x0u, 0, src_w - 1), x1 = clampInt(x0u + 1, 0, src_w - 1);
    const float fy = static_cast<float>(fmin(1.0, fmax(0.0, sy - y0u)));
    const float fx = static_cast<float>(fmin(1.0, fmax(0.0, sx - x0u)));
    const float p00 = src[(static_cast<std::size_t>(y0) * src_w + x0) * channels + c];
    const float p10 = src[(static_cast<std::size_t>(y0) * src_w + x1) * channels + c];
    const float p01 = src[(static_cast<std::size_t>(y1) * src_w + x0) * channels + c];
    const float p11 = src[(static_cast<std::size_t>(y1) * src_w + x1) * channels + c];
    const float top = p00 * (1.0f - fx) + p10 * fx;
    const float bottom = p01 * (1.0f - fx) + p11 * fx;
    dst[index] = top * (1.0f - fy) + bottom * fy;
}

__global__ void laplacianKernel(const float* gaussian, const float* upsampled,
                                float* laplacian, int count) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) laplacian[i] = gaussian[i] - upsampled[i];
}

__global__ void blendCoarsestKernel(const float* ga, const float* gb, const float* mask,
                                    float* output, int pixels) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= pixels * 3) return;
    const int p = i / 3;
    const float t = mask[p];
    output[i] = ga[i] * (1.0f - t) + gb[i] * t;
}

__global__ void reconstructLevelKernel(const float* upsampled,
                                       const float* lap_a, const float* lap_b,
                                       const float* mask, float* output, int pixels) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= pixels * 3) return;
    const int p = i / 3;
    const float t = mask[p];
    output[i] = upsampled[i] + lap_a[i] * (1.0f - t) + lap_b[i] * t;
}

__global__ void floatToRgbKernel(const float* src, std::uint8_t* dst, int count) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    dst[i] = static_cast<std::uint8_t>(clampInt(static_cast<int>(roundf(src[i])), 0, 255));
}

__global__ void copyPatchKernel(const std::uint8_t* patch, std::uint8_t* panorama,
                                int patch_x, int patch_width, int full_width, int height) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= patch_width * height * 3) return;
    const int channel = i % 3;
    const int pixel = i / 3;
    const int x = pixel % patch_width, y = pixel / patch_width;
    const std::size_t dst = (static_cast<std::size_t>(y) * full_width + patch_x + x) * 3 + channel;
    panorama[dst] = patch[i];
}

struct DeviceBounds {
    int min_x, min_y, max_x, max_y;
    unsigned long long valid_count;
};

__global__ void initBoundsKernel(DeviceBounds* bounds, int width, int height) {
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        bounds->min_x = width; bounds->min_y = height;
        bounds->max_x = -1; bounds->max_y = -1;
        bounds->valid_count = 0;
    }
}

__global__ void reduceBoundsKernel(const std::uint8_t* va, const std::uint8_t* vb,
                                   DeviceBounds* bounds, int width, int height) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= width * height || (!va[i] && !vb[i])) return;
    const int x = i % width, y = i / width;
    atomicMin(&bounds->min_x, x); atomicMin(&bounds->min_y, y);
    atomicMax(&bounds->max_x, x); atomicMax(&bounds->max_y, y);
    atomicAdd(&bounds->valid_count, 1ULL);
}

__global__ void cropRgbKernel(const std::uint8_t* src, std::uint8_t* dst,
                              int full_width, int x0, int y0,
                              int crop_width, int crop_height) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= crop_width * crop_height * 3) return;
    const int c = i % 3;
    const int p = i / 3;
    const int x = p % crop_width, y = p / crop_width;
    dst[i] = src[(static_cast<std::size_t>(y0 + y) * full_width + x0 + x) * 3 + c];
}

// -----------------------------------------------------------------------------
// Host helpers
// -----------------------------------------------------------------------------
void checkImage(const Image& image, const char* label) {
    if (image.empty()) throw std::invalid_argument(std::string(label) + " image is empty or malformed.");
}

void resizeGeometry(const Image& input, int working_dimension, int& out_w, int& out_h, bool& area) {
    const int source_max = std::max(input.width, input.height);
    if (source_max == working_dimension) { out_w = input.width; out_h = input.height; area = false; return; }
    const double scale = static_cast<double>(working_dimension) / source_max;
    out_w = std::max(1, static_cast<int>(std::lround(input.width * scale)));
    out_h = std::max(1, static_cast<int>(std::lround(input.height * scale)));
    const double reduction = std::max(static_cast<double>(input.width) / out_w,
                                      static_cast<double>(input.height) / out_h);
    area = scale < 1.0 && reduction > 2.0 + 1e-9;
}

std::vector<float> makeGaussianWeights(int width, int height, int& radius) {
    const RuntimeScaleConfig policy = makeRuntimeScaleConfig(width, height);
    const double sigma = policy.preprocess_sigma_px;
    radius = std::clamp(static_cast<int>(std::ceil(3.0 * sigma)), 1, 5);
    std::vector<float> weights(static_cast<std::size_t>(2 * radius + 1), 0.0f);
    double sum = 0.0;
    for (int k = -radius; k <= radius; ++k) {
        const double value = std::exp(-(static_cast<double>(k) * k) / (2.0 * sigma * sigma));
        weights[static_cast<std::size_t>(k + radius)] = static_cast<float>(value);
        sum += value;
    }
    for (float& value : weights) value = static_cast<float>(value / sum);
    return weights;
}

void allocatePreprocess(FeatureBranch& branch) {
    const int count = branch.working_width * branch.working_height;
    branch.d_gray.resize(static_cast<std::size_t>(count));
    branch.d_preprocess_temp.resize(static_cast<std::size_t>(count));
    branch.d_preprocess_blurred.resize(static_cast<std::size_t>(count));
    int radius = 0;
    branch.host_gaussian_weights = makeGaussianWeights(branch.working_width, branch.working_height, radius);
    branch.pinned_gaussian_weights.resize(branch.host_gaussian_weights.size());
    std::copy(branch.host_gaussian_weights.begin(), branch.host_gaussian_weights.end(),
              branch.pinned_gaussian_weights.data());
    branch.d_gaussian_weights.resize(branch.host_gaussian_weights.size());
}

void enqueuePreprocess(FeatureBranch& branch, cudaStream_t stream) {
    const int count = branch.working_width * branch.working_height;
    int radius = 0;
    // Recreate the same radius from the already-created Gaussian weights.
    radius = static_cast<int>(branch.host_gaussian_weights.size() / 2);
    STITCH_CUDA_CHECK(cudaMemcpyAsync(branch.d_gaussian_weights.data(), branch.pinned_gaussian_weights.data(),
        branch.pinned_gaussian_weights.size() * sizeof(float), cudaMemcpyHostToDevice, stream));
    rgbToGrayKernel<<<(count + kThreads - 1) / kThreads, kThreads, 0, stream>>>(
        branch.d_working_rgb.data(), branch.d_gray.data(), count);
    STITCH_CUDA_CHECK_LAST_KERNEL();
    gaussianHorizontalKernel<<<(count + kThreads - 1) / kThreads, kThreads, 0, stream>>>(
        branch.d_gray.data(), branch.d_preprocess_temp.data(), branch.working_width,
        branch.working_height, branch.d_gaussian_weights.data(), radius);
    STITCH_CUDA_CHECK_LAST_KERNEL();
    gaussianVerticalKernel<<<(count + kThreads - 1) / kThreads, kThreads, 0, stream>>>(
        branch.d_preprocess_temp.data(), branch.d_preprocess_blurred.data(), branch.working_width,
        branch.working_height, branch.d_gaussian_weights.data(), radius);
    STITCH_CUDA_CHECK_LAST_KERNEL();
    STITCH_CUDA_CHECK(cudaMemcpyAsync(branch.d_gray.data(), branch.d_preprocess_blurred.data(),
        static_cast<std::size_t>(count) * sizeof(float), cudaMemcpyDeviceToDevice, stream));
}

void mapFeaturesToNative(std::vector<Feature>& features,
                         int native_width, int native_height,
                         int working_width, int working_height) {
    const double scale_support = std::sqrt((static_cast<double>(native_width) / working_width) *
                                           (static_cast<double>(native_height) / working_height));
    for (Feature& feature : features) {
        feature.keypoint.x = static_cast<float>((feature.keypoint.x + 0.5) *
            static_cast<double>(native_width) / working_width - 0.5);
        feature.keypoint.y = static_cast<float>((feature.keypoint.y + 0.5) *
            static_cast<double>(native_height) / working_height - 0.5);
        feature.keypoint.scale = static_cast<float>(feature.keypoint.scale * scale_support);
    }
}

void allocateDescriptorBuffers(FeatureBranch& branch) {
    const std::size_t count = branch.selected_keypoints.size();
    branch.feature_count = 0;
    branch.host_features.clear();
    branch.host_keypoints_for_upload.resize(count);
    if (count == 0) return;
    branch.d_keypoints.resize(count);
    branch.d_features.resize(count);
    branch.d_compact_features.resize(count);
    branch.d_selected_count.resize(1);
    STITCH_CUDA_CHECK(cub::DeviceSelect::If(nullptr, branch.select_temp_bytes,
        branch.d_features.data(), branch.d_compact_features.data(), branch.d_selected_count.data(),
        static_cast<int>(count), IsValidDeviceFeature{}, nullptr));
    branch.d_select_temp.resize(branch.select_temp_bytes);
    for (std::size_t i = 0; i < count; ++i) {
        const Keypoint& kp = branch.selected_keypoints[i];
        branch.host_keypoints_for_upload.data()[i] = {kp.x, kp.y, kp.response, kp.angle, kp.scale, kp.octave};
    }
}

void enqueueDescriptor(FeatureBranch& branch, cudaStream_t stream) {
    const std::size_t count = branch.selected_keypoints.size();
    branch.feature_count = 0;
    if (count == 0) return;
    STITCH_CUDA_CHECK(cudaMemcpyAsync(branch.d_keypoints.data(), branch.host_keypoints_for_upload.data(),
        count * sizeof(DeviceKeypoint), cudaMemcpyHostToDevice, stream));
    describeKeypointsKernel<<<(static_cast<int>(count) + kThreads - 1) / kThreads, kThreads, 0, stream>>>(
        branch.d_gray.data(), branch.working_width, branch.working_height,
        branch.d_keypoints.data(), static_cast<int>(count), branch.d_features.data());
    STITCH_CUDA_CHECK_LAST_KERNEL();
}

void enqueueDescriptorCompaction(FeatureBranch& branch, cudaStream_t stream) {
    const int input_count = static_cast<int>(branch.selected_keypoints.size());
    if (input_count <= 0) return;
    STITCH_CUDA_CHECK(cub::DeviceSelect::If(branch.d_select_temp.data(), branch.select_temp_bytes,
        branch.d_features.data(), branch.d_compact_features.data(), branch.d_selected_count.data(),
        input_count, IsValidDeviceFeature{}, stream));
}

void retrieveDescriptors(FeatureBranch& branch, cudaStream_t stream) {
    const int input_count = static_cast<int>(branch.selected_keypoints.size());
    branch.host_features.clear();
    branch.feature_count = 0;
    if (input_count <= 0) return;

    int selected_count = 0;
    STITCH_CUDA_CHECK(cudaMemcpyAsync(&selected_count, branch.d_selected_count.data(), sizeof(int),
        cudaMemcpyDeviceToHost, stream));
    STITCH_CUDA_CHECK(cudaStreamSynchronize(stream));
    branch.feature_count = std::max(0, std::min(input_count, selected_count));
    if (branch.feature_count == 0) return;

    const float sx = static_cast<float>(branch.native_width) / branch.working_width;
    const float sy = static_cast<float>(branch.native_height) / branch.working_height;
    const float scale_support = std::sqrt(sx * sy);
    mapFeaturesToNativeKernel<<<(branch.feature_count + kThreads - 1) / kThreads, kThreads, 0, stream>>>(
        branch.d_compact_features.data(), branch.feature_count, sx, sy, scale_support);
    STITCH_CUDA_CHECK_LAST_KERNEL();

    // Copy compact features for host-side spatial splitting and RANSAC scheduling.
    // The descriptors remain resident on the GPU and Matching consumes them there.
    PinnedHostBuffer<DeviceFeature> host(static_cast<std::size_t>(branch.feature_count));
    STITCH_CUDA_CHECK(cudaMemcpyAsync(host.data(), branch.d_compact_features.data(),
        host.size() * sizeof(DeviceFeature), cudaMemcpyDeviceToHost, stream));
    STITCH_CUDA_CHECK(cudaStreamSynchronize(stream));
    branch.host_features.reserve(host.size());
    for (std::size_t feature_index = 0; feature_index < host.size(); ++feature_index) {
        const DeviceFeature& item = host.data()[feature_index];
        Feature feature;
        feature.keypoint.x = item.x;
        feature.keypoint.y = item.y;
        feature.keypoint.response = item.response;
        feature.keypoint.angle = item.angle;
        feature.keypoint.scale = item.scale;
        feature.keypoint.octave = item.octave;
        feature.keypoint_id = item.keypoint_id;
        feature.orientation_variant = 0;
        for (int j = 0; j < 128; ++j)
            feature.descriptor.values[static_cast<std::size_t>(j)] = item.descriptor[j];
        branch.host_features.push_back(feature);
    }
}

std::vector<Match> gpuMatching(const FeatureBranch& branch_a,
                               const FeatureBranch& branch_b,
                               MatchingDiagnostics& diagnostics,
                               cudaStream_t stream) {
    diagnostics = {};
    const int na = branch_a.feature_count;
    const int nb = branch_b.feature_count;
    if (na < 2 || nb < 2) return {};
    if (na > 10000 || nb > 10000)
        throw std::runtime_error("CUDA matching safety limit exceeded (10000 features per image).");
    const std::size_t pair_count = static_cast<std::size_t>(na) * nb;
    const DeviceFeature* d_a = branch_a.d_compact_features.data();
    const DeviceFeature* d_b = branch_b.d_compact_features.data();
    DeviceBuffer<float> d_distances(pair_count);
    DeviceBuffer<unsigned long long> d_scale_rejected(1);
    DeviceBuffer<DeviceNearest> d_forward(static_cast<std::size_t>(na));
    DeviceBuffer<DeviceNearest> d_reverse(static_cast<std::size_t>(nb));
    DeviceBuffer<DeviceMatch> d_matches(static_cast<std::size_t>(na));
    STITCH_CUDA_CHECK(cudaMemsetAsync(d_scale_rejected.data(), 0, sizeof(unsigned long long), stream));
    const int pair_blocks = static_cast<int>((pair_count + kThreads - 1) / kThreads);
    pairwiseDistanceKernel<<<pair_blocks, kThreads, 0, stream>>>(
        d_a, na, d_b, nb, d_distances.data(), d_scale_rejected.data());
    STITCH_CUDA_CHECK_LAST_KERNEL();
    nearestTwoKernel<<<(na + kThreads - 1) / kThreads, kThreads, 0, stream>>>(
        d_distances.data(), na, nb, d_forward.data(), 0);
    STITCH_CUDA_CHECK_LAST_KERNEL();
    nearestTwoKernel<<<(nb + kThreads - 1) / kThreads, kThreads, 0, stream>>>(
        d_distances.data(), na, nb, d_reverse.data(), 1);
    STITCH_CUDA_CHECK_LAST_KERNEL();
    ratioMutualKernel<<<(na + kThreads - 1) / kThreads, kThreads, 0, stream>>>(
        d_forward.data(), d_reverse.data(), d_matches.data(), na, nb);
    STITCH_CUDA_CHECK_LAST_KERNEL();
    std::vector<DeviceMatch> candidate_matches(static_cast<std::size_t>(na));
    std::vector<DeviceNearest> forward_nearest(static_cast<std::size_t>(na));
    std::vector<DeviceNearest> reverse_nearest(static_cast<std::size_t>(nb));
    unsigned long long rejected = 0;
    STITCH_CUDA_CHECK(cudaMemcpyAsync(candidate_matches.data(), d_matches.data(),
                                      candidate_matches.size() * sizeof(DeviceMatch),
                                      cudaMemcpyDeviceToHost, stream));
    STITCH_CUDA_CHECK(cudaMemcpyAsync(forward_nearest.data(), d_forward.data(),
                                      forward_nearest.size() * sizeof(DeviceNearest),
                                      cudaMemcpyDeviceToHost, stream));
    STITCH_CUDA_CHECK(cudaMemcpyAsync(reverse_nearest.data(), d_reverse.data(),
                                      reverse_nearest.size() * sizeof(DeviceNearest),
                                      cudaMemcpyDeviceToHost, stream));
    STITCH_CUDA_CHECK(cudaMemcpyAsync(&rejected, d_scale_rejected.data(), sizeof(rejected),
                                      cudaMemcpyDeviceToHost, stream));
    STITCH_CUDA_CHECK(cudaStreamSynchronize(stream));

    diagnostics.possible_pairs = pair_count;
    diagnostics.scale_rejected_pairs = rejected;
    diagnostics.descriptor_evaluations = pair_count - rejected;
    diagnostics.ratio_pass = static_cast<std::size_t>(std::count_if(
        forward_nearest.begin(), forward_nearest.end(), [](const DeviceNearest& n) { return n.ratio_pass != 0; }));
    diagnostics.reverse_ratio_pass = static_cast<std::size_t>(std::count_if(
        reverse_nearest.begin(), reverse_nearest.end(), [](const DeviceNearest& n) { return n.ratio_pass != 0; }));
    std::vector<Match> matches;
    matches.reserve(std::min(na, nb));
    for (const DeviceMatch& m : candidate_matches) {
        if (!m.valid) continue;
        matches.push_back({m.index_a, m.index_b, m.distance, m.ratio});
        if (m.mutual_pass) ++diagnostics.mutual_pass;
    }
    std::sort(matches.begin(), matches.end(), [](const Match& a, const Match& b) {
        if (a.ratio != b.ratio) return a.ratio < b.ratio;
        if (a.distance != b.distance) return a.distance < b.distance;
        if (a.index_a != b.index_a) return a.index_a < b.index_a;
        return a.index_b < b.index_b;
    });
    std::unordered_set<std::int64_t> used_a, used_b;
    std::vector<Match> unique;
    unique.reserve(matches.size());
    for (const Match& m : matches) {
        const auto ida = branch_a.host_features[static_cast<std::size_t>(m.index_a)].keypoint_id;
        const auto idb = branch_b.host_features[static_cast<std::size_t>(m.index_b)].keypoint_id;
        if (!used_a.insert(ida).second || !used_b.insert(idb).second) {
            ++diagnostics.physical_duplicate_rejected;
            continue;
        }
        unique.push_back(m);
    }
    return unique;
}

bool sampleHasSpatialSupportHost(const std::vector<DevicePoint>& points,
                                 const std::array<int, 4>& sample, bool source_b) {
    double global_min_x = std::numeric_limits<double>::infinity();
    double global_min_y = global_min_x;
    double global_max_x = -global_min_x, global_max_y = -global_min_x;
    for (const auto& p : points) {
        const double x = source_b ? p.bx : p.ax;
        const double y = source_b ? p.by : p.ay;
        global_min_x = std::min(global_min_x, x); global_min_y = std::min(global_min_y, y);
        global_max_x = std::max(global_max_x, x); global_max_y = std::max(global_max_y, y);
    }
    const double global_w = std::max(1.0, global_max_x - global_min_x);
    const double global_h = std::max(1.0, global_max_y - global_min_y);
    double min_x = global_min_x, min_y = global_min_y;
    double max_x = global_max_x, max_y = global_max_y;
    min_x = min_y = std::numeric_limits<double>::infinity();
    max_x = max_y = -std::numeric_limits<double>::infinity();
    for (int index : sample) {
        const auto& p = points[static_cast<std::size_t>(index)];
        const double x = source_b ? p.bx : p.ax;
        const double y = source_b ? p.by : p.ay;
        min_x = std::min(min_x, x); min_y = std::min(min_y, y);
        max_x = std::max(max_x, x); max_y = std::max(max_y, y);
    }
    if ((max_x - min_x) < 0.03 * global_w || (max_y - min_y) < 0.03 * global_h) return false;
    double max_twice_area = 0.0;
    for (int i = 0; i < 4; ++i) for (int j = i + 1; j < 4; ++j) for (int k = j + 1; k < 4; ++k) {
        const auto& a = points[static_cast<std::size_t>(sample[i])];
        const auto& b = points[static_cast<std::size_t>(sample[j])];
        const auto& c = points[static_cast<std::size_t>(sample[k])];
        const double ax = source_b ? a.bx : a.ax, ay = source_b ? a.by : a.ay;
        const double bx = source_b ? b.bx : b.ax, by = source_b ? b.by : b.ay;
        const double cx = source_b ? c.bx : c.ax, cy = source_b ? c.by : c.ay;
        max_twice_area = std::max(max_twice_area, std::abs((bx-ax)*(cy-ay)-(by-ay)*(cx-ax)));
    }
    return max_twice_area >= 0.0008 * global_w * global_h;
}

bool gpuHomographyRansac(const std::vector<Feature>& features_a,
                         const std::vector<Feature>& features_b,
                         const std::vector<Match>& training_matches,
                         double threshold,
                         HomographyResult& result,
                         cudaStream_t stream) {
    if (training_matches.size() < Config::min_inliers) return false;
    // CPU V0 first filters invalid match indices and stable-sorts by Lowe ratio,
    // descriptor distance, then original position. Preserve this exact input order
    // before generating the seeded PROSAC-like sample sequence.
    std::vector<std::size_t> ordered_match_indices;
    ordered_match_indices.reserve(training_matches.size());
    for (std::size_t i = 0; i < training_matches.size(); ++i) {
        const Match& match = training_matches[i];
        if (match.index_a >= 0 && match.index_b >= 0 &&
            match.index_a < static_cast<int>(features_a.size()) &&
            match.index_b < static_cast<int>(features_b.size()))
            ordered_match_indices.push_back(i);
    }
    std::stable_sort(ordered_match_indices.begin(), ordered_match_indices.end(),
        [&](std::size_t lhs, std::size_t rhs) {
            const Match& a = training_matches[lhs];
            const Match& b = training_matches[rhs];
            if (a.ratio != b.ratio) return a.ratio < b.ratio;
            if (a.distance != b.distance) return a.distance < b.distance;
            return lhs < rhs;
        });
    std::vector<DevicePoint> host_points;
    host_points.reserve(ordered_match_indices.size());
    for (const std::size_t match_index : ordered_match_indices) {
        const Match& m = training_matches[match_index];
        const auto& a = features_a[static_cast<std::size_t>(m.index_a)].keypoint;
        const auto& b = features_b[static_cast<std::size_t>(m.index_b)].keypoint;
        host_points.push_back({a.x, a.y, b.x, b.y});
    }
    const int point_count = static_cast<int>(host_points.size());
    if (point_count < static_cast<int>(Config::min_inliers)) return false;
    const int iterations = Config::ransac_max_iterations;
    std::vector<DeviceSample> samples(static_cast<std::size_t>(iterations));
    std::vector<int> pool_sizes(static_cast<std::size_t>(iterations), 4);
    std::mt19937 rng(Config::ransac_seed);
    const int growth_iterations = std::max(1, static_cast<int>(std::lround(
        Config::ransac_max_iterations * Config::prosac_growth_fraction)));
    for (int iteration = 0; iteration < iterations; ++iteration) {
        const double growth = std::min(1.0, static_cast<double>(iteration + 1) / growth_iterations);
        const int pool = std::min(point_count,
            std::max(4, 4 + static_cast<int>(std::floor((point_count - 4) * growth))));
        pool_sizes[static_cast<std::size_t>(iteration)] = pool;
        std::uniform_int_distribution<int> pick(0, pool - 1);
        std::array<int, 4> sample{};
        int filled = 0;
        while (filled < 4) {
            const int candidate = pick(rng);
            bool duplicate = false;
            for (int j = 0; j < filled; ++j) if (sample[static_cast<std::size_t>(j)] == candidate) duplicate = true;
            if (!duplicate) sample[static_cast<std::size_t>(filled++)] = candidate;
        }
        DeviceSample ds{};
        ds.valid = sampleHasSpatialSupportHost(host_points, sample, true) &&
                   sampleHasSpatialSupportHost(host_points, sample, false);
        for (int k = 0; k < 4; ++k) ds.index[k] = sample[static_cast<std::size_t>(k)];
        samples[static_cast<std::size_t>(iteration)] = ds;
    }

    DeviceBuffer<DevicePoint> d_points(host_points.size());
    DeviceBuffer<DeviceSample> d_samples(samples.size());
    DeviceBuffer<DeviceHypothesis> d_results(samples.size());
    STITCH_CUDA_CHECK(cudaMemcpyAsync(d_points.data(), host_points.data(), host_points.size() * sizeof(DevicePoint),
                                      cudaMemcpyHostToDevice, stream));
    STITCH_CUDA_CHECK(cudaMemcpyAsync(d_samples.data(), samples.data(), samples.size() * sizeof(DeviceSample),
                                      cudaMemcpyHostToDevice, stream));
    fitAndScoreHypothesesKernel<<<(iterations + 63) / 64, 64, 0, stream>>>(
        d_points.data(), point_count, d_samples.data(), iterations, threshold, d_results.data());
    STITCH_CUDA_CHECK_LAST_KERNEL();
    std::vector<DeviceHypothesis> host_results(samples.size());
    STITCH_CUDA_CHECK(cudaMemcpyAsync(host_results.data(), d_results.data(),
                                      host_results.size() * sizeof(DeviceHypothesis),
                                      cudaMemcpyDeviceToHost, stream));
    STITCH_CUDA_CHECK(cudaStreamSynchronize(stream));

    int best_count = 0;
    double best_error = std::numeric_limits<double>::infinity();
    double best_h[9]{};
    int iteration_limit = iterations;
    for (int iteration = 0; iteration < iteration_limit; ++iteration) {
        const DeviceHypothesis& hypothesis = host_results[static_cast<std::size_t>(iteration)];
        if (!hypothesis.valid) continue;
        if (hypothesis.inliers > best_count ||
            (hypothesis.inliers == best_count && hypothesis.squared_error < best_error)) {
            best_count = hypothesis.inliers;
            best_error = hypothesis.squared_error;
            std::copy(hypothesis.h, hypothesis.h + 9, best_h);
            if (pool_sizes[static_cast<std::size_t>(iteration)] == point_count) {
                const double ratio = static_cast<double>(best_count) / point_count;
                if (ratio > 0.0 && ratio < 1.0) {
                    const double miss = 1.0 - std::pow(ratio, 4.0);
                    if (miss > 1e-12 && miss < 1.0) {
                        const int required = static_cast<int>(std::ceil(
                            std::log(1.0 - Config::ransac_confidence) / std::log(miss)));
                        iteration_limit = std::min(iteration_limit, std::max(iteration + 1, required));
                    }
                } else if (ratio >= 1.0) iteration_limit = iteration + 1;
            }
        }
    }
    if (best_count < static_cast<int>(Config::min_inliers)) return false;

    DeviceBuffer<double> d_h(9), d_inverse(9);
    DeviceBuffer<int> d_flags(static_cast<std::size_t>(point_count));
    DeviceBuffer<int> d_inliers(static_cast<std::size_t>(point_count));
    DeviceBuffer<int> d_success(1);
    for (int refit_pass = 0; refit_pass < 2; ++refit_pass) {
        STITCH_CUDA_CHECK(cudaMemcpyAsync(d_h.data(), best_h, sizeof(best_h), cudaMemcpyHostToDevice, stream));
        // Invert the current model on host for the point-classification kernel.
        Mat3 host_h; std::copy(best_h, best_h + 9, host_h.v.begin());
        Mat3 host_inverse;
        const double a=host_h(0,0), b=host_h(0,1), c=host_h(0,2);
        const double d=host_h(1,0), e=host_h(1,1), f=host_h(1,2);
        const double g=host_h(2,0), h=host_h(2,1), i=host_h(2,2);
        const double det=a*(e*i-f*h)-b*(d*i-f*g)+c*(d*h-e*g);
        if (!std::isfinite(det) || std::abs(det) < 1e-14) return false;
        const double invdet = 1.0 / det;
        host_inverse.v={(e*i-f*h)*invdet,(c*h-b*i)*invdet,(b*f-c*e)*invdet,
                         (f*g-d*i)*invdet,(a*i-c*g)*invdet,(c*d-a*f)*invdet,
                         (d*h-e*g)*invdet,(b*g-a*h)*invdet,(a*e-b*d)*invdet};
        STITCH_CUDA_CHECK(cudaMemcpyAsync(d_inverse.data(), host_inverse.v.data(), 9 * sizeof(double),
                                          cudaMemcpyHostToDevice, stream));
        classifyHomographyInliersKernel<<<(point_count + kThreads - 1) / kThreads, kThreads, 0, stream>>>(
            d_points.data(), point_count, d_h.data(), d_inverse.data(), threshold, d_flags.data());
        STITCH_CUDA_CHECK_LAST_KERNEL();
        std::vector<int> flags(static_cast<std::size_t>(point_count));
        STITCH_CUDA_CHECK(cudaMemcpyAsync(flags.data(), d_flags.data(), flags.size() * sizeof(int),
                                          cudaMemcpyDeviceToHost, stream));
        STITCH_CUDA_CHECK(cudaStreamSynchronize(stream));
        std::vector<int> inlier_indices;
        for (int i2 = 0; i2 < point_count; ++i2) if (flags[static_cast<std::size_t>(i2)]) inlier_indices.push_back(i2);
        if (inlier_indices.size() < Config::min_inliers) break;
        d_inliers.copyFromHost(inlier_indices.data(), inlier_indices.size());
        refitHomographyKernel<<<1, 1, 0, stream>>>(
            d_points.data(), d_inliers.data(), static_cast<int>(inlier_indices.size()),
            d_h.data(), d_success.data());
        STITCH_CUDA_CHECK_LAST_KERNEL();
        int success = 0;
        STITCH_CUDA_CHECK(cudaMemcpyAsync(&success, d_success.data(), sizeof(int), cudaMemcpyDeviceToHost, stream));
        STITCH_CUDA_CHECK(cudaMemcpyAsync(best_h, d_h.data(), sizeof(best_h), cudaMemcpyDeviceToHost, stream));
        STITCH_CUDA_CHECK(cudaStreamSynchronize(stream));
        if (!success) break;
    }

    Mat3 final_h; std::copy(best_h, best_h + 9, final_h.v.begin());
    Mat3 final_inverse;
    const double a=final_h(0,0), b=final_h(0,1), c=final_h(0,2);
    const double d=final_h(1,0), e=final_h(1,1), f=final_h(1,2);
    const double g=final_h(2,0), h=final_h(2,1), i=final_h(2,2);
    const double det=a*(e*i-f*h)-b*(d*i-f*g)+c*(d*h-e*g);
    if (!std::isfinite(det) || std::abs(det) < 1e-14) return false;
    const double invdet = 1.0 / det;
    final_inverse.v={(e*i-f*h)*invdet,(c*h-b*i)*invdet,(b*f-c*e)*invdet,
                     (f*g-d*i)*invdet,(a*i-c*g)*invdet,(c*d-a*f)*invdet,
                     (d*h-e*g)*invdet,(b*g-a*h)*invdet,(a*e-b*d)*invdet};
    STITCH_CUDA_CHECK(cudaMemcpyAsync(d_h.data(), final_h.v.data(), 9 * sizeof(double), cudaMemcpyHostToDevice, stream));
    STITCH_CUDA_CHECK(cudaMemcpyAsync(d_inverse.data(), final_inverse.v.data(), 9 * sizeof(double), cudaMemcpyHostToDevice, stream));
    classifyHomographyInliersKernel<<<(point_count + kThreads - 1) / kThreads, kThreads, 0, stream>>>(
        d_points.data(), point_count, d_h.data(), d_inverse.data(), threshold, d_flags.data());
    STITCH_CUDA_CHECK_LAST_KERNEL();
    std::vector<int> final_flags(static_cast<std::size_t>(point_count));
    STITCH_CUDA_CHECK(cudaMemcpyAsync(final_flags.data(), d_flags.data(), final_flags.size() * sizeof(int),
                                      cudaMemcpyDeviceToHost, stream));
    STITCH_CUDA_CHECK(cudaStreamSynchronize(stream));
    double squared_error = 0.0;
    result.inlier_match_indices.clear();
    for (int index = 0; index < point_count; ++index) {
        if (!final_flags[static_cast<std::size_t>(index)]) continue;
        const DevicePoint& p = host_points[static_cast<std::size_t>(index)];
        auto error = [&](const double* m, double x, double y, double tx, double ty) {
            const double z = m[6]*x + m[7]*y + m[8];
            if (!std::isfinite(z) || std::abs(z) < 1e-12) return 1e12;
            const double px = (m[0]*x + m[1]*y + m[2]) / z;
            const double py = (m[3]*x + m[4]*y + m[5]) / z;
            return std::hypot(px-tx, py-ty);
        };
        const double ef = error(final_h.v.data(), p.bx, p.by, p.ax, p.ay);
        const double eb = error(final_inverse.v.data(), p.ax, p.ay, p.bx, p.by);
        const double e = std::sqrt(0.5 * (ef*ef + eb*eb));
        squared_error += e * e;
        result.inlier_match_indices.push_back(static_cast<int>(ordered_match_indices[static_cast<std::size_t>(index)]));
    }
    if (result.inlier_match_indices.size() < Config::min_inliers) return false;
    result.b_to_a = final_h;
    result.rmse = std::sqrt(squared_error / result.inlier_match_indices.size());
    return true;
}

bool invert3x3Host(const Mat3& m, Mat3& inverse) {
    const double a=m(0,0), b=m(0,1), c=m(0,2), d=m(1,0), e=m(1,1), f=m(1,2), g=m(2,0), h=m(2,1), i=m(2,2);
    const double det=a*(e*i-f*h)-b*(d*i-f*g)+c*(d*h-e*g);
    if (!std::isfinite(det) || std::abs(det) < 1e-12) return false;
    const double s=1.0/det;
    inverse.v={(e*i-f*h)*s,(c*h-b*i)*s,(b*f-c*e)*s,
               (f*g-d*i)*s,(a*i-c*g)*s,(c*d-a*f)*s,
               (d*h-e*g)*s,(b*g-a*h)*s,(a*e-b*d)*s};
    return true;
}

Mat3 multiply3Host(const Mat3& a, const Mat3& b) {
    Mat3 c; c.v.fill(0.0);
    for (int r=0;r<3;++r) for (int k=0;k<3;++k) for (int col=0;col<3;++col) c(r,col)+=a(r,k)*b(k,col);
    return c;
}

void computeCanvas(const Image& a, const Image& b, const Mat3& b_to_a,
                   int& canvas_w, int& canvas_h, Mat3& canvas_to_a, Mat3& canvas_to_b) {
    const std::array<std::array<double,2>,4> corners{{
        {{0,0}}, {{static_cast<double>(b.width-1),0}},
        {{static_cast<double>(b.width-1),static_cast<double>(b.height-1)}},
        {{0,static_cast<double>(b.height-1)}}
    }};
    double min_x=0.0, min_y=0.0, max_x=a.width-1.0, max_y=a.height-1.0;
    for (const auto& p : corners) {
        const double z=b_to_a(2,0)*p[0]+b_to_a(2,1)*p[1]+b_to_a(2,2);
        if (!std::isfinite(z) || std::abs(z)<1e-12) throw std::runtime_error("Invalid Homography while computing panorama canvas.");
        const double x=(b_to_a(0,0)*p[0]+b_to_a(0,1)*p[1]+b_to_a(0,2))/z;
        const double y=(b_to_a(1,0)*p[0]+b_to_a(1,1)*p[1]+b_to_a(1,2))/z;
        if (!std::isfinite(x)||!std::isfinite(y)) throw std::runtime_error("Non-finite projected image corner.");
        min_x=std::min(min_x,x); min_y=std::min(min_y,y); max_x=std::max(max_x,x); max_y=std::max(max_y,y);
    }
    const int margin = Config::canvas_margin;
    canvas_w = static_cast<int>(std::ceil(max_x)-std::floor(min_x))+1+2*margin;
    canvas_h = static_cast<int>(std::ceil(max_y)-std::floor(min_y))+1+2*margin;
    if (canvas_w<=0 || canvas_h<=0 || canvas_w>Config::max_canvas_dimension ||
        canvas_h>Config::max_canvas_dimension || static_cast<std::uint64_t>(canvas_w)*canvas_h>Config::max_canvas_pixels)
        throw std::runtime_error("The panorama canvas exceeds the permitted limit.");
    const double tx=-std::floor(min_x)+margin, ty=-std::floor(min_y)+margin;
    Mat3 a_to_canvas; a_to_canvas.v={1,0,tx,0,1,ty,0,0,1};
    const Mat3 b_to_canvas = multiply3Host(a_to_canvas,b_to_a);
    if (!invert3x3Host(a_to_canvas,canvas_to_a) || !invert3x3Host(b_to_canvas,canvas_to_b))
        throw std::runtime_error("Cannot invert image-to-canvas Homography.");
}

void gaussianDownsampleDevice(const float* src, int width, int height, int channels,
                              DeviceBuffer<float>& temp, DeviceBuffer<float>& output,
                              int out_w, int out_h, cudaStream_t stream) {
    const int in_count = width * height * channels;
    gaussianDownsampleFloatHorizontalKernel<<<(in_count+kThreads-1)/kThreads,kThreads,0,stream>>>(
        src,temp.data(),width,height,channels);
    STITCH_CUDA_CHECK_LAST_KERNEL();
    const int out_count = out_w * out_h * channels;
    gaussianDownsampleFloatVerticalKernel<<<(out_count+kThreads-1)/kThreads,kThreads,0,stream>>>(
        temp.data(),output.data(),width,height,out_w,out_h,channels);
    STITCH_CUDA_CHECK_LAST_KERNEL();
}

Image gpuWarpBlend(const Image& image_a, const Image& image_b, const Mat3& homography,
                   const DeviceBuffer<std::uint8_t>& d_input_a,
                   const DeviceBuffer<std::uint8_t>& d_input_b,
                   PanoramaCropDiagnostics* crop_diagnostics,
                   const RenderOptions& options, cudaStream_t stream,
                   double* panorama_d2h_ms) {
    int canvas_w=0, canvas_h=0;
    Mat3 canvas_to_a, canvas_to_b;
    computeCanvas(image_a,image_b,homography,canvas_w,canvas_h,canvas_to_a,canvas_to_b);
    const int pixels = canvas_w * canvas_h;
    const std::size_t bytes_rgb = static_cast<std::size_t>(pixels) * 3;

    if (d_input_a.size() != image_a.pixels.size() || d_input_b.size() != image_b.pixels.size())
        throw std::invalid_argument("Native device image buffers do not match supplied image dimensions.");
    DeviceBuffer<std::uint8_t> d_warp_a(bytes_rgb), d_warp_b(bytes_rgb);
    DeviceBuffer<std::uint8_t> d_valid_a(static_cast<std::size_t>(pixels)), d_valid_b(static_cast<std::size_t>(pixels));
    DeviceBuffer<double> d_canvas_to_a(9), d_canvas_to_b(9);
    STITCH_CUDA_CHECK(cudaMemcpyAsync(d_canvas_to_a.data(),canvas_to_a.v.data(),9*sizeof(double),cudaMemcpyHostToDevice,stream));
    STITCH_CUDA_CHECK(cudaMemcpyAsync(d_canvas_to_b.data(),canvas_to_b.v.data(),9*sizeof(double),cudaMemcpyHostToDevice,stream));
    inverseWarpKernel<<<(pixels+kThreads-1)/kThreads,kThreads,0,stream>>>(
        d_input_a.data(),image_a.width,image_a.height,d_input_b.data(),image_b.width,image_b.height,
        d_warp_a.data(),d_warp_b.data(),d_valid_a.data(),d_valid_b.data(),canvas_w,canvas_h,
        d_canvas_to_a.data(),d_canvas_to_b.data());
    STITCH_CUDA_CHECK_LAST_KERNEL();

    float exposure_gain = 1.0f;
    if (options.exposure_compensation) {
        const int sample_w = (canvas_w > 2) ? (canvas_w - 3) / 6 + 1 : 0;
        const int sample_h = (canvas_h > 2) ? (canvas_h - 3) / 6 + 1 : 0;
        const int sample_count = sample_w * sample_h;
        if (sample_count > 0) {
            DeviceBuffer<float> d_ratios(static_cast<std::size_t>(sample_count));
            collectExposureRatiosKernel<<<(sample_count+kThreads-1)/kThreads,kThreads,0,stream>>>(
                d_warp_a.data(),d_warp_b.data(),d_valid_a.data(),d_valid_b.data(),
                canvas_w,canvas_h,d_ratios.data(),sample_w,sample_h);
            STITCH_CUDA_CHECK_LAST_KERNEL();
            std::vector<float> ratios(static_cast<std::size_t>(sample_count));
            STITCH_CUDA_CHECK(cudaMemcpyAsync(ratios.data(),d_ratios.data(),ratios.size()*sizeof(float),cudaMemcpyDeviceToHost,stream));
            STITCH_CUDA_CHECK(cudaStreamSynchronize(stream));
            ratios.erase(std::remove_if(ratios.begin(),ratios.end(),[](float v){return !std::isfinite(v);}),ratios.end());
            if (ratios.size() >= 64) {
                auto middle=ratios.begin()+static_cast<std::ptrdiff_t>(ratios.size()/2);
                std::nth_element(ratios.begin(),middle,ratios.end());
                exposure_gain=std::clamp(*middle,0.97f,1.03f);
            }
            applyExposureGainKernel<<<(pixels+kThreads-1)/kThreads,kThreads,0,stream>>>(
                d_warp_b.data(),d_valid_b.data(),pixels,exposure_gain);
            STITCH_CUDA_CHECK_LAST_KERNEL();
        }
    }

    DeviceBuffer<int> d_seam(static_cast<std::size_t>(canvas_h));
    // Keep host fallback data alive until the queued H2D copy has completed.
    std::vector<int> host_seam_upload;
    if (options.dynamic_seam_finding) {
        DeviceBuffer<float> d_gray_a(static_cast<std::size_t>(pixels)),d_gray_b(static_cast<std::size_t>(pixels));
        DeviceBuffer<float> d_gxa(static_cast<std::size_t>(pixels)),d_gya(static_cast<std::size_t>(pixels));
        DeviceBuffer<float> d_gxb(static_cast<std::size_t>(pixels)),d_gyb(static_cast<std::size_t>(pixels));
        DeviceBuffer<int> d_row_min(static_cast<std::size_t>(canvas_h)),d_row_max(static_cast<std::size_t>(canvas_h));
        DeviceBuffer<float> d_energy(static_cast<std::size_t>(pixels));
        const int blocks=(pixels+kThreads-1)/kThreads;
        seamGrayKernel<<<blocks,kThreads,0,stream>>>(d_warp_a.data(),d_gray_a.data(),pixels);
        STITCH_CUDA_CHECK_LAST_KERNEL();
        seamGrayKernel<<<blocks,kThreads,0,stream>>>(d_warp_b.data(),d_gray_b.data(),pixels);
        STITCH_CUDA_CHECK_LAST_KERNEL();
        // Separate launches provide the global dependency barrier between gray
        // production and gradient sampling. A single kernel would race across blocks.
        seamGradientFromGrayKernel<<<blocks,kThreads,0,stream>>>(d_gray_a.data(),d_gxa.data(),d_gya.data(),canvas_w,canvas_h);
        STITCH_CUDA_CHECK_LAST_KERNEL();
        seamGradientFromGrayKernel<<<blocks,kThreads,0,stream>>>(d_gray_b.data(),d_gxb.data(),d_gyb.data(),canvas_w,canvas_h);
        STITCH_CUDA_CHECK_LAST_KERNEL();
        rowOverlapBoundsKernel<<<(canvas_h+kThreads-1)/kThreads,kThreads,0,stream>>>(
            d_valid_a.data(),d_valid_b.data(),canvas_w,canvas_h,d_row_min.data(),d_row_max.data());
        STITCH_CUDA_CHECK_LAST_KERNEL();
        std::vector<int> row_min(static_cast<std::size_t>(canvas_h)),row_max(static_cast<std::size_t>(canvas_h));
        STITCH_CUDA_CHECK(cudaMemcpyAsync(row_min.data(),d_row_min.data(),row_min.size()*sizeof(int),cudaMemcpyDeviceToHost,stream));
        STITCH_CUDA_CHECK(cudaMemcpyAsync(row_max.data(),d_row_max.data(),row_max.size()*sizeof(int),cudaMemcpyDeviceToHost,stream));
        STITCH_CUDA_CHECK(cudaStreamSynchronize(stream));
        int min_x=canvas_w,max_x=-1,min_y=canvas_h,max_y=-1;
        for(int y=0;y<canvas_h;++y) if(row_max[static_cast<std::size_t>(y)]>=row_min[static_cast<std::size_t>(y)]) {
            min_x=std::min(min_x,row_min[static_cast<std::size_t>(y)]);
            max_x=std::max(max_x,row_max[static_cast<std::size_t>(y)]);
            min_y=std::min(min_y,y); max_y=std::max(max_y,y);
        }
        if(max_x>=min_x && max_y-min_y>=8) {
            seamEnergyKernel<<<blocks,kThreads,0,stream>>>(
                d_warp_a.data(),d_warp_b.data(),d_valid_a.data(),d_valid_b.data(),
                d_gxa.data(),d_gya.data(),d_gxb.data(),d_gyb.data(),
                d_row_min.data(),d_row_max.data(),d_energy.data(),canvas_w,canvas_h);
            STITCH_CUDA_CHECK_LAST_KERNEL();
            const int roi_w=max_x-min_x+1, roi_h=max_y-min_y+1;
            DeviceBuffer<double> d_cost_a(static_cast<std::size_t>(roi_w)),d_cost_b(static_cast<std::size_t>(roi_w)),d_final(static_cast<std::size_t>(roi_w));
            DeviceBuffer<signed char> d_back(static_cast<std::size_t>(roi_w)*roi_h);
            seamDynamicProgrammingKernel<<<1,256,0,stream>>>(d_energy.data(),d_row_min.data(),d_row_max.data(),
                min_y,max_y,min_x,roi_w,d_cost_a.data(),d_cost_b.data(),d_final.data(),d_back.data(),canvas_w);
            STITCH_CUDA_CHECK_LAST_KERNEL();
            DeviceBuffer<int> d_seam_raw(static_cast<std::size_t>(canvas_h));
            seamBacktrackKernel<<<1,1,0,stream>>>(d_final.data(),d_back.data(),min_y,max_y,min_x,roi_w,
                canvas_w,canvas_h,d_seam_raw.data());
            STITCH_CUDA_CHECK_LAST_KERNEL();
            seamMedianKernel<<<(canvas_h+kThreads-1)/kThreads,kThreads,0,stream>>>(
                d_seam_raw.data(),d_seam.data(),canvas_h,min_y,max_y);
            STITCH_CUDA_CHECK_LAST_KERNEL();
        } else {
            // V0's DP fallback for missing/short overlap is the canvas midpoint
            // for every row (distinct from the explicit overwrite-seam ablation).
            host_seam_upload.assign(static_cast<std::size_t>(canvas_h),canvas_w/2);
            STITCH_CUDA_CHECK(cudaMemcpyAsync(d_seam.data(),host_seam_upload.data(),host_seam_upload.size()*sizeof(int),cudaMemcpyHostToDevice,stream));
        }
    } else {
        // CPU-compatible overwrite midpoint seam when the ablation flag is disabled.
        DeviceBuffer<int> d_row_min(static_cast<std::size_t>(canvas_h)),d_row_max(static_cast<std::size_t>(canvas_h));
        rowOverlapBoundsKernel<<<(canvas_h+kThreads-1)/kThreads,kThreads,0,stream>>>(
            d_valid_a.data(),d_valid_b.data(),canvas_w,canvas_h,d_row_min.data(),d_row_max.data());
        STITCH_CUDA_CHECK_LAST_KERNEL();
        std::vector<int> row_min(static_cast<std::size_t>(canvas_h)),row_max(static_cast<std::size_t>(canvas_h));
        STITCH_CUDA_CHECK(cudaMemcpyAsync(row_min.data(),d_row_min.data(),row_min.size()*sizeof(int),cudaMemcpyDeviceToHost,stream));
        STITCH_CUDA_CHECK(cudaMemcpyAsync(row_max.data(),d_row_max.data(),row_max.size()*sizeof(int),cudaMemcpyDeviceToHost,stream));
        STITCH_CUDA_CHECK(cudaStreamSynchronize(stream));
        host_seam_upload.assign(static_cast<std::size_t>(canvas_h),canvas_w/2);
        for(int y=0;y<canvas_h;++y) if(row_max[static_cast<std::size_t>(y)]>=row_min[static_cast<std::size_t>(y)])
            host_seam_upload[static_cast<std::size_t>(y)]=(row_min[static_cast<std::size_t>(y)]+row_max[static_cast<std::size_t>(y)])/2;
        STITCH_CUDA_CHECK(cudaMemcpyAsync(d_seam.data(),host_seam_upload.data(),host_seam_upload.size()*sizeof(int),cudaMemcpyHostToDevice,stream));
    }

    DeviceBuffer<std::uint8_t> d_panorama(bytes_rgb);
    composePanoramaKernel<<<(pixels+kThreads-1)/kThreads,kThreads,0,stream>>>(
        d_warp_a.data(),d_warp_b.data(),d_valid_a.data(),d_valid_b.data(),d_seam.data(),d_panorama.data(),canvas_w,canvas_h);
    STITCH_CUDA_CHECK_LAST_KERNEL();

    const RuntimeScaleConfig blend_policy = makeRuntimeScaleConfig(
        std::max(image_a.width,image_b.width),std::max(image_a.height,image_b.height));
    std::vector<int> seam_host(static_cast<std::size_t>(canvas_h));
    STITCH_CUDA_CHECK(cudaMemcpyAsync(seam_host.data(),d_seam.data(),seam_host.size()*sizeof(int),cudaMemcpyDeviceToHost,stream));
    STITCH_CUDA_CHECK(cudaStreamSynchronize(stream));
    const auto seam_minmax = std::minmax_element(seam_host.begin(),seam_host.end());
    const int seam_min=*seam_minmax.first,seam_max=*seam_minmax.second;
    const int blend_radius=blend_policy.blend_radius_px;
    const int patch_x0=std::max(0,seam_min-blend_radius-4);
    const int patch_x1=std::min(canvas_w-1,seam_max+blend_radius+4);
    const int patch_w=patch_x1-patch_x0+1;
    if(options.multi_band_blending && seam_max>=seam_min && patch_w>=9) {
        int levels=std::clamp(blend_policy.blend_max_levels,3,6);
        while(levels>2 && (std::min(patch_w,canvas_h)>>levels)<12) --levels;
        std::vector<int> widths{patch_w},heights{canvas_h};
        for(int l=0;l<levels;++l) {
            if(widths.back()<=2 || heights.back()<=2) break;
            widths.push_back(std::max(1,(widths.back()+1)/2));
            heights.push_back(std::max(1,(heights.back()+1)/2));
        }
        const int actual_levels=static_cast<int>(widths.size())-1;
        std::vector<DeviceBuffer<float>> ga,gb,gm,lap_a,lap_b,up_a,up_b,temp_a,temp_b,temp_m;
        ga.reserve(widths.size()); gb.reserve(widths.size()); gm.reserve(widths.size());
        ga.emplace_back(static_cast<std::size_t>(patch_w)*canvas_h*3);
        gb.emplace_back(static_cast<std::size_t>(patch_w)*canvas_h*3);
        gm.emplace_back(static_cast<std::size_t>(patch_w)*canvas_h);
        buildBlendPatchKernel<<<(patch_w*canvas_h+kThreads-1)/kThreads,kThreads,0,stream>>>(
            d_warp_a.data(),d_warp_b.data(),d_valid_a.data(),d_valid_b.data(),d_seam.data(),
            ga[0].data(),gb[0].data(),gm[0].data(),canvas_w,patch_x0,patch_w,canvas_h,blend_radius);
        STITCH_CUDA_CHECK_LAST_KERNEL();
        for(int l=0;l<actual_levels;++l) {
            const int w=widths[static_cast<std::size_t>(l)],h=heights[static_cast<std::size_t>(l)];
            const int nw=widths[static_cast<std::size_t>(l+1)],nh=heights[static_cast<std::size_t>(l+1)];
            temp_a.emplace_back(static_cast<std::size_t>(w)*h*3);
            temp_b.emplace_back(static_cast<std::size_t>(w)*h*3);
            temp_m.emplace_back(static_cast<std::size_t>(w)*h);
            ga.emplace_back(static_cast<std::size_t>(nw)*nh*3);
            gb.emplace_back(static_cast<std::size_t>(nw)*nh*3);
            gm.emplace_back(static_cast<std::size_t>(nw)*nh);
            gaussianDownsampleDevice(ga[static_cast<std::size_t>(l)].data(),w,h,3,temp_a.back(),ga.back(),nw,nh,stream);
            gaussianDownsampleDevice(gb[static_cast<std::size_t>(l)].data(),w,h,3,temp_b.back(),gb.back(),nw,nh,stream);
            gaussianDownsampleDevice(gm[static_cast<std::size_t>(l)].data(),w,h,1,temp_m.back(),gm.back(),nw,nh,stream);
        }
        for(int l=0;l<actual_levels;++l) {
            const int w=widths[static_cast<std::size_t>(l)],h=heights[static_cast<std::size_t>(l)];
            const int nw=widths[static_cast<std::size_t>(l+1)],nh=heights[static_cast<std::size_t>(l+1)];
            up_a.emplace_back(static_cast<std::size_t>(w)*h*3);
            up_b.emplace_back(static_cast<std::size_t>(w)*h*3);
            lap_a.emplace_back(static_cast<std::size_t>(w)*h*3);
            lap_b.emplace_back(static_cast<std::size_t>(w)*h*3);
            const int count=w*h*3;
            upsampleFloatKernel<<<(count+kThreads-1)/kThreads,kThreads,0,stream>>>(
                ga[static_cast<std::size_t>(l+1)].data(),up_a.back().data(),nw,nh,w,h,3);
            STITCH_CUDA_CHECK_LAST_KERNEL();
            upsampleFloatKernel<<<(count+kThreads-1)/kThreads,kThreads,0,stream>>>(
                gb[static_cast<std::size_t>(l+1)].data(),up_b.back().data(),nw,nh,w,h,3);
            STITCH_CUDA_CHECK_LAST_KERNEL();
            laplacianKernel<<<(count+kThreads-1)/kThreads,kThreads,0,stream>>>(
                ga[static_cast<std::size_t>(l)].data(),up_a.back().data(),lap_a.back().data(),count);
            STITCH_CUDA_CHECK_LAST_KERNEL();
            laplacianKernel<<<(count+kThreads-1)/kThreads,kThreads,0,stream>>>(
                gb[static_cast<std::size_t>(l)].data(),up_b.back().data(),lap_b.back().data(),count);
            STITCH_CUDA_CHECK_LAST_KERNEL();
        }
        DeviceBuffer<float> current(static_cast<std::size_t>(widths.back())*heights.back()*3);
        int coarse_pixels=widths.back()*heights.back();
        blendCoarsestKernel<<<(coarse_pixels*3+kThreads-1)/kThreads,kThreads,0,stream>>>(
            ga.back().data(),gb.back().data(),gm.back().data(),current.data(),coarse_pixels);
        STITCH_CUDA_CHECK_LAST_KERNEL();
        for(int l=actual_levels-1;l>=0;--l) {
            const int w=widths[static_cast<std::size_t>(l)],h=heights[static_cast<std::size_t>(l)];
            const int count=w*h*3;
            DeviceBuffer<float> up(static_cast<std::size_t>(count));
            upsampleFloatKernel<<<(count+kThreads-1)/kThreads,kThreads,0,stream>>>(
                current.data(),up.data(),widths[static_cast<std::size_t>(l+1)],
                heights[static_cast<std::size_t>(l+1)],w,h,3);
            STITCH_CUDA_CHECK_LAST_KERNEL();
            DeviceBuffer<float> reconstructed(static_cast<std::size_t>(count));
            reconstructLevelKernel<<<(count+kThreads-1)/kThreads,kThreads,0,stream>>>(
                up.data(),lap_a[static_cast<std::size_t>(l)].data(),lap_b[static_cast<std::size_t>(l)].data(),
                gm[static_cast<std::size_t>(l)].data(),reconstructed.data(),w*h);
            STITCH_CUDA_CHECK_LAST_KERNEL();
            current=std::move(reconstructed);
        }
        DeviceBuffer<std::uint8_t> d_patch(static_cast<std::size_t>(patch_w)*canvas_h*3);
        const int patch_count=patch_w*canvas_h*3;
        floatToRgbKernel<<<(patch_count+kThreads-1)/kThreads,kThreads,0,stream>>>(current.data(),d_patch.data(),patch_count);
        STITCH_CUDA_CHECK_LAST_KERNEL();
        copyPatchKernel<<<(patch_count+kThreads-1)/kThreads,kThreads,0,stream>>>(
            d_patch.data(),d_panorama.data(),patch_x0,patch_w,canvas_w,canvas_h);
        STITCH_CUDA_CHECK_LAST_KERNEL();
    } else if (!options.multi_band_blending && seam_max>=seam_min && patch_w>0) {
        // Match the CPU V0 multiband-ablation fallback: smooth RGB feathering.
        DeviceBuffer<std::uint8_t> d_feather_patch(static_cast<std::size_t>(patch_w)*canvas_h*3);
        const int feather_pixels = patch_w * canvas_h;
        featherBlendPatchKernel<<<(feather_pixels+kThreads-1)/kThreads,kThreads,0,stream>>>(
            d_warp_a.data(),d_warp_b.data(),d_valid_a.data(),d_valid_b.data(),d_seam.data(),
            d_feather_patch.data(),canvas_w,patch_x0,0,patch_w,canvas_h,blend_radius);
        STITCH_CUDA_CHECK_LAST_KERNEL();
        copyPatchKernel<<<(feather_pixels*3+kThreads-1)/kThreads,kThreads,0,stream>>>(
            d_feather_patch.data(),d_panorama.data(),patch_x0,patch_w,canvas_w,canvas_h);
        STITCH_CUDA_CHECK_LAST_KERNEL();
    }

    DeviceBuffer<DeviceBounds> d_bounds(1);
    initBoundsKernel<<<1,1,0,stream>>>(d_bounds.data(),canvas_w,canvas_h);
    STITCH_CUDA_CHECK_LAST_KERNEL();
    reduceBoundsKernel<<<(pixels+kThreads-1)/kThreads,kThreads,0,stream>>>(
        d_valid_a.data(),d_valid_b.data(),d_bounds.data(),canvas_w,canvas_h);
    STITCH_CUDA_CHECK_LAST_KERNEL();
    DeviceBounds bounds{};
    STITCH_CUDA_CHECK(cudaMemcpyAsync(&bounds,d_bounds.data(),sizeof(bounds),cudaMemcpyDeviceToHost,stream));
    STITCH_CUDA_CHECK(cudaStreamSynchronize(stream));
    if(bounds.max_x<bounds.min_x || bounds.max_y<bounds.min_y) {
        bounds.min_x=0; bounds.min_y=0; bounds.max_x=canvas_w-1; bounds.max_y=canvas_h-1;
    }
    const int crop_w=bounds.max_x-bounds.min_x+1,crop_h=bounds.max_y-bounds.min_y+1;
    DeviceBuffer<std::uint8_t> d_cropped(static_cast<std::size_t>(crop_w)*crop_h*3);
    const int crop_count=crop_w*crop_h*3;
    cropRgbKernel<<<(crop_count+kThreads-1)/kThreads,kThreads,0,stream>>>(
        d_panorama.data(),d_cropped.data(),canvas_w,bounds.min_x,bounds.min_y,crop_w,crop_h);
    STITCH_CUDA_CHECK_LAST_KERNEL();
    Image output; output.width=crop_w; output.height=crop_h; output.pixels.resize(static_cast<std::size_t>(crop_count));
    PinnedHostBuffer<std::uint8_t> pinned_output(static_cast<std::size_t>(crop_count));
    EventPair output_copy_event;
    output_copy_event.start(stream);
    STITCH_CUDA_CHECK(cudaMemcpyAsync(pinned_output.data(),d_cropped.data(),
                                      static_cast<std::size_t>(crop_count),cudaMemcpyDeviceToHost,stream));
    output_copy_event.stop(stream);
    if (panorama_d2h_ms) *panorama_d2h_ms = output_copy_event.elapsed();
    STITCH_CUDA_CHECK(cudaStreamSynchronize(stream));
    std::memcpy(output.pixels.data(),pinned_output.data(),static_cast<std::size_t>(crop_count));
    if(crop_diagnostics) {
        crop_diagnostics->canvas_width=canvas_w; crop_diagnostics->canvas_height=canvas_h;
        crop_diagnostics->crop_x=bounds.min_x; crop_diagnostics->crop_y=bounds.min_y;
        crop_diagnostics->crop_width=crop_w; crop_diagnostics->crop_height=crop_h;
        crop_diagnostics->valid_pixels_before_crop=static_cast<std::size_t>(bounds.valid_count);
        crop_diagnostics->valid_pixels_retained=static_cast<std::size_t>(bounds.valid_count);
        crop_diagnostics->valid_pixel_retention_ratio=1.0;
        crop_diagnostics->policy="preserve_all_valid_content";
    }
    return output;
}

} // namespace

PipelineResult runPipelineCuda(const Image& image_a, const Image& image_b,
                               int working_dimension, int holdout_offset,
                               const RenderOptions& render_options) {
    checkImage(image_a,"A"); checkImage(image_b,"B");
    if(working_dimension<256 || working_dimension>8192) throw std::invalid_argument("The working dimension must be in [256,8192].");
    if(holdout_offset<0 || holdout_offset>15) throw std::invalid_argument("Validation offset must be in [0,15].");

    PipelineResult result;
    const auto total_start=Clock::now();
    result.stats.native_width_a=image_a.width; result.stats.native_height_a=image_a.height;
    result.stats.native_width_b=image_b.width; result.stats.native_height_b=image_b.height;
    result.stats.working_dimension=working_dimension; result.stats.holdout_offset=holdout_offset;

    StreamOwner stream_a,stream_b,control;
    FeatureBranch branch_a,branch_b;
    RuntimeScaleConfig policy_a,policy_b;
    // RuntimeScaleConfig depends on the working dimensions, as in CPU V0.
    bool area_unused=false;
    resizeGeometry(image_a,working_dimension,branch_a.working_width,branch_a.working_height,area_unused);
    resizeGeometry(image_b,working_dimension,branch_b.working_width,branch_b.working_height,area_unused);
    policy_a=makeRuntimeScaleConfig(branch_a.working_width,branch_a.working_height);
    policy_b=makeRuntimeScaleConfig(branch_b.working_width,branch_b.working_height);
    result.stats.working_width_a=branch_a.working_width; result.stats.working_height_a=branch_a.working_height;
    result.stats.working_width_b=branch_b.working_width; result.stats.working_height_b=branch_b.working_height;
    result.stats.feature_budget_a=policy_a.max_features_total; result.stats.feature_budget_b=policy_b.max_features_total;
    result.stats.preprocess_sigma_px=policy_a.preprocess_sigma_px;

    EventPair h2d_a,h2d_b,resample_a,resample_b,preprocess_a,preprocess_b;
    EventPair detect_a,detect_b,describe_a,describe_b;
    // Allocate all resources for both independent image branches before queuing
    // work. Legacy cudaMalloc can synchronize the device, so allocating B after
    // launching A kernels would undermine the intended stream overlap.
    branch_a.native_width=image_a.width; branch_a.native_height=image_a.height;
    branch_b.native_width=image_b.width; branch_b.native_height=image_b.height;
    branch_a.d_native_rgb.resize(image_a.pixels.size());
    branch_b.d_native_rgb.resize(image_b.pixels.size());
    branch_a.d_working_rgb.resize(static_cast<std::size_t>(branch_a.working_width)*branch_a.working_height*3);
    branch_b.d_working_rgb.resize(static_cast<std::size_t>(branch_b.working_width)*branch_b.working_height*3);
    allocatePreprocess(branch_a);
    allocatePreprocess(branch_b);
    allocateScaleSpaceAndHarris(branch_a,policy_a);
    allocateScaleSpaceAndHarris(branch_b,policy_b);

    // Page-locked staging buffers allow the two native images to upload concurrently.
    PinnedHostBuffer<std::uint8_t> pinned_input_a(image_a.pixels.size());
    PinnedHostBuffer<std::uint8_t> pinned_input_b(image_b.pixels.size());
    std::memcpy(pinned_input_a.data(), image_a.pixels.data(), image_a.pixels.size());
    std::memcpy(pinned_input_b.data(), image_b.pixels.data(), image_b.pixels.size());
    bool area_a=false,area_b=false;
    resizeGeometry(image_a,working_dimension,branch_a.working_width,branch_a.working_height,area_a);
    resizeGeometry(image_b,working_dimension,branch_b.working_width,branch_b.working_height,area_b);

    h2d_a.start(stream_a.value); h2d_b.start(stream_b.value);
    STITCH_CUDA_CHECK(cudaMemcpyAsync(branch_a.d_native_rgb.data(),pinned_input_a.data(),image_a.pixels.size(),cudaMemcpyHostToDevice,stream_a.value));
    STITCH_CUDA_CHECK(cudaMemcpyAsync(branch_b.d_native_rgb.data(),pinned_input_b.data(),image_b.pixels.size(),cudaMemcpyHostToDevice,stream_b.value));
    h2d_a.stop(stream_a.value); h2d_b.stop(stream_b.value);

    resample_a.start(stream_a.value); resample_b.start(stream_b.value);
    auto enqueue_resize=[&](FeatureBranch& branch,const Image& src,bool area,cudaStream_t s){
        const std::size_t bytes=static_cast<std::size_t>(branch.working_width)*branch.working_height*3;
        if(src.width==branch.working_width && src.height==branch.working_height)
            STITCH_CUDA_CHECK(cudaMemcpyAsync(branch.d_working_rgb.data(),branch.d_native_rgb.data(),bytes,cudaMemcpyDeviceToDevice,s));
        else {
            const int n=branch.working_width*branch.working_height;
            resizeRgbKernel<<<(n+kThreads-1)/kThreads,kThreads,0,s>>>(branch.d_native_rgb.data(),src.width,src.height,
                branch.d_working_rgb.data(),branch.working_width,branch.working_height,area?1:0);
            STITCH_CUDA_CHECK_LAST_KERNEL();
        }
    };
    enqueue_resize(branch_a,image_a,area_a,stream_a.value);
    enqueue_resize(branch_b,image_b,area_b,stream_b.value);
    resample_a.stop(stream_a.value); resample_b.stop(stream_b.value);

    preprocess_a.start(stream_a.value); preprocess_b.start(stream_b.value);
    enqueuePreprocess(branch_a,stream_a.value);
    enqueuePreprocess(branch_b,stream_b.value);
    preprocess_a.stop(stream_a.value); preprocess_b.stop(stream_b.value);

    const auto detect_wall_start = Clock::now();
    detect_a.start(stream_a.value); detect_b.start(stream_b.value);
    enqueueScaleSpaceAndHarris(branch_a,stream_a.value);
    enqueueScaleSpaceAndHarris(branch_b,stream_b.value);
    detect_a.stop(stream_a.value); detect_b.stop(stream_b.value);
    // The two detection streams complete independently. Candidate collection and cell quotas
    // are compact host-side post-processing; pixel response/NMS have already run on GPU.
    STITCH_CUDA_CHECK(cudaStreamSynchronize(stream_a.value));
    STITCH_CUDA_CHECK(cudaStreamSynchronize(stream_b.value));
    retrieveHarrisCandidates(branch_a,stream_a.value,policy_a);
    retrieveHarrisCandidates(branch_b,stream_b.value,policy_b);

    // Descriptor buffers and CUB scratch for both branches are allocated only after
    // Harris completes, but before either descriptor stream starts enqueueing kernels.
    allocateDescriptorBuffers(branch_a);
    allocateDescriptorBuffers(branch_b);
    describe_a.start(stream_a.value); describe_b.start(stream_b.value);
    enqueueDescriptor(branch_a,stream_a.value);
    enqueueDescriptor(branch_b,stream_b.value);
    enqueueDescriptorCompaction(branch_a,stream_a.value);
    enqueueDescriptorCompaction(branch_b,stream_b.value);
    retrieveDescriptors(branch_a,stream_a.value);
    retrieveDescriptors(branch_b,stream_b.value);
    describe_a.stop(stream_a.value); describe_b.stop(stream_b.value);

    result.times.input_images_h2d_ms=maxElapsed(h2d_a,h2d_b);
    result.times.resample_ms=maxElapsed(resample_a,resample_b);
    result.times.preprocess_ms=maxElapsed(preprocess_a,preprocess_b);
    // Include device Harris/NMS plus the compact host-side candidate selection
    // (cell quotas and global duplicate filtering) in the detection stage latency.
    result.times.detect_ms=std::max<double>(maxElapsed(detect_a,detect_b),
        std::chrono::duration<double,std::milli>(Clock::now()-detect_wall_start).count());
    result.times.describe_ms=maxElapsed(describe_a,describe_b);
    result.stats.keypoints_a=branch_a.selected_keypoints.size(); result.stats.keypoints_b=branch_b.selected_keypoints.size();
    result.stats.descriptors_a=branch_a.host_features.size(); result.stats.descriptors_b=branch_b.host_features.size();
    for(const auto& kp:branch_a.selected_keypoints) if(kp.octave>=0 && kp.octave<5) ++result.stats.keypoints_by_octave_a[static_cast<std::size_t>(kp.octave)];
    for(const auto& kp:branch_b.selected_keypoints) if(kp.octave>=0 && kp.octave<5) ++result.stats.keypoints_by_octave_b[static_cast<std::size_t>(kp.octave)];

    // Descriptor branches have finished; from Matching onward all work depends on both images.
    cudaEvent_t ready_a=nullptr,ready_b=nullptr;
    STITCH_CUDA_CHECK(cudaEventCreateWithFlags(&ready_a,cudaEventDisableTiming));
    STITCH_CUDA_CHECK(cudaEventCreateWithFlags(&ready_b,cudaEventDisableTiming));
    STITCH_CUDA_CHECK(cudaEventRecord(ready_a,stream_a.value));
    STITCH_CUDA_CHECK(cudaEventRecord(ready_b,stream_b.value));
    STITCH_CUDA_CHECK(cudaStreamWaitEvent(control.value,ready_a,0));
    STITCH_CUDA_CHECK(cudaStreamWaitEvent(control.value,ready_b,0));

    CudaEventTimer matching_timer;
    matching_timer.start(control.value);
    const auto matching_host_start=Clock::now();
    const std::vector<Match> matches=gpuMatching(branch_a,branch_b,
                                                  result.stats.matching,control.value);
    matching_timer.stop();
    result.times.matching_ms=matching_timer.elapsedMilliseconds();
    result.times.matching_ms=std::max(result.times.matching_ms,
        std::chrono::duration<double,std::milli>(Clock::now()-matching_host_start).count());
    result.stats.good_matches=matches.size();

    const auto split_start=Clock::now();
    const SpatialMatchSplit split=splitMatchesForValidation(matches,branch_a.host_features,branch_b.host_features,
        image_a.width,image_a.height,image_b.width,image_b.height,holdout_offset);
    result.times.match_split_ms=std::chrono::duration<double,std::milli>(Clock::now()-split_start).count();
    result.stats.raw_training_matches=split.training.size(); result.stats.raw_holdout_matches=split.validation.size();

    const double maximum_dimension=static_cast<double>(std::max({image_a.width,image_a.height,image_b.width,image_b.height}));
    const double ransac_threshold=scaleReferencePixelThreshold(
        Config::ransac_reprojection_threshold_reference_px,maximum_dimension,working_dimension);
    result.stats.ransac_threshold_px=ransac_threshold;
    CudaEventTimer homography_timer; homography_timer.start(control.value);
    const auto homography_host_start = Clock::now();
    HomographyResult homography;
    const bool homography_ok=gpuHomographyRansac(branch_a.host_features,branch_b.host_features,
                                                 split.training,ransac_threshold,homography,control.value);
    homography_timer.stop();
    result.times.homography_ms=std::max<double>(homography_timer.elapsedMilliseconds(),
        std::chrono::duration<double,std::milli>(Clock::now()-homography_host_start).count());
    if(!homography_ok) {
        result.success=false;
        result.failure_reason="CUDA Homography RANSAC could not find at least 12 consistent training matches.";
        result.stats.quality.status="FAIL";
        result.stats.quality.failures.push_back(result.failure_reason);
        result.times.total_ms=std::chrono::duration<double,std::milli>(Clock::now()-total_start).count();
        (void)cudaEventDestroy(ready_a); (void)cudaEventDestroy(ready_b);
        result.times.cuda_stage_device_span_sum_ms=maxElapsed(resample_a,resample_b)+maxElapsed(preprocess_a,preprocess_b)+
            maxElapsed(detect_a,detect_b)+maxElapsed(describe_a,describe_b)+matching_timer.elapsedMilliseconds()+
            homography_timer.elapsedMilliseconds();
        return result;
    }
    result.estimated_homography_b_to_a=homography.b_to_a; result.has_estimated_homography=true;
    result.stats.inliers=homography.inlier_match_indices.size(); result.stats.inlier_rmse=homography.rmse;
    std::vector<PointCorrespondence> validation_points;
    validation_points.reserve(split.validation.size());
    for(const Match& m:split.validation) {
        const auto& a=branch_a.host_features[static_cast<std::size_t>(m.index_a)].keypoint;
        const auto& b=branch_b.host_features[static_cast<std::size_t>(m.index_b)].keypoint;
        validation_points.push_back({a.x,a.y,b.x,b.y});
    }
    result.stats.homography_validation=evaluateHomographyHoldout(homography.b_to_a,validation_points,ransac_threshold);

    CudaEventTimer render_timer; render_timer.start(control.value);
    const auto render_host_start = Clock::now();
    const RuntimeScaleConfig render_policy=makeRuntimeScaleConfig(std::max(image_a.width,image_b.width),
                                                                   std::max(image_a.height,image_b.height));
    result.stats.blend_radius_px=render_policy.blend_radius_px;
    result.panorama=gpuWarpBlend(image_a,image_b,homography.b_to_a,branch_a.d_native_rgb,branch_b.d_native_rgb,
                                 &result.stats.crop,render_options,control.value,&result.times.final_panorama_d2h_ms);
    render_timer.stop();
    result.times.warp_blend_ms=std::max<double>(render_timer.elapsedMilliseconds(),
        std::chrono::duration<double,std::milli>(Clock::now()-render_host_start).count());
    result.stats.output_width=result.panorama.width; result.stats.output_height=result.panorama.height;
    result.success=!result.panorama.empty();
    if(!result.success) result.failure_reason="CUDA warp and blend did not produce a panorama.";
    const auto quality_start=Clock::now();
    result.stats.quality=evaluatePanoramaQuality(result.stats.homography_validation,
        image_a.width,image_a.height,image_b.width,image_b.height,result.success);
    result.times.quality_ms=std::chrono::duration<double,std::milli>(Clock::now()-quality_start).count();
    result.times.total_ms=std::chrono::duration<double,std::milli>(Clock::now()-total_start).count();
    result.times.cuda_stage_device_span_sum_ms=maxElapsed(resample_a,resample_b)+maxElapsed(preprocess_a,preprocess_b)+
        maxElapsed(detect_a,detect_b)+maxElapsed(describe_a,describe_b)+matching_timer.elapsedMilliseconds()+
        homography_timer.elapsedMilliseconds()+render_timer.elapsedMilliseconds();
    (void)cudaEventDestroy(ready_a); (void)cudaEventDestroy(ready_b);
    return result;
}

} // namespace stitch::cuda_backend
