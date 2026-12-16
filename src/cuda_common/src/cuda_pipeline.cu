// Basic CUDA implementation of the six panorama stages.
// A/B branches run on independent streams through feature description. The streams
// join at descriptor matching; geometry and rendering then run on a coordinator stream.
#include "stitch_cuda/cuda_pipeline.hpp"

#include "stitch_cuda/cuda_buffer.cuh"
#include "stitch_cuda/cuda_check.cuh"
#include "stitch_cuda/cuda_timing.cuh"
#include "stitch_cuda/v1/cuda_v1_types.cuh"
#include "stitch_cuda/v1/stage_kernels.cuh"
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

using namespace v1_detail;

using Clock = std::chrono::steady_clock;
constexpr float kPi = 3.14159265358979323846f;
constexpr float kTwoPi = 2.0f * kPi;
constexpr int kThreads = 256;

// RAII cho hai CUDA events: đánh dấu đầu/cuối một stage trên stream và lấy elapsed time sau khi event kết thúc.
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
// Host staging buffer page-locked. cudaMemcpyAsync cần vùng host phù hợp để copy bất đồng bộ và cho phép overlap giữa hai stream.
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

// Lấy thời gian nhánh A/B theo max(A,B), vì hai stream chạy đồng thời; không cộng chúng như hai công đoạn tuần tự.
float maxElapsed(EventPair& a, EventPair& b) {
    const float ta = a.elapsed();
    const float tb = b.elapsed();
    return std::max(ta, tb);
}

// RAII quản lý non-blocking CUDA stream; mỗi ảnh A/B có stream riêng, control stream xử lý stage cần dữ liệu hai ảnh.
struct StreamOwner {
    cudaStream_t value = nullptr;
    StreamOwner() { STITCH_CUDA_CHECK(cudaStreamCreateWithFlags(&value, cudaStreamNonBlocking)); }
    ~StreamOwner() noexcept { if (value) (void)cudaStreamDestroy(value); }
    StreamOwner(const StreamOwner&) = delete;
    StreamOwner& operator=(const StreamOwner&) = delete;
};


// -----------------------------------------------------------------------------
// Stage 1: resampling and preprocessing
// -----------------------------------------------------------------------------


// -----------------------------------------------------------------------------
// Stage 2: multi-scale Harris detection. Feature ranking and the V0 cell quota
// policy are compact host-side bookkeeping; gradient, response and NMS are GPU.
// -----------------------------------------------------------------------------


struct HostCandidate {
    int x = 0, y = 0;
    float response = 0.0f, offset_x = 0.0f, offset_y = 0.0f;
};

// Device buffers and host candidate metadata belonging to one Harris pyramid level.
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

// All resources for one input image. A and B each own one instance and one
// non-blocking CUDA stream so preprocessing and feature extraction can overlap.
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

// Host-side deterministic Harris candidate ordering and per-cell quota bookkeeping.
// Giữ phần ranking/quota của Harris ở host: sort ứng viên theo response và quy tắc tie-break của V0, sau đó phân bổ theo cell.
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
// Allocate per-scale device buffers before either image stream enqueues work.
// Cấp phát buffer cho từng scale của Harris trước khi enqueue kernel để tránh allocation đồng bộ xen giữa hai stream.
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

// Enqueue the multi-scale Harris kernels for one image on its dedicated stream.
// Enqueue Gaussian pyramid, gradient products, Harris response, reduction max và NMS cho một ảnh trên stream tương ứng.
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
        launchGradientProductsKernel(current, level.ix2.data(), level.iy2.data(), level.ixy.data(), current_w, current_h, blocks, kThreads, stream);
        launchHarrisResponseKernel(level.ix2.data(), level.iy2.data(), level.ixy.data(), level.response.data(), current_w, current_h, Config::scale_space_border, Config::harris_window_radius, Config::harris_k, blocks, kThreads, stream);
        STITCH_CUDA_CHECK(cub::DeviceReduce::Max(level.reduce_temp.data(), level.reduce_temp_bytes,
            level.response.data(), level.maximum.data(), count, stream));
        launchHarrisNmsCandidateKernel(level.response.data(), level.maximum.data(), level.candidates.data(), level.candidate_count.data(), current_w, current_h, Config::scale_space_border, Config::nms_radius, Config::relative_harris_threshold, blocks, kThreads, stream);

        if (octave + 1 < branch.harris_levels.size()) {
            const int next_w = branch.harris_levels[octave + 1].width;
            const int next_h = branch.harris_levels[octave + 1].height;
            DeviceBuffer<float>& temp = branch.pyramid_temp[octave];
            DeviceBuffer<float>& blurred = branch.pyramid_blurred[octave];
            DeviceBuffer<float>& next = branch.pyramid[octave];
            launchGaussianHorizontalKernel(current, temp.data(), current_w, current_h, branch.d_pyramid_weights.data(), 2, blocks, kThreads, stream);
            launchGaussianVerticalKernel(temp.data(), blurred.data(), current_w, current_h, branch.d_pyramid_weights.data(), 2, blocks, kThreads, stream);
            const int next_count = next_w * next_h;
            launchPyramidDownsampleKernel(blurred.data(), next.data(), current_w, current_h, next_w, next_h, Config::scale_space_step, (next_count + kThreads - 1) / kThreads, kThreads, stream);
            current = next.data();
        }
    }
}

// Synchronize this image branch and retrieve only compact candidate metadata for host ordering.
// Đồng bộ đúng nhánh ảnh, copy danh sách candidate cần ranking về host và chọn keypoint theo quota; đây là bước bookkeeping nhỏ còn ở CPU.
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


// -----------------------------------------------------------------------------
// Stage 3: SIFT-like orientation, 4x4x8 descriptor and RootSIFT normalization.
// One CUDA thread handles one keypoint in this intentionally straightforward V1.
// -----------------------------------------------------------------------------


// -----------------------------------------------------------------------------
// Stage 4: brute-force squared-L2 matching, nearest two in both directions,
// Lowe ratio and mutual cross-check. Sorting and duplicate bookkeeping are host-side.
// -----------------------------------------------------------------------------


// -----------------------------------------------------------------------------
// Stage 5: normalized four-point DLT and RANSAC scoring on GPU.
// The host creates the deterministic PROSAC-like sample schedule and applies the
// early-stop decision in iteration order. Each hypothesis fit and its symmetric
// transfer-error scoring are performed by a CUDA thread.
// -----------------------------------------------------------------------------


// -----------------------------------------------------------------------------
// Stage 6: projective inverse warp, exposure gain, DP seam and multi-band blend.
// -----------------------------------------------------------------------------


// -----------------------------------------------------------------------------
// Host-side helpers: image preparation, per-branch feature extraction and
// small metadata operations needed to connect the device stages.
// -----------------------------------------------------------------------------
// Kiểm tra cấu trúc ảnh RGB và kích thước trước khi cấp phát/launch CUDA.
void checkImage(const Image& image, const char* label) {
    if (image.empty()) throw std::invalid_argument(std::string(label) + " image is empty or malformed.");
}

// Tính working dimensions và chọn Area/Bilinear bằng cùng policy với CPU V0; chỉ xử lý metadata scalar ở host.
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

// Tạo Gaussian weights đã chuẩn hóa trên host; kernel chỉ đọc mảng weights từ device.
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

// Cấp phát RGB working buffer, grayscale và intermediate cho hai lượt Gaussian separable.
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

// Enqueue grayscale and separable Gaussian preprocessing on the selected image stream.
// Enqueue grayscale và Gaussian horizontal/vertical cho một ảnh trên stream A hoặc B.
void enqueuePreprocess(FeatureBranch& branch, cudaStream_t stream) {
    const int count = branch.working_width * branch.working_height;
    int radius = 0;
    // Recreate the same radius from the already-created Gaussian weights.
    radius = static_cast<int>(branch.host_gaussian_weights.size() / 2);
    STITCH_CUDA_CHECK(cudaMemcpyAsync(branch.d_gaussian_weights.data(), branch.pinned_gaussian_weights.data(),
        branch.pinned_gaussian_weights.size() * sizeof(float), cudaMemcpyHostToDevice, stream));
    launchRgbToGrayKernel(branch.d_working_rgb.data(), branch.d_gray.data(), count, (count + kThreads - 1) / kThreads, kThreads, stream);
    launchGaussianHorizontalKernel(branch.d_gray.data(), branch.d_preprocess_temp.data(), branch.working_width, branch.working_height, branch.d_gaussian_weights.data(), radius, (count + kThreads - 1) / kThreads, kThreads, stream);
    launchGaussianVerticalKernel(branch.d_preprocess_temp.data(), branch.d_preprocess_blurred.data(), branch.working_width, branch.working_height, branch.d_gaussian_weights.data(), radius, (count + kThreads - 1) / kThreads, kThreads, stream);
    STITCH_CUDA_CHECK(cudaMemcpyAsync(branch.d_gray.data(), branch.d_preprocess_blurred.data(),
        static_cast<std::size_t>(count) * sizeof(float), cudaMemcpyDeviceToDevice, stream));
}

// Host-side utility cập nhật tọa độ/scale của feature theo quy ước pixel-center trước khi đưa vào hình học native.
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

// Allocate keypoint/descriptor buffers and CUB temporary storage before descriptor launch.
// Cấp phát keypoint, descriptor và scratch cho compact valid descriptors.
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

// Upload this branch's selected keypoints and launch one descriptor computation per point.
// Copy keypoint metadata lên GPU và enqueue kernel orientation + 128D descriptor + RootSIFT.
void enqueueDescriptor(FeatureBranch& branch, cudaStream_t stream) {
    const std::size_t count = branch.selected_keypoints.size();
    branch.feature_count = 0;
    if (count == 0) return;
    STITCH_CUDA_CHECK(cudaMemcpyAsync(branch.d_keypoints.data(), branch.host_keypoints_for_upload.data(),
        count * sizeof(DeviceKeypoint), cudaMemcpyHostToDevice, stream));
    launchDescribeKeypointsKernel(branch.d_gray.data(), branch.working_width, branch.working_height, branch.d_keypoints.data(), static_cast<int>(count), branch.d_features.data(), (static_cast<int>(count) + kThreads - 1) / kThreads, kThreads, stream);
}

// Dùng CUB DeviceSelect để loại descriptor invalid và giữ danh sách gọn trên device.
void enqueueDescriptorCompaction(FeatureBranch& branch, cudaStream_t stream) {
    const int input_count = static_cast<int>(branch.selected_keypoints.size());
    if (input_count <= 0) return;
    STITCH_CUDA_CHECK(cub::DeviceSelect::If(branch.d_select_temp.data(), branch.select_temp_bytes,
        branch.d_features.data(), branch.d_compact_features.data(), branch.d_selected_count.data(),
        input_count, IsValidDeviceFeature{}, stream));
}

// Read descriptor metadata needed by CPU validation; descriptor arrays stay resident on the GPU.
// Đồng bộ nhánh ảnh, lấy số feature compact và đưa metadata cần thống kê/điều phối về host.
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
    launchMapFeaturesToNativeKernel(branch.d_compact_features.data(), branch.feature_count, sx, sy, scale_support, (branch.feature_count + kThreads - 1) / kThreads, kThreads, stream);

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

// Run brute-force descriptor matching entirely on GPU and retrieve the compact match list.
// Matching GPU: pairwise L2, nearest-two hai chiều và ratio/mutual filtering; sau đó lấy match hợp lệ về host cho split/RANSAC orchestration.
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
    launchPairwiseDistanceKernel(d_a, na, d_b, nb, d_distances.data(), d_scale_rejected.data(), pair_blocks, kThreads, stream);
    launchNearestTwoKernel(d_distances.data(), na, nb, d_forward.data(), 0, (na + kThreads - 1) / kThreads, kThreads, stream);
    launchNearestTwoKernel(d_distances.data(), na, nb, d_reverse.data(), 1, (nb + kThreads - 1) / kThreads, kThreads, stream);
    launchRatioMutualKernel(d_forward.data(), d_reverse.data(), d_matches.data(), na, nb, (na + kThreads - 1) / kThreads, kThreads, stream);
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

// Kiểm tra bốn điểm sample có phân bố không gian đủ rộng trong cả hai ảnh để tránh hypothesis suy biến.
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

// Host điều phối sample schedule/PROSAC và adaptive stopping; DLT hypothesis scoring, symmetric error và refit được thực hiện bằng CUDA kernels.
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
    launchFitAndScoreHypothesesKernel(d_points.data(), point_count, d_samples.data(), iterations, threshold, d_results.data(), (iterations + 63) / 64, 64, stream);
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
        launchClassifyHomographyInliersKernel(d_points.data(), point_count, d_h.data(), d_inverse.data(), threshold, d_flags.data(), (point_count + kThreads - 1) / kThreads, kThreads, stream);
        std::vector<int> flags(static_cast<std::size_t>(point_count));
        STITCH_CUDA_CHECK(cudaMemcpyAsync(flags.data(), d_flags.data(), flags.size() * sizeof(int),
                                          cudaMemcpyDeviceToHost, stream));
        STITCH_CUDA_CHECK(cudaStreamSynchronize(stream));
        std::vector<int> inlier_indices;
        for (int i2 = 0; i2 < point_count; ++i2) if (flags[static_cast<std::size_t>(i2)]) inlier_indices.push_back(i2);
        if (inlier_indices.size() < Config::min_inliers) break;
        d_inliers.copyFromHost(inlier_indices.data(), inlier_indices.size());
        launchRefitHomographyKernel(d_points.data(), d_inliers.data(), static_cast<int>(inlier_indices.size()), d_h.data(), d_success.data(), 1, 1, stream);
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
    launchClassifyHomographyInliersKernel(d_points.data(), point_count, d_h.data(), d_inverse.data(), threshold, d_flags.data(), (point_count + kThreads - 1) / kThreads, kThreads, stream);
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

// Nghịch đảo Homography 3x3 ở host cho bước dựng inverse warp/canvas; không phải xử lý ảnh theo pixel.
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

// Nhân hai ma trận 3x3 ở host để kết hợp transform hình học của canvas.
Mat3 multiply3Host(const Mat3& a, const Mat3& b) {
    Mat3 c; c.v.fill(0.0);
    for (int r=0;r<3;++r) for (int k=0;k<3;++k) for (int col=0;col<3;++col) c(r,col)+=a(r,k)*b(k,col);
    return c;
}

// Chiếu bốn góc ảnh để tính bounding canvas và translation; đây là metadata scalar trước inverse warp.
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

// Tạo một Gaussian pyramid level trên device bằng hai kernel separable rồi downsample.
void gaussianDownsampleDevice(const float* src, int width, int height, int channels,
                              DeviceBuffer<float>& temp, DeviceBuffer<float>& output,
                              int out_w, int out_h, cudaStream_t stream) {
    const int in_count = width * height * channels;
    launchGaussianDownsampleFloatHorizontalKernel(src, temp.data(), width, height, channels, (in_count+kThreads-1)/kThreads, kThreads, stream);
    const int out_count = out_w * out_h * channels;
    launchGaussianDownsampleFloatVerticalKernel(temp.data(), output.data(), width, height, out_w, out_h, channels, (out_count+kThreads-1)/kThreads, kThreads, stream);
}

// Execute inverse warp, exposure, seam, multi-band reconstruction and crop for the final canvas.
// Stage rendering: inverse warp hai ảnh, exposure, DP seam, ownership, Multi-band blending, crop và copy panorama cuối về host.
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
    launchInverseWarpKernel(d_input_a.data(), image_a.width, image_a.height, d_input_b.data(), image_b.width, image_b.height, d_warp_a.data(), d_warp_b.data(), d_valid_a.data(), d_valid_b.data(), canvas_w, canvas_h, d_canvas_to_a.data(), d_canvas_to_b.data(), (pixels+kThreads-1)/kThreads, kThreads, stream);

    float exposure_gain = 1.0f;
    if (options.exposure_compensation) {
        const int sample_w = (canvas_w > 2) ? (canvas_w - 3) / 6 + 1 : 0;
        const int sample_h = (canvas_h > 2) ? (canvas_h - 3) / 6 + 1 : 0;
        const int sample_count = sample_w * sample_h;
        if (sample_count > 0) {
            DeviceBuffer<float> d_ratios(static_cast<std::size_t>(sample_count));
            launchCollectExposureRatiosKernel(d_warp_a.data(), d_warp_b.data(), d_valid_a.data(), d_valid_b.data(), canvas_w, canvas_h, d_ratios.data(), sample_w, sample_h, (sample_count+kThreads-1)/kThreads, kThreads, stream);
            std::vector<float> ratios(static_cast<std::size_t>(sample_count));
            STITCH_CUDA_CHECK(cudaMemcpyAsync(ratios.data(),d_ratios.data(),ratios.size()*sizeof(float),cudaMemcpyDeviceToHost,stream));
            STITCH_CUDA_CHECK(cudaStreamSynchronize(stream));
            ratios.erase(std::remove_if(ratios.begin(),ratios.end(),[](float v){return !std::isfinite(v);}),ratios.end());
            if (ratios.size() >= 64) {
                auto middle=ratios.begin()+static_cast<std::ptrdiff_t>(ratios.size()/2);
                std::nth_element(ratios.begin(),middle,ratios.end());
                exposure_gain=std::clamp(*middle,0.97f,1.03f);
            }
            launchApplyExposureGainKernel(d_warp_b.data(), d_valid_b.data(), pixels, exposure_gain, (pixels+kThreads-1)/kThreads, kThreads, stream);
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
        launchSeamGrayKernel(d_warp_a.data(), d_gray_a.data(), pixels, blocks, kThreads, stream);
        launchSeamGrayKernel(d_warp_b.data(), d_gray_b.data(), pixels, blocks, kThreads, stream);
        // Separate launchEs provide the global dependency barrier between gray
        // production and gradient sampling. A single kernel would race across blocks.
        launchSeamGradientFromGrayKernel(d_gray_a.data(), d_gxa.data(), d_gya.data(), canvas_w, canvas_h, blocks, kThreads, stream);
        launchSeamGradientFromGrayKernel(d_gray_b.data(), d_gxb.data(), d_gyb.data(), canvas_w, canvas_h, blocks, kThreads, stream);
        launchRowOverlapBoundsKernel(d_valid_a.data(), d_valid_b.data(), canvas_w, canvas_h, d_row_min.data(), d_row_max.data(), (canvas_h+kThreads-1)/kThreads, kThreads, stream);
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
            launchSeamEnergyKernel(d_warp_a.data(), d_warp_b.data(), d_valid_a.data(), d_valid_b.data(), d_gxa.data(), d_gya.data(), d_gxb.data(), d_gyb.data(), d_row_min.data(), d_row_max.data(), d_energy.data(), canvas_w, canvas_h, blocks, kThreads, stream);
            const int roi_w=max_x-min_x+1, roi_h=max_y-min_y+1;
            DeviceBuffer<double> d_cost_a(static_cast<std::size_t>(roi_w)),d_cost_b(static_cast<std::size_t>(roi_w)),d_final(static_cast<std::size_t>(roi_w));
            DeviceBuffer<signed char> d_back(static_cast<std::size_t>(roi_w)*roi_h);
            launchSeamDynamicProgrammingKernel(d_energy.data(), d_row_min.data(), d_row_max.data(), min_y, max_y, min_x, roi_w, d_cost_a.data(), d_cost_b.data(), d_final.data(), d_back.data(), canvas_w, 1, 256, stream);
            DeviceBuffer<int> d_seam_raw(static_cast<std::size_t>(canvas_h));
            launchSeamBacktrackKernel(d_final.data(), d_back.data(), min_y, max_y, min_x, roi_w, canvas_w, canvas_h, d_seam_raw.data(), 1, 1, stream);
            launchSeamMedianKernel(d_seam_raw.data(), d_seam.data(), canvas_h, min_y, max_y, (canvas_h+kThreads-1)/kThreads, kThreads, stream);
        } else {
            // V0's DP fallback for missing/short overlap is the canvas midpoint
            // for every row (distinct from the explicit overwrite-seam ablation).
            host_seam_upload.assign(static_cast<std::size_t>(canvas_h),canvas_w/2);
            STITCH_CUDA_CHECK(cudaMemcpyAsync(d_seam.data(),host_seam_upload.data(),host_seam_upload.size()*sizeof(int),cudaMemcpyHostToDevice,stream));
        }
    } else {
        // CPU-compatible overwrite midpoint seam when the ablation flag is disabled.
        DeviceBuffer<int> d_row_min(static_cast<std::size_t>(canvas_h)),d_row_max(static_cast<std::size_t>(canvas_h));
        launchRowOverlapBoundsKernel(d_valid_a.data(), d_valid_b.data(), canvas_w, canvas_h, d_row_min.data(), d_row_max.data(), (canvas_h+kThreads-1)/kThreads, kThreads, stream);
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
    launchComposePanoramaKernel(d_warp_a.data(), d_warp_b.data(), d_valid_a.data(), d_valid_b.data(), d_seam.data(), d_panorama.data(), canvas_w, canvas_h, (pixels+kThreads-1)/kThreads, kThreads, stream);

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
        launchBuildBlendPatchKernel(d_warp_a.data(), d_warp_b.data(), d_valid_a.data(), d_valid_b.data(), d_seam.data(), ga[0].data(), gb[0].data(), gm[0].data(), canvas_w, patch_x0, patch_w, canvas_h, blend_radius, (patch_w*canvas_h+kThreads-1)/kThreads, kThreads, stream);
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
            launchUpsampleFloatKernel(ga[static_cast<std::size_t>(l+1)].data(), up_a.back().data(), nw, nh, w, h, 3, (count+kThreads-1)/kThreads, kThreads, stream);
            launchUpsampleFloatKernel(gb[static_cast<std::size_t>(l+1)].data(), up_b.back().data(), nw, nh, w, h, 3, (count+kThreads-1)/kThreads, kThreads, stream);
            launchLaplacianKernel(ga[static_cast<std::size_t>(l)].data(), up_a.back().data(), lap_a.back().data(), count, (count+kThreads-1)/kThreads, kThreads, stream);
            launchLaplacianKernel(gb[static_cast<std::size_t>(l)].data(), up_b.back().data(), lap_b.back().data(), count, (count+kThreads-1)/kThreads, kThreads, stream);
        }
        DeviceBuffer<float> current(static_cast<std::size_t>(widths.back())*heights.back()*3);
        int coarse_pixels=widths.back()*heights.back();
        launchBlendCoarsestKernel(ga.back().data(), gb.back().data(), gm.back().data(), current.data(), coarse_pixels, (coarse_pixels*3+kThreads-1)/kThreads, kThreads, stream);
        for(int l=actual_levels-1;l>=0;--l) {
            const int w=widths[static_cast<std::size_t>(l)],h=heights[static_cast<std::size_t>(l)];
            const int count=w*h*3;
            DeviceBuffer<float> up(static_cast<std::size_t>(count));
            launchUpsampleFloatKernel(current.data(), up.data(), widths[static_cast<std::size_t>(l+1)], heights[static_cast<std::size_t>(l+1)], w, h, 3, (count+kThreads-1)/kThreads, kThreads, stream);
            DeviceBuffer<float> reconstructed(static_cast<std::size_t>(count));
            launchReconstructLevelKernel(up.data(), lap_a[static_cast<std::size_t>(l)].data(), lap_b[static_cast<std::size_t>(l)].data(), gm[static_cast<std::size_t>(l)].data(), reconstructed.data(), w*h, (count+kThreads-1)/kThreads, kThreads, stream);
            current=std::move(reconstructed);
        }
        DeviceBuffer<std::uint8_t> d_patch(static_cast<std::size_t>(patch_w)*canvas_h*3);
        const int patch_count=patch_w*canvas_h*3;
        launchFloatToRgbKernel(current.data(), d_patch.data(), patch_count, (patch_count+kThreads-1)/kThreads, kThreads, stream);
        launchCopyPatchKernel(d_patch.data(), d_panorama.data(), patch_x0, patch_w, canvas_w, canvas_h, (patch_count+kThreads-1)/kThreads, kThreads, stream);
    } else if (!options.multi_band_blending && seam_max>=seam_min && patch_w>0) {
        // Match the CPU V0 multiband-ablation fallback: smooth RGB feathering.
        DeviceBuffer<std::uint8_t> d_feather_patch(static_cast<std::size_t>(patch_w)*canvas_h*3);
        const int feather_pixels = patch_w * canvas_h;
        launchFeatherBlendPatchKernel(d_warp_a.data(), d_warp_b.data(), d_valid_a.data(), d_valid_b.data(), d_seam.data(), d_feather_patch.data(), canvas_w, patch_x0, 0, patch_w, canvas_h, blend_radius, (feather_pixels+kThreads-1)/kThreads, kThreads, stream);
        launchCopyPatchKernel(d_feather_patch.data(), d_panorama.data(), patch_x0, patch_w, canvas_w, canvas_h, (feather_pixels*3+kThreads-1)/kThreads, kThreads, stream);
    }

    DeviceBuffer<DeviceBounds> d_bounds(1);
    launchInitBoundsKernel(d_bounds.data(), canvas_w, canvas_h, 1, 1, stream);
    launchReduceBoundsKernel(d_valid_a.data(), d_valid_b.data(), d_bounds.data(), canvas_w, canvas_h, (pixels+kThreads-1)/kThreads, kThreads, stream);
    DeviceBounds bounds{};
    STITCH_CUDA_CHECK(cudaMemcpyAsync(&bounds,d_bounds.data(),sizeof(bounds),cudaMemcpyDeviceToHost,stream));
    STITCH_CUDA_CHECK(cudaStreamSynchronize(stream));
    if(bounds.max_x<bounds.min_x || bounds.max_y<bounds.min_y) {
        bounds.min_x=0; bounds.min_y=0; bounds.max_x=canvas_w-1; bounds.max_y=canvas_h-1;
    }
    const int crop_w=bounds.max_x-bounds.min_x+1,crop_h=bounds.max_y-bounds.min_y+1;
    DeviceBuffer<std::uint8_t> d_cropped(static_cast<std::size_t>(crop_w)*crop_h*3);
    const int crop_count=crop_w*crop_h*3;
    launchCropRgbKernel(d_panorama.data(), d_cropped.data(), canvas_w, bounds.min_x, bounds.min_y, crop_w, crop_h, (crop_count+kThreads-1)/kThreads, kThreads, stream);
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

// Full V1 entry point: overlap A/B streams through feature extraction, then join for shared stages.
// Entry point V1: tạo hai stream độc lập A/B, chạy feature branches song song, join trước Matching rồi thực hiện geometry/render trên control stream.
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
    // launchIng A kernels would undermine the intended stream overlap.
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
            launchResizeRgbKernel(branch.d_native_rgb.data(), src.width, src.height, branch.d_working_rgb.data(), branch.working_width, branch.working_height, area?1:0, (n+kThreads-1)/kThreads, kThreads, s);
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
