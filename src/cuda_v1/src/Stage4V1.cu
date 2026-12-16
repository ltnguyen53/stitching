// -----------------------------------------------------------------------------
// STAGE 4 — CUDA V1 BASIC KERNELS
// -----------------------------------------------------------------------------
#include "stitch_cuda/v1/cuda_v1_types.cuh"
#include "stitch_cuda/v1/cuda_v1_device_helpers.cuh"
#include "stitch_cuda/v1/stage_kernels.cuh"
#include "stitch_cuda/cuda_check.cuh"
#include "stitch/config.hpp"
#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>
#include <cstddef>

namespace stitch::cuda_backend::v1_detail {

// Tính squared L2 giữa từng cặp descriptor A/B. Một thread xử lý một cặp; double accumulator được giữ để gần với phép cộng của CPU V0.
// Mapping: một thread tính squared-L2 cho một cặp descriptor (i,j).
__global__ void pairwiseDistanceKernel(const DeviceFeature* a, int na,
                                       const DeviceFeature* b, int nb,
                                       float* distances, unsigned long long* scale_rejected) {
    const int pair = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = na * nb;
    if (pair >= total) return;
    const int i = pair / nb, j = pair % nb;
    // Loại scale-incompatible pair trước khi tốn chi phí tính 128 chiều.
    const float sa = fmaxf(a[i].scale, 1e-6f);
    const float sb = fmaxf(b[j].scale, 1e-6f);
    const float scale_ratio = fmaxf(sa, sb) / fminf(sa, sb);
    if (!a[i].valid || !b[j].valid || scale_ratio > Config::max_match_scale_ratio) {
        distances[pair] = positiveInfinityF();
        if (scale_ratio > Config::max_match_scale_ratio) atomicAdd(scale_rejected, 1ULL);
        return;
    }
    // CPU V0 accumulates squared L2 in double precision before returning float.
    // V0 cộng squared distance bằng double; giữ double accumulator để hạn chế
    // thay đổi thứ tự xếp hạng khi các descriptor có khoảng cách gần nhau.
    double sum = 0.0;
    for (int k = 0; k < 128; ++k) {
        const double diff = static_cast<double>(a[i].descriptor[k]) -
                            static_cast<double>(b[j].descriptor[k]);
        sum += diff * diff;
    }
    const double max_d2 = static_cast<double>(Config::max_descriptor_distance) *
                          Config::max_descriptor_distance;
    distances[pair] = sum <= max_d2 ? static_cast<float>(sum) : positiveInfinityF();
}

// Wrapper host cho PairwiseDistanceKernel: truyền buffer, kích thước và grid/block xuống kernel;
// stream quyết định thứ tự thực thi, còn STITCH_CUDA_CHECK_LAST_KERNEL kiểm tra lỗi launch.
void launchPairwiseDistanceKernel(
    const DeviceFeature* a,
    int na,
    const DeviceFeature* b,
    int nb,
    float* distances,
    unsigned long long* scale_rejected,
    int blocks,
    int threads,
    cudaStream_t stream) {
    pairwiseDistanceKernel<<<blocks, threads, 0, stream>>>(a, na, b, nb, distances, scale_rejected);
    STITCH_CUDA_CHECK_LAST_KERNEL();
}

// Tìm hai descriptor gần nhất cho mỗi query descriptor. reverse=0 duyệt theo hàng A→B; reverse=1 duyệt theo cột B→A.
// Mapping: một thread xử lý một query descriptor và tìm top-2 candidates.
__global__ void nearestTwoKernel(const float* distances, int na, int nb,
                                 DeviceNearest* nearest, int reverse) {
    const int query = blockIdx.x * blockDim.x + threadIdx.x;
    const int query_count = reverse ? nb : na;
    const int candidate_count = reverse ? na : nb;
    if (query >= query_count) return;
    // Duyệt index tăng dần và chỉ thay khi d < best: khi bằng nhau, index nhỏ hơn
    // được giữ trước, tạo tie-break xác định như vòng lặp CPU.
    DeviceNearest best{-1, positiveInfinityF(), -1, positiveInfinityF(), 0};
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
    // Distance đang là squared L2 nên ngưỡng Lowe cũng phải bình phương.
    const float ratio2 = Config::ratio_threshold * Config::ratio_threshold;
    best.ratio_pass = (best.best_index >= 0 && best.best_squared < ratio2 * second) ? 1 : 0;
    nearest[query] = best;
}

// Wrapper host cho NearestTwoKernel: truyền buffer, kích thước và grid/block xuống kernel;
// stream quyết định thứ tự thực thi, còn STITCH_CUDA_CHECK_LAST_KERNEL kiểm tra lỗi launch.
void launchNearestTwoKernel(
    const float* distances,
    int na,
    int nb,
    DeviceNearest* nearest,
    int reverse,
    int blocks,
    int threads,
    cudaStream_t stream) {
    nearestTwoKernel<<<blocks, threads, 0, stream>>>(distances, na, nb, nearest, reverse);
    STITCH_CUDA_CHECK_LAST_KERNEL();
}

// Áp dụng Lowe ratio và mutual cross-check từ hai bảng nearest-two. Mỗi thread kiểm tra một descriptor ở ảnh A và ghi một match hoặc invalid record.
// Mapping: một thread kiểm tra một descriptor A và ghi một match.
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
    // Cross-check: nearest-neighbor của B[j] phải quay lại đúng A[i],
    // đồng thời ratio test ở chiều ngược cũng phải đạt.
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

// Wrapper host cho RatioMutualKernel: truyền buffer, kích thước và grid/block xuống kernel;
// stream quyết định thứ tự thực thi, còn STITCH_CUDA_CHECK_LAST_KERNEL kiểm tra lỗi launch.
void launchRatioMutualKernel(
    const DeviceNearest* forward,
    const DeviceNearest* reverse,
    DeviceMatch* output,
    int na,
    int nb,
    int blocks,
    int threads,
    cudaStream_t stream) {
    ratioMutualKernel<<<blocks, threads, 0, stream>>>(forward, reverse, output, na, nb);
    STITCH_CUDA_CHECK_LAST_KERNEL();
}

} // namespace stitch::cuda_backend::v1_detail
