// -----------------------------------------------------------------------------
// STAGE 6 — CUDA V1 BASIC KERNELS
// SEAM ENERGY + DYNAMIC PROGRAMMING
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
// Chuyển một ảnh RGB warped thành grayscale float để tính gradient dùng trong seam energy.
// Mapping: một thread chuyển một pixel RGB thành grayscale.
__global__ void seamGrayKernel(const std::uint8_t* image, float* gray, int count) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    const std::uint8_t* p = image + static_cast<std::size_t>(i) * 3;
    gray[i] = 0.299f * p[0] + 0.587f * p[1] + 0.114f * p[2];
}

// Wrapper host cho SeamGrayKernel: truyền buffer, kích thước và grid/block xuống kernel;
// stream quyết định thứ tự thực thi, còn STITCH_CUDA_CHECK_LAST_KERNEL kiểm tra lỗi launch.
void launchSeamGrayKernel(
    const std::uint8_t* image,
    float* gray,
    int count,
    int blocks,
    int threads,
    cudaStream_t stream) {
    seamGrayKernel<<<blocks, threads, 0, stream>>>(image, gray, count);
    STITCH_CUDA_CHECK_LAST_KERNEL();
}

// Tính gradient X/Y trên ảnh grayscale bằng sai phân trung tâm. Mỗi thread xử lý một pixel.
// Mapping: một thread tính gradient cho một pixel grayscale.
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

// Wrapper host cho SeamGradientFromGrayKernel: truyền buffer, kích thước và grid/block xuống kernel;
// stream quyết định thứ tự thực thi, còn STITCH_CUDA_CHECK_LAST_KERNEL kiểm tra lỗi launch.
void launchSeamGradientFromGrayKernel(
    const float* gray,
    float* gx,
    float* gy,
    int width,
    int height,
    int blocks,
    int threads,
    cudaStream_t stream) {
    seamGradientFromGrayKernel<<<blocks, threads, 0, stream>>>(gray, gx, gy, width, height);
    STITCH_CUDA_CHECK_LAST_KERNEL();
}

// Tìm biên trái/phải của vùng overlap cho từng hàng. Mỗi thread xử lý một hàng canvas.
// Mapping: một thread xử lý một hàng và tìm [left,right] overlap.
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

// Wrapper host cho RowOverlapBoundsKernel: truyền buffer, kích thước và grid/block xuống kernel;
// stream quyết định thứ tự thực thi, còn STITCH_CUDA_CHECK_LAST_KERNEL kiểm tra lỗi launch.
void launchRowOverlapBoundsKernel(
    const std::uint8_t* va,
    const std::uint8_t* vb,
    int width,
    int height,
    int* row_min,
    int* row_max,
    int blocks,
    int threads,
    cudaStream_t stream) {
    rowOverlapBoundsKernel<<<blocks, threads, 0, stream>>>(va, vb, width, height, row_min, row_max);
    STITCH_CUDA_CHECK_LAST_KERNEL();
}

// Tính năng lượng seam từ khác biệt màu, gradient, edge/boundary penalty và validity mask cho từng pixel overlap.
// Mapping: một thread tính seam energy cho một pixel canvas.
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

// Wrapper host cho SeamEnergyKernel: truyền buffer, kích thước và grid/block xuống kernel;
// stream quyết định thứ tự thực thi, còn STITCH_CUDA_CHECK_LAST_KERNEL kiểm tra lỗi launch.
void launchSeamEnergyKernel(
    const std::uint8_t* a,
    const std::uint8_t* b,
    const std::uint8_t* va,
    const std::uint8_t* vb,
    const float* gxa,
    const float* gya,
    const float* gxb,
    const float* gyb,
    const int* row_min,
    const int* row_max,
    float* energy,
    int width,
    int height,
    int blocks,
    int threads,
    cudaStream_t stream) {
    seamEnergyKernel<<<blocks, threads, 0, stream>>>(a, b, va, vb, gxa, gya, gxb, gyb, row_min, row_max, energy, width, height);
    STITCH_CUDA_CHECK_LAST_KERNEL();
}

// Tính recurrence DP theo chiều dọc ROI. Một CUDA block xử lý các cột và đồng bộ giữa các hàng vì hàng hiện tại phụ thuộc hàng trước.
// Mapping: một CUDA block xử lý toàn bộ ROI; threads chia cột và đồng bộ theo hàng.
__global__ void seamDynamicProgrammingKernel(const float* energy,
                                              const int* row_min, const int* row_max,
                                              int min_y, int max_y, int min_x, int roi_width,
                                              double* cost_a, double* cost_b,
                                              double* final_cost, signed char* backtrack,
                                              int width) {
    if (blockIdx.x != 0) return;
    // DP có dependency theo hàng. Một block sở hữu toàn bộ ROI theo chiều dọc;
    // các thread chia cột, đồng bộ giữa mỗi hàng bằng __syncthreads().
    // Cách này ưu tiên tính đúng và dễ hiểu cho V1, chưa tối ưu occupancy.
    double* previous = cost_a;
    double* current = cost_b;
    for (int ry = 0; ry <= max_y - min_y; ++ry) {
        const int y = min_y + ry;
        const int row_l = row_min[y], row_r = row_max[y];
        for (int rx = threadIdx.x; rx < roi_width; rx += blockDim.x) {
            // Hàng không có overlap: giữ chi phí vô cực để đường seam không đi qua.
            if (row_r < row_l) {
                current[rx] = (ry == 0) ? positiveInfinityD() : previous[rx];
                if (ry > 0) backtrack[static_cast<std::size_t>(ry) * roi_width + rx] = 0;
                continue;
            }
            const int x = min_x + rx;
            if (x < row_l || x > row_r) { current[rx] = positiveInfinityD(); continue; }
            const double e = energy[y * width + x];
            // V0 skips invalid overlap pixels entirely (their DP cost remains +inf).
            // Do not treat the large energy sentinel as a valid path cost.
            // CPU V0 bỏ pixel invalid hoàn toàn; không được cộng sentinel lớn như
            // một đường đi hợp lệ vì nó có thể tạo seam xuyên vùng không overlap.
            if (e >= static_cast<double>(Config::seam_invalid_overlap_penalty)) {
                current[rx] = positiveInfinityD();
                if (ry > 0) backtrack[static_cast<std::size_t>(ry) * roi_width + rx] = 0;
                continue;
            }
            if (ry == 0) { current[rx] = e; continue; }
            // Tìm predecessor trong x-2..x+2; thêm penalty 0.20*|dx|
            // đúng recurrence của CPU findVerticalSeam().
            double best = positiveInfinityD();
            int best_dx = 0;
            for (int dx = -2; dx <= 2; ++dx) {
                const int px = rx + dx;
                if (px < 0 || px >= roi_width) continue;
                const double candidate = previous[px] + 0.20 * abs(dx);
                if (candidate < best) { best = candidate; best_dx = dx; }
            }
            current[rx] = isfinite(best) ? e + best : positiveInfinityD();
            backtrack[static_cast<std::size_t>(ry) * roi_width + rx] = static_cast<signed char>(best_dx);
        }
        __syncthreads();
        double* swap = previous; previous = current; current = swap;
        __syncthreads();
    }
    for (int rx = threadIdx.x; rx < roi_width; rx += blockDim.x) final_cost[rx] = previous[rx];
}

// Wrapper host cho SeamDynamicProgrammingKernel: truyền buffer, kích thước và grid/block xuống kernel;
// stream quyết định thứ tự thực thi, còn STITCH_CUDA_CHECK_LAST_KERNEL kiểm tra lỗi launch.
void launchSeamDynamicProgrammingKernel(
    const float* energy,
    const int* row_min,
    const int* row_max,
    int min_y,
    int max_y,
    int min_x,
    int roi_width,
    double* cost_a,
    double* cost_b,
    double* final_cost,
    signed char* backtrack,
    int width,
    int blocks,
    int threads,
    cudaStream_t stream) {
    seamDynamicProgrammingKernel<<<blocks, threads, 0, stream>>>(energy, row_min, row_max, min_y, max_y, min_x, roi_width, cost_a, cost_b, final_cost, backtrack, width);
    STITCH_CUDA_CHECK_LAST_KERNEL();
}

// Bắt đầu từ điểm cuối có cumulative cost nhỏ nhất và lần theo backtrack table để khôi phục đường seam theo từng hàng.
// Mapping: một thread thực hiện backtracking tuần tự từ cuối seam lên đầu.
__global__ void seamBacktrackKernel(const double* final_cost, const signed char* backtrack,
                                    int min_y, int max_y, int min_x, int roi_width,
                                    int width, int height, int* seam) {
    if (blockIdx.x != 0 || threadIdx.x != 0) return;
    for (int y = 0; y < height; ++y) seam[y] = width / 2;
    // Chọn endpoint có cumulative cost thấp nhất ở hàng cuối rồi lần ngược
    // backtrack offsets để khôi phục một x-coordinate cho từng hàng.
    if (max_y < min_y || roi_width <= 0) return;
    int end = 0;
    for (int x = 1; x < roi_width; ++x)
        if (final_cost[x] < final_cost[end]) end = x;
    if (!isfinite(final_cost[end])) return;
    int rx = end;
    // Backtrack từ dưới lên; giá trị lưu trong backtrack là delta x.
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

// Wrapper host cho SeamBacktrackKernel: truyền buffer, kích thước và grid/block xuống kernel;
// stream quyết định thứ tự thực thi, còn STITCH_CUDA_CHECK_LAST_KERNEL kiểm tra lỗi launch.
void launchSeamBacktrackKernel(
    const double* final_cost,
    const signed char* backtrack,
    int min_y,
    int max_y,
    int min_x,
    int roi_width,
    int width,
    int height,
    int* seam,
    int blocks,
    int threads,
    cudaStream_t stream) {
    seamBacktrackKernel<<<blocks, threads, 0, stream>>>(final_cost, backtrack, min_y, max_y, min_x, roi_width, width, height, seam);
    STITCH_CUDA_CHECK_LAST_KERNEL();
}

// Làm mượt seam bằng median filter cửa sổ năm hàng, giống hậu xử lý trong CPU V0.
// Mapping: một thread xử lý một hàng và median-filter cửa sổ 5 hàng.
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

// Wrapper host cho SeamMedianKernel: truyền buffer, kích thước và grid/block xuống kernel;
// stream quyết định thứ tự thực thi, còn STITCH_CUDA_CHECK_LAST_KERNEL kiểm tra lỗi launch.
void launchSeamMedianKernel(
    const int* input,
    int* output,
    int height,
    int min_y,
    int max_y,
    int blocks,
    int threads,
    cudaStream_t stream) {
    seamMedianKernel<<<blocks, threads, 0, stream>>>(input, output, height, min_y, max_y);
    STITCH_CUDA_CHECK_LAST_KERNEL();
}


} // namespace stitch::cuda_backend::v1_detail
