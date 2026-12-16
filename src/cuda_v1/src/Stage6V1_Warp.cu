// -----------------------------------------------------------------------------
// STAGE 6 — CUDA V1 BASIC KERNELS
// WARP + EXPOSURE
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


// Inverse-map từng pixel canvas về ảnh A và B rồi bilinear sample. Hai validity mask ghi rõ pixel nào có dữ liệu hợp lệ từ mỗi ảnh.
// Mapping: một thread tạo một pixel canvas và hai validity flags.
__global__ void inverseWarpKernel(const std::uint8_t* src_a, int aw, int ah,
                                  const std::uint8_t* src_b, int bw, int bh,
                                  std::uint8_t* warped_a, std::uint8_t* warped_b,
                                  std::uint8_t* valid_a, std::uint8_t* valid_b,
                                  int canvas_w, int canvas_h,
                                  const double* canvas_to_a, const double* canvas_to_b) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= canvas_w * canvas_h) return;
    const int x = i % canvas_w, y = i / canvas_w;
    // Inverse mapping: mỗi pixel canvas độc lập tra ngược về tọa độ nguồn.
    // Hệ số homography đã được tính ở host và upload một lần cho stage.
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

// Wrapper host cho InverseWarpKernel: truyền buffer, kích thước và grid/block xuống kernel;
// stream quyết định thứ tự thực thi, còn STITCH_CUDA_CHECK_LAST_KERNEL kiểm tra lỗi launch.
void launchInverseWarpKernel(
    const std::uint8_t* src_a,
    int aw,
    int ah,
    const std::uint8_t* src_b,
    int bw,
    int bh,
    std::uint8_t* warped_a,
    std::uint8_t* warped_b,
    std::uint8_t* valid_a,
    std::uint8_t* valid_b,
    int canvas_w,
    int canvas_h,
    const double* canvas_to_a,
    const double* canvas_to_b,
    int blocks,
    int threads,
    cudaStream_t stream) {
    inverseWarpKernel<<<blocks, threads, 0, stream>>>(src_a, aw, ah, src_b, bw, bh, warped_a, warped_b, valid_a, valid_b, canvas_w, canvas_h, canvas_to_a, canvas_to_b);
    STITCH_CUDA_CHECK_LAST_KERNEL();
}

// Lấy mẫu thưa trong vùng overlap, loại pixel quá tối/sáng và chênh lệch màu lớn, sau đó ghi tỷ lệ luminance ứng viên để host lấy median robust.
// Mapping: một thread xử lý một vị trí lấy mẫu exposure thưa.
__global__ void collectExposureRatiosKernel(const std::uint8_t* a, const std::uint8_t* b,
                                            const std::uint8_t* valid_a, const std::uint8_t* valid_b,
                                            int width, int height, float* ratios, int sample_w, int sample_h) {
    const int s = blockIdx.x * blockDim.x + threadIdx.x;
    if (s >= sample_w * sample_h) return;
    // Lấy mẫu thưa mỗi 6 pixel, bắt đầu lệch 2 pixel so với biên canvas.
    // Các tỷ lệ hợp lệ được host lọc NaN và lấy median robust.
    const int x = 2 + (s % sample_w) * 6;
    const int y = 2 + (s / sample_w) * 6;
    if (x >= width || y >= height) { ratios[s] = quietNaNF(); return; }
    const int i = y * width + x;
    if (!valid_a[i] || !valid_b[i]) { ratios[s] = quietNaNF(); return; }
    const std::uint8_t* pa = a + static_cast<std::size_t>(i) * 3;
    const std::uint8_t* pb = b + static_cast<std::size_t>(i) * 3;
    const float la = 0.299f * pa[0] + 0.587f * pa[1] + 0.114f * pa[2];
    const float lb = 0.299f * pb[0] + 0.587f * pb[1] + 0.114f * pb[2];
    const float colour_distance = (abs(static_cast<int>(pa[0]) - static_cast<int>(pb[0])) +
                                   abs(static_cast<int>(pa[1]) - static_cast<int>(pb[1])) +
                                   abs(static_cast<int>(pa[2]) - static_cast<int>(pb[2]))) / 3.0f;
    if (la < 25.0f || la > 230.0f || lb < 25.0f || lb > 230.0f || colour_distance > 32.0f) {
        ratios[s] = quietNaNF(); return;
    }
    ratios[s] = la / fmaxf(lb, 1.0f);
}

// Wrapper host cho CollectExposureRatiosKernel: truyền buffer, kích thước và grid/block xuống kernel;
// stream quyết định thứ tự thực thi, còn STITCH_CUDA_CHECK_LAST_KERNEL kiểm tra lỗi launch.
void launchCollectExposureRatiosKernel(
    const std::uint8_t* a,
    const std::uint8_t* b,
    const std::uint8_t* valid_a,
    const std::uint8_t* valid_b,
    int width,
    int height,
    float* ratios,
    int sample_w,
    int sample_h,
    int blocks,
    int threads,
    cudaStream_t stream) {
    collectExposureRatiosKernel<<<blocks, threads, 0, stream>>>(a, b, valid_a, valid_b, width, height, ratios, sample_w, sample_h);
    STITCH_CUDA_CHECK_LAST_KERNEL();
}

// Áp dụng gain luminance lên pixel hợp lệ của ảnh warped. Mỗi thread xử lý một pixel RGB; pixel ngoài mask không bị sửa.
// Mapping: một thread cập nhật một pixel RGB hợp lệ.
__global__ void applyExposureGainKernel(std::uint8_t* image, const std::uint8_t* mask,
                                        int count, float gain) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count || !mask[i] || fabsf(gain - 1.0f) < 1e-4f) return;
    std::uint8_t* p = image + static_cast<std::size_t>(i) * 3;
    for (int c = 0; c < 3; ++c)
        p[c] = static_cast<std::uint8_t>(clampInt(static_cast<int>(roundf(p[c] * gain)), 0, 255));
}

// Wrapper host cho ApplyExposureGainKernel: truyền buffer, kích thước và grid/block xuống kernel;
// stream quyết định thứ tự thực thi, còn STITCH_CUDA_CHECK_LAST_KERNEL kiểm tra lỗi launch.
void launchApplyExposureGainKernel(
    std::uint8_t* image,
    const std::uint8_t* mask,
    int count,
    float gain,
    int blocks,
    int threads,
    cudaStream_t stream) {
    applyExposureGainKernel<<<blocks, threads, 0, stream>>>(image, mask, count, gain);
    STITCH_CUDA_CHECK_LAST_KERNEL();
}


} // namespace stitch::cuda_backend::v1_detail
