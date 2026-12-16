// -----------------------------------------------------------------------------
// STAGE 1 — CUDA V1 BASIC KERNELS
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

// Resize ảnh RGB đầu vào về working resolution. Mỗi thread ghi một pixel đầu ra; nhánh use_area thực hiện weighted box integration khi giảm ảnh, nhánh còn lại dùng bilinear interpolation.
// Mapping: một thread xử lý một pixel RGB đầu ra.
__global__ void resizeRgbKernel(const std::uint8_t* src, int src_w, int src_h,
                                std::uint8_t* dst, int dst_w, int dst_h,
                                int use_area) {
    const int out_index = blockIdx.x * blockDim.x + threadIdx.x;
    const int out_pixels = dst_w * dst_h;
    if (out_index >= out_pixels) return;
    const int ox = out_index % dst_w;
    const int oy = out_index / dst_w;
    std::uint8_t* out = dst + static_cast<std::size_t>(out_index) * 3;

    // Bilinear path: dùng quy ước tọa độ tâm pixel (x + 0.5), giống resample.cpp.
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

    // Area path: mỗi pixel output bao phủ một hình chữ nhật trong ảnh nguồn.
    // Tính phần giao giữa footprint output và từng pixel nguồn để lấy weighted average.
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

// Wrapper host cho ResizeRgbKernel: truyền buffer, kích thước và grid/block xuống kernel;
// stream quyết định thứ tự thực thi, còn STITCH_CUDA_CHECK_LAST_KERNEL kiểm tra lỗi launch.
void launchResizeRgbKernel(
    const std::uint8_t* src,
    int src_w,
    int src_h,
    std::uint8_t* dst,
    int dst_w,
    int dst_h,
    int use_area,
    int blocks,
    int threads,
    cudaStream_t stream) {
    resizeRgbKernel<<<blocks, threads, 0, stream>>>(src, src_w, src_h, dst, dst_w, dst_h, use_area);
    STITCH_CUDA_CHECK_LAST_KERNEL();
}

// Chuyển RGB interleaved sang ảnh grayscale float chuẩn hóa [0,1]. Mỗi thread xử lý một pixel, sử dụng đúng trọng số luminance mà V0 đang dùng.
// Mapping: một thread xử lý một pixel và ghi một giá trị grayscale.
__global__ void rgbToGrayKernel(const std::uint8_t* rgb, float* gray, int count) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    const std::uint8_t* p = rgb + static_cast<std::size_t>(i) * 3;
    gray[i] = (0.299f * p[0] + 0.587f * p[1] + 0.114f * p[2]) / 255.0f;
}

// Wrapper host cho RgbToGrayKernel: truyền buffer, kích thước và grid/block xuống kernel;
// stream quyết định thứ tự thực thi, còn STITCH_CUDA_CHECK_LAST_KERNEL kiểm tra lỗi launch.
void launchRgbToGrayKernel(
    const std::uint8_t* rgb,
    float* gray,
    int count,
    int blocks,
    int threads,
    cudaStream_t stream) {
    rgbToGrayKernel<<<blocks, threads, 0, stream>>>(rgb, gray, count);
    STITCH_CUDA_CHECK_LAST_KERNEL();
}

// Thực hiện lượt Gaussian convolution theo trục X. Mỗi thread tính một pixel, đọc các láng giềng ngang và ghi vào buffer trung gian; biên được clamp giống preprocess CPU.
// Mapping: một thread xử lý một pixel ở lượt lọc ngang.
__global__ void gaussianHorizontalKernel(const float* src, float* dst,
                                         int width, int height,
                                         const float* weights, int radius) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int count = width * height;
    if (i >= count) return;
    const int x = i % width, y = i / width;
    float sum = 0.0f;
    // Các weight đã được chuẩn hóa ở host; clamp biên thay vì đọc ngoài ảnh.
    for (int k = -radius; k <= radius; ++k) {
        const int xx = clampInt(x + k, 0, width - 1);
        sum += weights[k + radius] * src[y * width + xx];
    }
    dst[i] = sum;
}

// Wrapper host cho GaussianHorizontalKernel: truyền buffer, kích thước và grid/block xuống kernel;
// stream quyết định thứ tự thực thi, còn STITCH_CUDA_CHECK_LAST_KERNEL kiểm tra lỗi launch.
void launchGaussianHorizontalKernel(
    const float* src,
    float* dst,
    int width,
    int height,
    const float* weights,
    int radius,
    int blocks,
    int threads,
    cudaStream_t stream) {
    gaussianHorizontalKernel<<<blocks, threads, 0, stream>>>(src, dst, width, height, weights, radius);
    STITCH_CUDA_CHECK_LAST_KERNEL();
}

// Thực hiện lượt Gaussian convolution theo trục Y trên kết quả lượt ngang. Tách hai lượt giúp giữ Gaussian separable của V0 mà không cần shared memory ở V1.
// Mapping: một thread xử lý một pixel ở lượt lọc dọc.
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

// Wrapper host cho GaussianVerticalKernel: truyền buffer, kích thước và grid/block xuống kernel;
// stream quyết định thứ tự thực thi, còn STITCH_CUDA_CHECK_LAST_KERNEL kiểm tra lỗi launch.
void launchGaussianVerticalKernel(
    const float* src,
    float* dst,
    int width,
    int height,
    const float* weights,
    int radius,
    int blocks,
    int threads,
    cudaStream_t stream) {
    gaussianVerticalKernel<<<blocks, threads, 0, stream>>>(src, dst, width, height, weights, radius);
    STITCH_CUDA_CHECK_LAST_KERNEL();
}

} // namespace stitch::cuda_backend::v1_detail
