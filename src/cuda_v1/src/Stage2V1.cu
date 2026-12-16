// -----------------------------------------------------------------------------
// STAGE 2 — CUDA V1 BASIC KERNELS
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

// Device-only mathematical helpers used by this stage.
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


// Lấy mẫu ảnh đã blur tại scale tiếp theo. Mỗi thread tạo một pixel pyramid bằng bilinear sampling theo scale_step.
// Mapping: một thread tạo một pixel ở scale kế tiếp.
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

// Wrapper host cho PyramidDownsampleKernel: truyền buffer, kích thước và grid/block xuống kernel;
// stream quyết định thứ tự thực thi, còn STITCH_CUDA_CHECK_LAST_KERNEL kiểm tra lỗi launch.
void launchPyramidDownsampleKernel(
    const float* blurred,
    float* output,
    int src_w,
    int src_h,
    int dst_w,
    int dst_h,
    float scale_step,
    int blocks,
    int threads,
    cudaStream_t stream) {
    pyramidDownsampleKernel<<<blocks, threads, 0, stream>>>(blurred, output, src_w, src_h, dst_w, dst_h, scale_step);
    STITCH_CUDA_CHECK_LAST_KERNEL();
}

// Tính gradient Sobel-like Ix và Iy, sau đó tạo ba tích Ix², Iy², IxIy dùng trong ma trận moment Harris. Mỗi thread xử lý một pixel.
// Mapping: một thread xử lý một pixel và ghi Ix², Iy², IxIy.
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

// Wrapper host cho GradientProductsKernel: truyền buffer, kích thước và grid/block xuống kernel;
// stream quyết định thứ tự thực thi, còn STITCH_CUDA_CHECK_LAST_KERNEL kiểm tra lỗi launch.
void launchGradientProductsKernel(
    const float* gray,
    float* ix2,
    float* iy2,
    float* ixy,
    int width,
    int height,
    int blocks,
    int threads,
    cudaStream_t stream) {
    gradientProductsKernel<<<blocks, threads, 0, stream>>>(gray, ix2, iy2, ixy, width, height);
    STITCH_CUDA_CHECK_LAST_KERNEL();
}

// Tính tổng cửa sổ của ba gradient products rồi tính R = det(M) - k*trace(M)^2. V1 tính trực tiếp cửa sổ nhỏ để đơn giản hóa, thay cho integral image của CPU.
// Mapping: một thread tính Harris response cho một pixel.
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
    // Cửa sổ moment radius=2 (5x5) được cộng trực tiếp ở V1.
    // Cách này dễ đọc và không cần scan/integral image; V2 có thể tối ưu sau khi đo.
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

// Wrapper host cho HarrisResponseKernel: truyền buffer, kích thước và grid/block xuống kernel;
// stream quyết định thứ tự thực thi, còn STITCH_CUDA_CHECK_LAST_KERNEL kiểm tra lỗi launch.
void launchHarrisResponseKernel(
    const float* ix2,
    const float* iy2,
    const float* ixy,
    float* response,
    int width,
    int height,
    int border,
    int radius,
    float k,
    int blocks,
    int threads,
    cudaStream_t stream) {
    harrisResponseKernel<<<blocks, threads, 0, stream>>>(ix2, iy2, ixy, response, width, height, border, radius, k);
    STITCH_CUDA_CHECK_LAST_KERNEL();
}

// Giữ local maxima sau relative threshold và NMS. Một thread kiểm tra một pixel; tie-breaking ưu tiên pixel xuất hiện trước theo thứ tự quét (y,x), khớp quy tắc V0.
// Mapping: một thread kiểm tra một pixel candidate trong cửa sổ NMS.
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
    // NMS so sánh toàn bộ lân cận. Nếu response bằng nhau, pixel có thứ tự
    // quét (y,x) sớm hơn được giữ lại để kết quả không phụ thuộc atomic ordering.
    for (int dy = -nms_radius; dy <= nms_radius; ++dy) {
        for (int dx = -nms_radius; dx <= nms_radius; ++dx) {
            if (dx == 0 && dy == 0) continue;
            const float other = response[(y + dy) * width + x + dx];
            if (other > score || (other == score && (dy < 0 || (dy == 0 && dx < 0)))) return;
        }
    }
    float ox = 0.0f, oy = 0.0f;
    refinePeakDevice(response, width, height, x, y, ox, oy);
    // Atomic chỉ cấp slot lưu candidate; thứ tự ghi không được dùng làm ranking.
    // Host sẽ sort bằng comparator xác định trước khi áp dụng quota.
    const int slot = atomicAdd(candidate_count, 1);
    candidates[slot] = {x, y, score / maximum, ox, oy};
}

// Wrapper host cho HarrisNmsCandidateKernel: truyền buffer, kích thước và grid/block xuống kernel;
// stream quyết định thứ tự thực thi, còn STITCH_CUDA_CHECK_LAST_KERNEL kiểm tra lỗi launch.
void launchHarrisNmsCandidateKernel(
    const float* response,
    const float* max_response,
    DeviceCandidate* candidates,
    int* candidate_count,
    int width,
    int height,
    int border,
    int nms_radius,
    float relative_threshold,
    int blocks,
    int threads,
    cudaStream_t stream) {
    harrisNmsCandidateKernel<<<blocks, threads, 0, stream>>>(response, max_response, candidates, candidate_count, width, height, border, nms_radius, relative_threshold);
    STITCH_CUDA_CHECK_LAST_KERNEL();
}

} // namespace stitch::cuda_backend::v1_detail
