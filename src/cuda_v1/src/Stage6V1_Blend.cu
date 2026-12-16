// -----------------------------------------------------------------------------
// STAGE 6 — CUDA V1 BASIC KERNELS
// OWNERSHIP + MULTI-BAND BLENDING + CROP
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
// Tạo ảnh canvas ban đầu bằng ownership mask và seam: chọn pixel A hoặc B theo vị trí seam và validity mask.
// Mapping: một thread ghi một pixel panorama canvas.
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

// Wrapper host cho ComposePanoramaKernel: truyền buffer, kích thước và grid/block xuống kernel;
// stream quyết định thứ tự thực thi, còn STITCH_CUDA_CHECK_LAST_KERNEL kiểm tra lỗi launch.
void launchComposePanoramaKernel(
    const std::uint8_t* a,
    const std::uint8_t* b,
    const std::uint8_t* va,
    const std::uint8_t* vb,
    const int* seam,
    std::uint8_t* panorama,
    int width,
    int height,
    int blocks,
    int threads,
    cudaStream_t stream) {
    composePanoramaKernel<<<blocks, threads, 0, stream>>>(a, b, va, vb, seam, panorama, width, height);
    STITCH_CUDA_CHECK_LAST_KERNEL();
}

// Tạo patch feather fallback khi tắt Multi-band ablation. Đây không phải đường blending mặc định của V1.
// Mapping: một thread tạo một pixel RGB trong patch feather fallback.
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

// Wrapper host cho FeatherBlendPatchKernel: truyền buffer, kích thước và grid/block xuống kernel;
// stream quyết định thứ tự thực thi, còn STITCH_CUDA_CHECK_LAST_KERNEL kiểm tra lỗi launch.
void launchFeatherBlendPatchKernel(
    const std::uint8_t* a,
    const std::uint8_t* b,
    const std::uint8_t* va,
    const std::uint8_t* vb,
    const int* seam,
    std::uint8_t* patch,
    int full_width,
    int patch_x,
    int patch_y,
    int patch_width,
    int patch_height,
    int blend_radius,
    int blocks,
    int threads,
    cudaStream_t stream) {
    featherBlendPatchKernel<<<blocks, threads, 0, stream>>>(a, b, va, vb, seam, patch, full_width, patch_x, patch_y, patch_width, patch_height, blend_radius);
    STITCH_CUDA_CHECK_LAST_KERNEL();
}

// Tạo hai patch RGB float và mask liên tục quanh seam để làm đầu vào cho Gaussian/Laplacian pyramid.
// Mapping: một thread tạo một pixel của hai patch float và mask.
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

// Wrapper host cho BuildBlendPatchKernel: truyền buffer, kích thước và grid/block xuống kernel;
// stream quyết định thứ tự thực thi, còn STITCH_CUDA_CHECK_LAST_KERNEL kiểm tra lỗi launch.
void launchBuildBlendPatchKernel(
    const std::uint8_t* a,
    const std::uint8_t* b,
    const std::uint8_t* va,
    const std::uint8_t* vb,
    const int* seam,
    float* base_a,
    float* base_b,
    float* mask,
    int full_width,
    int patch_x,
    int patch_width,
    int height,
    int blend_radius,
    int blocks,
    int threads,
    cudaStream_t stream) {
    buildBlendPatchKernel<<<blocks, threads, 0, stream>>>(a, b, va, vb, seam, base_a, base_b, mask, full_width, patch_x, patch_width, height, blend_radius);
    STITCH_CUDA_CHECK_LAST_KERNEL();
}

// Blur float image theo trục X bằng kernel binomial 5 tap [1,4,6,4,1]/16. Mỗi thread xử lý một channel sample.
// Mapping: một thread lọc một channel sample ở lượt ngang.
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

// Wrapper host cho GaussianDownsampleFloatHorizontalKernel: truyền buffer, kích thước và grid/block xuống kernel;
// stream quyết định thứ tự thực thi, còn STITCH_CUDA_CHECK_LAST_KERNEL kiểm tra lỗi launch.
void launchGaussianDownsampleFloatHorizontalKernel(
    const float* src,
    float* temp,
    int width,
    int height,
    int channels,
    int blocks,
    int threads,
    cudaStream_t stream) {
    gaussianDownsampleFloatHorizontalKernel<<<blocks, threads, 0, stream>>>(src, temp, width, height, channels);
    STITCH_CUDA_CHECK_LAST_KERNEL();
}

// Blur theo trục Y và downsample 2x. Mỗi thread tạo một channel sample ở level pyramid tiếp theo.
// Mapping: một thread lọc/downsample một channel sample theo chiều dọc.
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

// Wrapper host cho GaussianDownsampleFloatVerticalKernel: truyền buffer, kích thước và grid/block xuống kernel;
// stream quyết định thứ tự thực thi, còn STITCH_CUDA_CHECK_LAST_KERNEL kiểm tra lỗi launch.
void launchGaussianDownsampleFloatVerticalKernel(
    const float* temp,
    float* output,
    int width,
    int height,
    int out_w,
    int out_h,
    int channels,
    int blocks,
    int threads,
    cudaStream_t stream) {
    gaussianDownsampleFloatVerticalKernel<<<blocks, threads, 0, stream>>>(temp, output, width, height, out_w, out_h, channels);
    STITCH_CUDA_CHECK_LAST_KERNEL();
}

// Bilinear upsample một pyramid level lên kích thước level cao hơn. Mỗi thread ghi một channel của pixel đích.
// Mapping: một thread ghi một channel sample của level được upsample.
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

// Wrapper host cho UpsampleFloatKernel: truyền buffer, kích thước và grid/block xuống kernel;
// stream quyết định thứ tự thực thi, còn STITCH_CUDA_CHECK_LAST_KERNEL kiểm tra lỗi launch.
void launchUpsampleFloatKernel(
    const float* src,
    float* dst,
    int src_w,
    int src_h,
    int dst_w,
    int dst_h,
    int channels,
    int blocks,
    int threads,
    cudaStream_t stream) {
    upsampleFloatKernel<<<blocks, threads, 0, stream>>>(src, dst, src_w, src_h, dst_w, dst_h, channels);
    STITCH_CUDA_CHECK_LAST_KERNEL();
}

// Tạo Laplacian level bằng Gaussian(level) trừ bản upsample từ level thấp hơn.
// Mapping: một thread tính một phần tử Laplacian.
__global__ void laplacianKernel(const float* gaussian, const float* upsampled,
                                float* laplacian, int count) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) laplacian[i] = gaussian[i] - upsampled[i];
}

// Wrapper host cho LaplacianKernel: truyền buffer, kích thước và grid/block xuống kernel;
// stream quyết định thứ tự thực thi, còn STITCH_CUDA_CHECK_LAST_KERNEL kiểm tra lỗi launch.
void launchLaplacianKernel(
    const float* gaussian,
    const float* upsampled,
    float* laplacian,
    int count,
    int blocks,
    int threads,
    cudaStream_t stream) {
    laplacianKernel<<<blocks, threads, 0, stream>>>(gaussian, upsampled, laplacian, count);
    STITCH_CUDA_CHECK_LAST_KERNEL();
}

// Trộn hai Gaussian pyramid ở level thô nhất theo mask đã downsample.
// Mapping: một thread trộn một channel ở Gaussian level thô nhất.
__global__ void blendCoarsestKernel(const float* ga, const float* gb, const float* mask,
                                    float* output, int pixels) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= pixels * 3) return;
    const int p = i / 3;
    const float t = mask[p];
    output[i] = ga[i] * (1.0f - t) + gb[i] * t;
}

// Wrapper host cho BlendCoarsestKernel: truyền buffer, kích thước và grid/block xuống kernel;
// stream quyết định thứ tự thực thi, còn STITCH_CUDA_CHECK_LAST_KERNEL kiểm tra lỗi launch.
void launchBlendCoarsestKernel(
    const float* ga,
    const float* gb,
    const float* mask,
    float* output,
    int pixels,
    int blocks,
    int threads,
    cudaStream_t stream) {
    blendCoarsestKernel<<<blocks, threads, 0, stream>>>(ga, gb, mask, output, pixels);
    STITCH_CUDA_CHECK_LAST_KERNEL();
}

// Khôi phục một level bằng upsample kết quả thô hơn rồi cộng hai Laplacian đã trộn theo mask.
// Mapping: một thread reconstruct một channel sample ở level hiện tại.
__global__ void reconstructLevelKernel(const float* upsampled,
                                       const float* lap_a, const float* lap_b,
                                       const float* mask, float* output, int pixels) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= pixels * 3) return;
    const int p = i / 3;
    const float t = mask[p];
    output[i] = upsampled[i] + lap_a[i] * (1.0f - t) + lap_b[i] * t;
}

// Wrapper host cho ReconstructLevelKernel: truyền buffer, kích thước và grid/block xuống kernel;
// stream quyết định thứ tự thực thi, còn STITCH_CUDA_CHECK_LAST_KERNEL kiểm tra lỗi launch.
void launchReconstructLevelKernel(
    const float* upsampled,
    const float* lap_a,
    const float* lap_b,
    const float* mask,
    float* output,
    int pixels,
    int blocks,
    int threads,
    cudaStream_t stream) {
    reconstructLevelKernel<<<blocks, threads, 0, stream>>>(upsampled, lap_a, lap_b, mask, output, pixels);
    STITCH_CUDA_CHECK_LAST_KERNEL();
}

// Chuyển patch float đã reconstruct về uint8 RGB, làm tròn và clamp vào [0,255].
// Mapping: một thread chuyển một channel float về uint8.
__global__ void floatToRgbKernel(const float* src, std::uint8_t* dst, int count) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    dst[i] = static_cast<std::uint8_t>(clampInt(static_cast<int>(roundf(src[i])), 0, 255));
}

// Wrapper host cho FloatToRgbKernel: truyền buffer, kích thước và grid/block xuống kernel;
// stream quyết định thứ tự thực thi, còn STITCH_CUDA_CHECK_LAST_KERNEL kiểm tra lỗi launch.
void launchFloatToRgbKernel(
    const float* src,
    std::uint8_t* dst,
    int count,
    int blocks,
    int threads,
    cudaStream_t stream) {
    floatToRgbKernel<<<blocks, threads, 0, stream>>>(src, dst, count);
    STITCH_CUDA_CHECK_LAST_KERNEL();
}

// Copy patch đã blend về đúng vùng của panorama canvas. Mỗi thread copy một channel.
// Mapping: một thread copy một channel RGB từ patch về canvas.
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

// Wrapper host cho CopyPatchKernel: truyền buffer, kích thước và grid/block xuống kernel;
// stream quyết định thứ tự thực thi, còn STITCH_CUDA_CHECK_LAST_KERNEL kiểm tra lỗi launch.
void launchCopyPatchKernel(
    const std::uint8_t* patch,
    std::uint8_t* panorama,
    int patch_x,
    int patch_width,
    int full_width,
    int height,
    int blocks,
    int threads,
    cudaStream_t stream) {
    copyPatchKernel<<<blocks, threads, 0, stream>>>(patch, panorama, patch_x, patch_width, full_width, height);
    STITCH_CUDA_CHECK_LAST_KERNEL();
}

// Khởi tạo bounding box reduction với min=(width,height), max=(-1,-1) và valid_count=0.
// Mapping: chỉ thread (0,0) khởi tạo bounding box.
__global__ void initBoundsKernel(DeviceBounds* bounds, int width, int height) {
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        bounds->min_x = width; bounds->min_y = height;
        bounds->max_x = -1; bounds->max_y = -1;
        bounds->valid_count = 0;
    }
}

// Wrapper host cho InitBoundsKernel: truyền buffer, kích thước và grid/block xuống kernel;
// stream quyết định thứ tự thực thi, còn STITCH_CUDA_CHECK_LAST_KERNEL kiểm tra lỗi launch.
void launchInitBoundsKernel(
    DeviceBounds* bounds,
    int width,
    int height,
    int blocks,
    int threads,
    cudaStream_t stream) {
    initBoundsKernel<<<blocks, threads, 0, stream>>>(bounds, width, height);
    STITCH_CUDA_CHECK_LAST_KERNEL();
}

// Atomic reduce tọa độ min/max của các pixel hợp lệ từ hai validity mask để xác định vùng crop.
// Mapping: một thread xử lý một pixel hợp lệ và atomic-update bounding box.
__global__ void reduceBoundsKernel(const std::uint8_t* va, const std::uint8_t* vb,
                                   DeviceBounds* bounds, int width, int height) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= width * height || (!va[i] && !vb[i])) return;
    const int x = i % width, y = i / width;
    // Mỗi pixel hợp lệ cập nhật bounding rectangle bằng atomic min/max.
    // Đây chỉ là reduction metadata; ảnh panorama vẫn được giữ trên device.
    atomicMin(&bounds->min_x, x); atomicMin(&bounds->min_y, y);
    atomicMax(&bounds->max_x, x); atomicMax(&bounds->max_y, y);
    atomicAdd(&bounds->valid_count, 1ULL);
}

// Wrapper host cho ReduceBoundsKernel: truyền buffer, kích thước và grid/block xuống kernel;
// stream quyết định thứ tự thực thi, còn STITCH_CUDA_CHECK_LAST_KERNEL kiểm tra lỗi launch.
void launchReduceBoundsKernel(
    const std::uint8_t* va,
    const std::uint8_t* vb,
    DeviceBounds* bounds,
    int width,
    int height,
    int blocks,
    int threads,
    cudaStream_t stream) {
    reduceBoundsKernel<<<blocks, threads, 0, stream>>>(va, vb, bounds, width, height);
    STITCH_CUDA_CHECK_LAST_KERNEL();
}

// Copy vùng bounding rectangle từ panorama canvas sang ảnh crop đầu ra. Mỗi thread copy một channel RGB.
// Mapping: một thread copy một channel RGB vào ảnh crop.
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

// Wrapper host cho CropRgbKernel: truyền buffer, kích thước và grid/block xuống kernel;
// stream quyết định thứ tự thực thi, còn STITCH_CUDA_CHECK_LAST_KERNEL kiểm tra lỗi launch.
void launchCropRgbKernel(
    const std::uint8_t* src,
    std::uint8_t* dst,
    int full_width,
    int x0,
    int y0,
    int crop_width,
    int crop_height,
    int blocks,
    int threads,
    cudaStream_t stream) {
    cropRgbKernel<<<blocks, threads, 0, stream>>>(src, dst, full_width, x0, y0, crop_width, crop_height);
    STITCH_CUDA_CHECK_LAST_KERNEL();
}


} // namespace stitch::cuda_backend::v1_detail
