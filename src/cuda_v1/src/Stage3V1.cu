// -----------------------------------------------------------------------------
// STAGE 3 — CUDA V1 BASIC KERNELS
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

// Đổi tọa độ keypoint từ working-image coordinates về native-image coordinates trước Matching/Homography/Warp; đồng thời quy đổi scale support.
// Mapping: một thread cập nhật tọa độ/scale của một feature.
__global__ void mapFeaturesToNativeKernel(DeviceFeature* features, int count,
                                          float scale_x, float scale_y,
                                          float scale_support) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    features[i].x = (features[i].x + 0.5f) * scale_x - 0.5f;
    features[i].y = (features[i].y + 0.5f) * scale_y - 0.5f;
    features[i].scale *= scale_support;
}

// Wrapper host cho MapFeaturesToNativeKernel: truyền buffer, kích thước và grid/block xuống kernel;
// stream quyết định thứ tự thực thi, còn STITCH_CUDA_CHECK_LAST_KERNEL kiểm tra lỗi launch.
void launchMapFeaturesToNativeKernel(
    DeviceFeature* features,
    int count,
    float scale_x,
    float scale_y,
    float scale_support,
    int blocks,
    int threads,
    cudaStream_t stream) {
    mapFeaturesToNativeKernel<<<blocks, threads, 0, stream>>>(features, count, scale_x, scale_y, scale_support);
    STITCH_CUDA_CHECK_LAST_KERNEL();
}

// Tạo một descriptor SIFT-like 128 chiều cho mỗi keypoint. Mỗi thread xử lý một keypoint, gồm histogram orientation 36 bin, smoothing, chọn một hướng, histogram 4x4x8 và RootSIFT.
// Mapping: một thread sở hữu một keypoint và tự tạo descriptor 128D.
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

    // ------------------------------------------------------------------
    // Bước A: ước lượng dominant orientation từ histogram 36 bins.
    // Một thread sở hữu toàn bộ keypoint nên histogram cục bộ không cần atomic.
    // ------------------------------------------------------------------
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
            // Bilinear voting giữa hai orientation bins liền kề, tránh lượng tử hóa cứng.
            const float bin = angle * (36.0f / kTwoPi);
            const int b0 = static_cast<int>(floorf(bin)) % 36;
            const int b1 = (b0 + 1) % 36;
            const float t = bin - floorf(bin);
            hist[b0] += magnitude * (1.0f - t);
            hist[b1] += magnitude * t;
        }
    }
    // Làm mượt circular histogram sáu lần như V0; chỉ có 36 phần tử nên
    // giữ tuần tự trong một thread là lựa chọn đơn giản cho Basic CUDA.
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

    // V0 chỉ giữ một dominant orientation. Chọn local peak mạnh nhất đạt 80% max;
    // nếu không có local peak phù hợp thì dùng bin lớn nhất để có fallback xác định.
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

    // ------------------------------------------------------------------
    // Bước B: tạo descriptor 4x4x8 = 128 chiều.
    // Lưới 16x16 được xoay theo dominant orientation; mỗi mẫu đóng góp
    // vào 2 orientation bins và tối đa 4 spatial cells lân cận (trilinear voting).
    // ------------------------------------------------------------------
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
            // Orientation tương đối với hướng keypoint, sau đó chia 8 bins.
            const float obin = theta * (8.0f / kTwoPi);
            const int o0 = static_cast<int>(floorf(obin)) % 8;
            const int o1 = (o0 + 1) % 8;
            const float ot = obin - floorf(obin);
            const float cbin = (rx / scale + 8.0f) / 4.0f - 0.5f;
            const float rbin = (ry / scale + 8.0f) / 4.0f - 0.5f;
            const int c0 = static_cast<int>(floorf(cbin));
            const int r0 = static_cast<int>(floorf(rbin));
            const float ct = cbin - c0, rt = rbin - r0;
            // Interpolate giữa các cell không gian lân cận và orientation bins.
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

    // ------------------------------------------------------------------
    // Bước C: RootSIFT = L1 normalize -> square root -> L2 normalize.
    // Các bước này giữ đúng biểu diễn mà matcher CPU V0 đang dùng.
    // ------------------------------------------------------------------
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

// Wrapper host cho DescribeKeypointsKernel: truyền buffer, kích thước và grid/block xuống kernel;
// stream quyết định thứ tự thực thi, còn STITCH_CUDA_CHECK_LAST_KERNEL kiểm tra lỗi launch.
void launchDescribeKeypointsKernel(
    const float* gray,
    int width,
    int height,
    const DeviceKeypoint* keypoints,
    int count,
    DeviceFeature* features,
    int blocks,
    int threads,
    cudaStream_t stream) {
    describeKeypointsKernel<<<blocks, threads, 0, stream>>>(gray, width, height, keypoints, count, features);
    STITCH_CUDA_CHECK_LAST_KERNEL();
}

} // namespace stitch::cuda_backend::v1_detail
