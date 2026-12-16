// -----------------------------------------------------------------------------
// STAGE 5 — CUDA V1 BASIC KERNELS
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

// -----------------------------------------------------------------------------
// Các helper toán học chạy hoàn toàn trên device, được gọi bên trong RANSAC/DLT.
// Đây không phải kernel độc lập; chúng không cần launch riêng.
// -----------------------------------------------------------------------------
__device__ bool normalizePointSetDevice(const DevicePoint* points,
                                        const int* indices, int count, bool source_b,
                                        double& cx, double& cy, double& scale) {
    // Hartley normalization: đưa centroid về gốc tọa độ và scale sao cho
    // mean distance tới centroid bằng sqrt(2), giúp DLT ổn định hơn.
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

// Tìm eigenvector ứng với eigenvalue nhỏ nhất của ma trận đối xứng 9x9.
// DLT cần vector này làm nghiệm của hệ A^T A h = 0; Jacobi phù hợp vì ma trận
// rất nhỏ, nên một thread có thể xử lý tuần tự mà chưa cần thư viện solver lớn.
__device__ bool smallestEigenvector9Device(double* matrix, double* eigenvector) {
    double vectors[81];
    for (int r = 0; r < 9; ++r)
        for (int c = 0; c < 9; ++c)
            vectors[r * 9 + c] = (r == c) ? 1.0 : 0.0;
    // Jacobi eigensolver cho symmetric 9x9 matrix A^T A.
    // Mỗi iteration xoay cặp phần tử off-diagonal lớn nhất về gần 0.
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

// Nhân hai ma trận 3x3 row-major. Hàm nhỏ này phục vụ bước chuẩn hóa/khử chuẩn
// Homography bên trong DLT; mỗi phép nhân chỉ có 27 phép nhân-tích lũy.
__device__ void multiply3Device(const double* a, const double* b, double* c) {
    for (int r = 0; r < 3; ++r)
        for (int col = 0; col < 3; ++col) {
            c[r * 3 + col] = 0.0;
            for (int k = 0; k < 3; ++k) c[r * 3 + col] += a[r * 3 + k] * b[k * 3 + col];
        }
}

// Nghịch đảo ma trận Homography 3x3 bằng công thức cofactor.
// Trả false khi determinant quá nhỏ hoặc không hữu hạn để loại hypothesis suy biến.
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

// Ước lượng H bằng normalized DLT từ 4 điểm (RANSAC) hoặc tập inlier (refit).
// Hàm gồm Hartley normalization, dựng A^T A, Jacobi eigenvector và denormalization.
__device__ bool fitNormalizedDltDevice(const DevicePoint* points,
                                       const int* indices, int count, double* h) {
    double cxs, cys, ss, cxd, cyd, sd;
    if (!normalizePointSetDevice(points, indices, count, true, cxs, cys, ss) ||
        !normalizePointSetDevice(points, indices, count, false, cxd, cyd, sd)) return false;
    // Tạo A^T A từ hai hàng DLT cho mỗi correspondence; vector riêng ứng
    // với eigenvalue nhỏ nhất là nghiệm least-squares của Homography.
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
    // Denormalize: H = T_destination^{-1} * H_normalized * T_source.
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

// Sai số chuyển điểm một chiều dưới H. Kernel scoring gọi hai lần (H và H^-1)
// rồi kết hợp thành symmetric transfer error để đánh giá cả hai hướng biến đổi.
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


// Mỗi CUDA thread xử lý một RANSAC hypothesis: fit normalized four-point DLT, tính inverse H và đánh giá symmetric transfer error trên toàn bộ correspondence.
// Mapping: một thread xử lý một RANSAC hypothesis; scoring các matches tuần tự trong thread.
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
        // Symmetric transfer error kết hợp B->A và A->B để không đánh giá
    // mô hình chỉ theo một chiều chiếu.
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

// Wrapper host cho FitAndScoreHypothesesKernel: truyền buffer, kích thước và grid/block xuống kernel;
// stream quyết định thứ tự thực thi, còn STITCH_CUDA_CHECK_LAST_KERNEL kiểm tra lỗi launch.
void launchFitAndScoreHypothesesKernel(
    const DevicePoint* points,
    int point_count,
    const DeviceSample* samples,
    int sample_count,
    double threshold,
    DeviceHypothesis* results,
    int blocks,
    int threads,
    cudaStream_t stream) {
    fitAndScoreHypothesesKernel<<<blocks, threads, 0, stream>>>(points, point_count, samples, sample_count, threshold, results);
    STITCH_CUDA_CHECK_LAST_KERNEL();
}

// Đánh giá một correspondence dưới Homography đã chọn. Mỗi thread tính symmetric transfer error và ghi cờ inlier 0/1.
// Mapping: một thread đánh giá một correspondence dưới Homography đã chọn.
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

// Wrapper host cho ClassifyHomographyInliersKernel: truyền buffer, kích thước và grid/block xuống kernel;
// stream quyết định thứ tự thực thi, còn STITCH_CUDA_CHECK_LAST_KERNEL kiểm tra lỗi launch.
void launchClassifyHomographyInliersKernel(
    const DevicePoint* points,
    int count,
    const double* h,
    const double* inverse,
    double threshold,
    int* flags,
    int blocks,
    int threads,
    cudaStream_t stream) {
    classifyHomographyInliersKernel<<<blocks, threads, 0, stream>>>(points, count, h, inverse, threshold, flags);
    STITCH_CUDA_CHECK_LAST_KERNEL();
}

// Một thread thực hiện normalized DLT trên danh sách inlier đã được host compact; đây là phép fit ma trận nhỏ, không phải vòng lặp pixel.
// Mapping: một thread xử lý phép DLT nhỏ trên toàn bộ tập inlier đã compact.
__global__ void refitHomographyKernel(const DevicePoint* points, const int* inlier_indices,
                                      int inlier_count, double* output_h, int* success) {
    if (blockIdx.x != 0 || threadIdx.x != 0) return;
    *success = 0;
    double h[9];
    if (!fitNormalizedDltDevice(points, inlier_indices, inlier_count, h)) return;
    for (int i = 0; i < 9; ++i) output_h[i] = h[i];
    *success = 1;
}

// Wrapper host cho RefitHomographyKernel: truyền buffer, kích thước và grid/block xuống kernel;
// stream quyết định thứ tự thực thi, còn STITCH_CUDA_CHECK_LAST_KERNEL kiểm tra lỗi launch.
void launchRefitHomographyKernel(
    const DevicePoint* points,
    const int* inlier_indices,
    int inlier_count,
    double* output_h,
    int* success,
    int blocks,
    int threads,
    cudaStream_t stream) {
    refitHomographyKernel<<<blocks, threads, 0, stream>>>(points, inlier_indices, inlier_count, output_h, success);
    STITCH_CUDA_CHECK_LAST_KERNEL();
}

} // namespace stitch::cuda_backend::v1_detail
