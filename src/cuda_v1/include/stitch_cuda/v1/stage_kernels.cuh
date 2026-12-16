#pragma once

// Host launch wrappers for Stage1V1.cu ... Stage5V1.cu and the three Stage6V1_*.cu substage files.
// The wrappers keep launch configuration visible at the call site while
// centralizing launch-error checking next to each kernel implementation.
#include "stitch_cuda/v1/cuda_v1_types.cuh"
#include <cuda_runtime.h>

namespace stitch::cuda_backend::v1_detail {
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
    cudaStream_t stream);
void launchRgbToGrayKernel(
    const std::uint8_t* rgb,
    float* gray,
    int count,
    int blocks,
    int threads,
    cudaStream_t stream);
void launchGaussianHorizontalKernel(
    const float* src,
    float* dst,
    int width,
    int height,
    const float* weights,
    int radius,
    int blocks,
    int threads,
    cudaStream_t stream);
void launchGaussianVerticalKernel(
    const float* src,
    float* dst,
    int width,
    int height,
    const float* weights,
    int radius,
    int blocks,
    int threads,
    cudaStream_t stream);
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
    cudaStream_t stream);
void launchGradientProductsKernel(
    const float* gray,
    float* ix2,
    float* iy2,
    float* ixy,
    int width,
    int height,
    int blocks,
    int threads,
    cudaStream_t stream);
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
    cudaStream_t stream);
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
    cudaStream_t stream);
void launchMapFeaturesToNativeKernel(
    DeviceFeature* features,
    int count,
    float scale_x,
    float scale_y,
    float scale_support,
    int blocks,
    int threads,
    cudaStream_t stream);
void launchDescribeKeypointsKernel(
    const float* gray,
    int width,
    int height,
    const DeviceKeypoint* keypoints,
    int count,
    DeviceFeature* features,
    int blocks,
    int threads,
    cudaStream_t stream);
void launchPairwiseDistanceKernel(
    const DeviceFeature* a,
    int na,
    const DeviceFeature* b,
    int nb,
    float* distances,
    unsigned long long* scale_rejected,
    int blocks,
    int threads,
    cudaStream_t stream);
void launchNearestTwoKernel(
    const float* distances,
    int na,
    int nb,
    DeviceNearest* nearest,
    int reverse,
    int blocks,
    int threads,
    cudaStream_t stream);
void launchRatioMutualKernel(
    const DeviceNearest* forward,
    const DeviceNearest* reverse,
    DeviceMatch* output,
    int na,
    int nb,
    int blocks,
    int threads,
    cudaStream_t stream);
void launchFitAndScoreHypothesesKernel(
    const DevicePoint* points,
    int point_count,
    const DeviceSample* samples,
    int sample_count,
    double threshold,
    DeviceHypothesis* results,
    int blocks,
    int threads,
    cudaStream_t stream);
void launchClassifyHomographyInliersKernel(
    const DevicePoint* points,
    int count,
    const double* h,
    const double* inverse,
    double threshold,
    int* flags,
    int blocks,
    int threads,
    cudaStream_t stream);
void launchRefitHomographyKernel(
    const DevicePoint* points,
    const int* inlier_indices,
    int inlier_count,
    double* output_h,
    int* success,
    int blocks,
    int threads,
    cudaStream_t stream);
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
    cudaStream_t stream);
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
    cudaStream_t stream);
void launchApplyExposureGainKernel(
    std::uint8_t* image,
    const std::uint8_t* mask,
    int count,
    float gain,
    int blocks,
    int threads,
    cudaStream_t stream);
void launchSeamGrayKernel(
    const std::uint8_t* image,
    float* gray,
    int count,
    int blocks,
    int threads,
    cudaStream_t stream);
void launchSeamGradientFromGrayKernel(
    const float* gray,
    float* gx,
    float* gy,
    int width,
    int height,
    int blocks,
    int threads,
    cudaStream_t stream);
void launchRowOverlapBoundsKernel(
    const std::uint8_t* va,
    const std::uint8_t* vb,
    int width,
    int height,
    int* row_min,
    int* row_max,
    int blocks,
    int threads,
    cudaStream_t stream);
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
    cudaStream_t stream);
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
    cudaStream_t stream);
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
    cudaStream_t stream);
void launchSeamMedianKernel(
    const int* input,
    int* output,
    int height,
    int min_y,
    int max_y,
    int blocks,
    int threads,
    cudaStream_t stream);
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
    cudaStream_t stream);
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
    cudaStream_t stream);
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
    cudaStream_t stream);
void launchGaussianDownsampleFloatHorizontalKernel(
    const float* src,
    float* temp,
    int width,
    int height,
    int channels,
    int blocks,
    int threads,
    cudaStream_t stream);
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
    cudaStream_t stream);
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
    cudaStream_t stream);
void launchLaplacianKernel(
    const float* gaussian,
    const float* upsampled,
    float* laplacian,
    int count,
    int blocks,
    int threads,
    cudaStream_t stream);
void launchBlendCoarsestKernel(
    const float* ga,
    const float* gb,
    const float* mask,
    float* output,
    int pixels,
    int blocks,
    int threads,
    cudaStream_t stream);
void launchReconstructLevelKernel(
    const float* upsampled,
    const float* lap_a,
    const float* lap_b,
    const float* mask,
    float* output,
    int pixels,
    int blocks,
    int threads,
    cudaStream_t stream);
void launchFloatToRgbKernel(
    const float* src,
    std::uint8_t* dst,
    int count,
    int blocks,
    int threads,
    cudaStream_t stream);
void launchCopyPatchKernel(
    const std::uint8_t* patch,
    std::uint8_t* panorama,
    int patch_x,
    int patch_width,
    int full_width,
    int height,
    int blocks,
    int threads,
    cudaStream_t stream);
void launchInitBoundsKernel(
    DeviceBounds* bounds,
    int width,
    int height,
    int blocks,
    int threads,
    cudaStream_t stream);
void launchReduceBoundsKernel(
    const std::uint8_t* va,
    const std::uint8_t* vb,
    DeviceBounds* bounds,
    int width,
    int height,
    int blocks,
    int threads,
    cudaStream_t stream);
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
    cudaStream_t stream);
} // namespace stitch::cuda_backend::v1_detail
