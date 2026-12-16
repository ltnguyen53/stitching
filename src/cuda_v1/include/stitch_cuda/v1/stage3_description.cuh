// Stage 3 V1 API: SIFT-like gradient descriptor and RootSIFT normalization.
// The descriptor values remain resident on the GPU for Stage 4 matching.
#pragma once

#include "stitch_cuda/cuda_buffer.cuh"
#include "stitch_cuda/cuda_image.cuh"
#include "stitch_cuda/cuda_stream.cuh"
#include "stitch_cuda/v1/cuda_v1_types.cuh"
#include "stitch/types.hpp"

#include <vector>

namespace stitch_cuda::v1 {

struct Stage3DescriptionTiming {
    float keypoint_upload_ms = 0.0f;
    float describe_kernel_ms = 0.0f;
    float valid_flag_download_ms = 0.0f;
    double host_stable_compaction_ms = 0.0;
    float valid_index_upload_ms = 0.0f;
    float gather_kernel_ms = 0.0f;
    float metadata_download_ms = 0.0f;
    float total_gpu_ms = 0.0f;
};

// The descriptor matrix is kept on the device. `keypoints` is a small host-side
// metadata list in exactly the same compact order as `device_features`; it is
// used later by CPU bookkeeping for validation and Homography, not for matching
// distance computation. DeviceFeature also carries its corresponding device
// keypoint metadata for GPU-side scale filtering and physical-keypoint checks.
struct DescribedDeviceFeaturesV1 {
    DeviceBuffer<DeviceFeature> device_features;
    std::vector<stitch::Keypoint> keypoints;
    // Stable physical-keypoint identities corresponding to the compact device features.
    // Kept separately because stitch::Keypoint intentionally has no identity field.
    std::vector<int> keypoint_ids;
    Stage3DescriptionTiming timing;

    std::size_t size() const noexcept { return device_features.size(); }
    bool empty() const noexcept { return device_features.empty(); }
};

// Describes keypoints from Stage 2 on the GPU. `working_gray` is already on the
// device. `keypoints` are in working-image coordinates; after description,
// valid keypoint coordinates and scale are mapped to native image coordinates
// using the same pixel-center transform as V0's mapFeaturesToNativeResolution().
//
// V0's current configuration disables multi-orientation assignment and affine
// shape adaptation. This V1 implementation intentionally supports that active
// configuration rather than silently implementing a different feature policy.
// The 128-D descriptor remains on the GPU; only compact keypoint metadata is
// copied back to the host.
DescribedDeviceFeaturesV1 runStage3DescriptionV1(
    const DeviceGrayImage& working_gray,
    const std::vector<stitch::Keypoint>& keypoints,
    int native_width,
    int native_height,
    CudaStream& stream);

} // namespace stitch_cuda::v1
