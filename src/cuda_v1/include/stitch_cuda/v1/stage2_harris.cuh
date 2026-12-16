// Stage 2 V1 API: multi-scale Harris keypoint detection.
// The pixel-parallel computations are CUDA kernels. Candidate sorting,
// cell quotas, round-robin selection and cross-scale de-duplication remain on
// the CPU so that V1 preserves the deterministic host policy used by V0.
#pragma once

#include "stitch_cuda/cuda_image.cuh"
#include "stitch_cuda/cuda_stream.cuh"
#include "stitch/types.hpp"

#include <cstddef>
#include <vector>

namespace stitch_cuda::v1 {

struct Stage2HarrisLevelTiming {
    int octave = 0;
    int width = 0;
    int height = 0;
    float scale_blur_ms = 0.0f;
    float resample_ms = 0.0f;
    float sobel_products_ms = 0.0f;
    float harris_response_ms = 0.0f;
    float block_max_ms = 0.0f;
    float nms_subpixel_ms = 0.0f;
    float candidate_download_ms = 0.0f;
    std::size_t candidate_count = 0;
    std::size_t candidate_records_downloaded = 0;
};

struct Stage2HarrisTiming {
    std::vector<Stage2HarrisLevelTiming> levels;
    // Sum of recorded device operations. CPU candidate ordering/selection is
    // reported separately and must not be mistaken for GPU kernel time.
    float total_gpu_ms = 0.0f;
    double host_candidate_selection_ms = 0.0;
};

struct HarrisDetectionResultV1 {
    std::vector<stitch::Keypoint> keypoints;
    Stage2HarrisTiming timing;
};

// Runs the complete Stage 2 detector on a grayscale image already resident on
// the GPU. The image is normally the output of runStage1PreprocessingV1().
//
// GPU work:
//   - Gaussian 5-tap blur + sqrt(2) bilinear resampling for scale-space levels
//   - Sobel 3x3 gradient products
//   - 5x5 Harris response
//   - block reduction for the global maximum response
//   - thresholding, 9x9 NMS and quadratic subpixel refinement
//
// CPU work intentionally retained from V0:
//   - stable per-cell candidate sorting
//   - round-robin cell selection and per-cell caps
//   - global response ordering and cross-scale duplicate removal
//
// Candidate records are copied to the host because the V0 selection policy
// requires deterministic ordering across cells and scales. V3 copies only the
// compacted NMS survivors. The input image is not modified. The supplied
// stream is synchronized before temporary device buffers are released.
HarrisDetectionResultV1 runStage2HarrisDetectionV1(
    const DeviceGrayImage& preprocessed_gray,
    CudaStream& stream,
    bool use_tiled_nms = false,
    bool compact_candidates = false);

} // namespace stitch_cuda::v1
