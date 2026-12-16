// Stage 5 V1 API: deterministic RANSAC orchestration with GPU hypothesis fit/score.
// The CPU prepares the V0-compatible sample schedule and performs adaptive
// stopping/refinement. The GPU performs normalized DLT, Jacobi 9x9, inversion,
// and symmetric transfer scoring for each independent hypothesis.
#pragma once

#include "stitch_cuda/cuda_stream.cuh"
#include "stitch_cuda/v1/stage5_homography_policy.hpp"
#include "stitch/homography.hpp"

namespace stitch_cuda::v1 {

struct Stage5HomographyTimingV1 {
    float correspondence_upload_ms = 0.0f;
    float sample_upload_ms = 0.0f;
    float fit_score_kernel_ms = 0.0f;
    float result_download_ms = 0.0f;
    double host_sample_schedule_ms = 0.0;
    double host_best_model_control_ms = 0.0;
    double host_refit_ms = 0.0;
    double total_host_ms = 0.0;
    float total_gpu_ms = 0.0f;
};

struct Stage5HomographyDiagnosticsV1 {
    int scheduled_iterations = 0;
    int gpu_hypotheses_evaluated = 0;
    int ransac_iterations_considered = 0;
    int spatially_rejected_samples = 0;
    int valid_hypotheses = 0;
    int best_inlier_count = 0;
    double best_squared_symmetric_error = 0.0;
};

struct Stage5HomographyResultV1 {
    bool success = false;
    stitch::HomographyResult homography;
    Stage5HomographyTimingV1 timing;
    Stage5HomographyDiagnosticsV1 diagnostics;
};

// Estimate H(B->A) from the supplied training matches. The input matches must
// already exclude the spatial hold-out set, exactly as in the V0 pipeline.
//
// One CUDA thread processes one RANSAC hypothesis. Each thread independently:
//   1. Hartley-normalizes the four source/destination correspondences;
//   2. builds A^T*A for the 8x9 normalized DLT system;
//   3. finds the smallest eigenvector with Jacobi rotations on a 9x9 matrix;
//   4. denormalizes and inverts H;
//   5. computes symmetric transfer error for every training correspondence;
//   6. writes inlier count, squared error, H and a compact inlier bitset.
//
// CPU work retains V0's deterministic mt19937 schedule, spatial sample checks,
// ordered best-model tie-breaking, adaptive stopping, and two final inlier refits.
Stage5HomographyResultV1 runStage5HomographyV1(
    const std::vector<stitch::Feature>& features_a,
    const std::vector<stitch::Feature>& features_b,
    const std::vector<stitch::Match>& training_matches,
    double reprojection_threshold_px,
    CudaStream& stream);

} // namespace stitch_cuda::v1
