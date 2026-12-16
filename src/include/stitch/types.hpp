// Shared data contracts for the sequential CPU Homography panorama pipeline.
// Coordinate convention: image A is the reference; H(B->A) maps moving image B into A.
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace stitch {

struct Image {
    int width = 0;
    int height = 0;
    std::vector<std::uint8_t> pixels;

    bool empty() const {
        return width <= 0 || height <= 0 ||
               pixels.size() != static_cast<std::size_t>(width) * height * 3;
    }
    std::uint8_t* pixel(int x, int y) {
        return pixels.data() + (static_cast<std::size_t>(y) * width + x) * 3;
    }
    const std::uint8_t* pixel(int x, int y) const {
        return pixels.data() + (static_cast<std::size_t>(y) * width + x) * 3;
    }
};

struct GrayImage {
    int width = 0;
    int height = 0;
    std::vector<float> pixels;
    float& at(int x, int y) { return pixels[static_cast<std::size_t>(y) * width + x]; }
    float at(int x, int y) const { return pixels[static_cast<std::size_t>(y) * width + x]; }
};

struct Keypoint {
    float x = 0.0f;
    float y = 0.0f;
    float response = 0.0f;
    float angle = 0.0f;
    float scale = 1.0f;
    int octave = 0;
};

struct GradientDescriptor {
    std::array<float, 128> values{};
};

struct Feature {
    Keypoint keypoint;
    GradientDescriptor descriptor;
    int keypoint_id = -1;
    int orientation_variant = 0;
};

struct Match {
    int index_a = -1;
    int index_b = -1;
    float distance = 0.0f;
    float ratio = 1.0f;
};

struct PointCorrespondence {
    double ax = 0.0;
    double ay = 0.0;
    double bx = 0.0;
    double by = 0.0;
};

struct Mat3 {
    std::array<double, 9> v{1, 0, 0, 0, 1, 0, 0, 0, 1};
    double& operator()(int r, int c) { return v[static_cast<std::size_t>(r) * 3 + c]; }
    double operator()(int r, int c) const { return v[static_cast<std::size_t>(r) * 3 + c]; }
};

struct Rect {
    int x = 0;
    int y = 0;
    int width = 0;
    int height = 0;
};

struct StageTimes {
    double resample_ms = 0.0;
    double preprocess_ms = 0.0;
    double detect_ms = 0.0;
    double describe_ms = 0.0;
    double matching_ms = 0.0;
    double match_split_ms = 0.0;
    double homography_ms = 0.0;
    double warp_blend_ms = 0.0;
    double quality_ms = 0.0;
    double other_ms = 0.0;
    double total_ms = 0.0;
};

struct MatchingDiagnostics {
    std::uint64_t possible_pairs = 0;
    std::uint64_t scale_rejected_pairs = 0;
    std::uint64_t descriptor_evaluations = 0;
    std::uint64_t early_abandoned_pairs = 0;
    std::size_t ratio_pass = 0;
    std::size_t reverse_ratio_pass = 0;
    std::size_t mutual_pass = 0;
    std::size_t physical_duplicate_rejected = 0;
};

struct MatchingStageDiagnostics {
    std::vector<Match> descriptor_best_candidates;
    std::vector<Match> forward_ratio_candidates;
    std::vector<Match> reverse_ratio_candidates;
    std::vector<Match> mutual_candidates;
};

struct HomographyValidationSummary {
    std::size_t input_points = 0;
    std::size_t valid_points = 0;
    std::size_t consistent_points = 0;
    double consistency_ratio = 0.0;
    double rmse_px = 0.0;
    double median_px = 0.0;
    double p90_px = 0.0;
    double raw_p90_px = 0.0;
};

struct QualityDiagnostics {
    std::string status = "NOT_EVALUATED";
    std::vector<std::string> warnings;
    std::vector<std::string> failures;
    double normalized_holdout_rmse = 0.0;
    double normalized_holdout_p90 = 0.0;
    double holdout_consistency_ratio = 0.0;
};

struct PanoramaCropDiagnostics {
    int canvas_width = 0;
    int canvas_height = 0;
    int crop_x = 0;
    int crop_y = 0;
    int crop_width = 0;
    int crop_height = 0;
    std::size_t valid_pixels_before_crop = 0;
    std::size_t valid_pixels_retained = 0;
    double valid_pixel_retention_ratio = 1.0;
    std::string policy = "preserve_all_valid_content";
};

struct WarpDiagnostics {
    Image warped_a;
    Image warped_b;
    Image panorama_before_crop;
    int canvas_width = 0;
    int canvas_height = 0;
    std::vector<std::uint8_t> valid_a;
    std::vector<std::uint8_t> valid_b;
    std::vector<std::uint8_t> source_ownership;
    std::vector<std::uint8_t> overlap_mask;
    std::vector<std::uint8_t> seam_mask;
    std::vector<int> seam_x_by_row;
    std::size_t seam_valid_overlap_rows = 0;
    std::size_t seam_invalid_rows = 0;
    double seam_mean_color_difference = 0.0;
};

// Optional ablation switches for the post-warp enhancement stages. All stages are enabled by default.
struct RenderOptions {
    bool exposure_compensation = true;
    bool dynamic_seam_finding = true;
    bool multi_band_blending = true;
};

struct PipelineStats {
    std::size_t keypoints_a = 0;
    std::size_t keypoints_b = 0;
    std::size_t descriptors_a = 0;
    std::size_t descriptors_b = 0;
    std::array<std::size_t, 5> keypoints_by_octave_a{};
    std::array<std::size_t, 5> keypoints_by_octave_b{};
    std::size_t good_matches = 0;
    int feature_budget_a = 0;
    int feature_budget_b = 0;
    double preprocess_sigma_px = 0.0;
    int blend_radius_px = 0;
    MatchingDiagnostics matching;
    std::size_t inliers = 0;
    double inlier_rmse = 0.0;
    double ransac_threshold_px = 0.0;
    std::size_t raw_training_matches = 0;
    std::size_t raw_holdout_matches = 0;
    HomographyValidationSummary homography_validation;
    PanoramaCropDiagnostics crop;
    QualityDiagnostics quality;
    int output_width = 0;
    int output_height = 0;
    int working_dimension = 1920;
    int holdout_offset = 0;
    int native_width_a = 0;
    int native_height_a = 0;
    int native_width_b = 0;
    int native_height_b = 0;
    int working_width_a = 0;
    int working_height_a = 0;
    int working_width_b = 0;
    int working_height_b = 0;
};

// Additional instrumentation emitted only by the CUDA V1 orchestration.
// StageTimes remains the wall-clock timing used for fair end-to-end comparison;
// this structure records the sums of CUDA-event intervals exposed by each
// stage API, with transfer intervals also reported separately.
struct CudaPipelineTimingDiagnostics {
    double stage1_recorded_device_ms = 0.0;
    double stage2_recorded_device_ms = 0.0;
    double stage3_recorded_device_ms = 0.0;
    double stage4_recorded_device_ms = 0.0;
    double stage5_recorded_device_ms = 0.0;
    double stage6_recorded_device_ms = 0.0;
    double host_to_device_ms = 0.0;
    double device_to_host_ms = 0.0;
    double total_recorded_device_ms = 0.0;
    // Stage 2 breakdown, summed over all scale levels of both images.
    double stage2_scale_space_ms = 0.0;
    double stage2_sobel_ms = 0.0;
    double stage2_harris_ms = 0.0;
    double stage2_block_max_ms = 0.0;
    double stage2_nms_ms = 0.0;
    double stage2_download_ms = 0.0;
    double stage2_host_selection_ms = 0.0;
    std::size_t stage2_scale_pixels = 0;
    std::size_t stage2_records_downloaded = 0;
    std::size_t stage2_nms_survivors = 0;
    bool intermediates_dumped = false;
    std::string dump_directory;
};

struct PipelineResult {
    bool success = true;
    std::string failure_reason;
    Image panorama;
    StageTimes times;
    PipelineStats stats;
    Mat3 estimated_homography_b_to_a;
    bool has_estimated_homography = false;
    CudaPipelineTimingDiagnostics cuda_timing;
};

} // namespace stitch
