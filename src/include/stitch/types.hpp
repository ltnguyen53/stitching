// Shared data contracts used between stages.
//
// Project-wide coordinate convention:
//   * A is the reference image; B is the moving image.
//   * A matrix named b_to_a maps a point from B into A.
//   * Pixel x increases rightward and y increases downward.
//   * Angles are radians unless a field name explicitly ends in _deg.
//   * Fields ending in _px use the pixel coordinate system documented by their API.
//
// These structs carry data, not algorithmic policy. Algorithms live in focused modules;
// compile-time thresholds and feature switches live in config.hpp.


#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace stitch {

// Interleaved 8-bit RGB image: exactly width * height * 3 bytes.
// pixel(x,y) is intentionally unchecked; callers must provide in-bounds coordinates.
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

// Single-channel floating-point image. Preprocessing normalizes values to [0,1].
// at(x,y) is unchecked; callers must provide in-bounds coordinates.
struct GrayImage {
    int width = 0;
    int height = 0;
    std::vector<float> pixels; // Pixel values are normalized to [0, 1].

    float& at(int x, int y) {
        return pixels[static_cast<std::size_t>(y) * width + x];
    }
    float at(int x, int y) const {
        return pixels[static_cast<std::size_t>(y) * width + x];
    }
};

// Interest point with location/scale expressed in the coordinate frame of its current image.
// detectHarris returns working-image coordinates; runPipeline maps Feature keypoints to
// native-image pixels before matching and geometric estimation. scale follows the same frame.
// angle is in radians; octave identifies the pyramid level where the point was detected.
struct Keypoint {
    float x = 0.0f;          // x coordinate in the current image frame.
    float y = 0.0f;          // y coordinate in the current image frame.
    float response = 0.0f;  // Response normalized within each image-pyramid level.
    float angle = 0.0f;     // Angle in radians, assigned when computing the scale-adaptive descriptor.
    float scale = 1.0f;     // Support-region scale, measured in original-image pixels.
    int octave = 0;          // Gaussian-pyramid level index.
};

// 4x4 spatial cells multiplied by 8 orientation bins = 128 descriptor values.
// The descriptor builder normalizes these values before matching.
struct GradientDescriptor {
    std::array<float, 128> values{};
};

// Couples a detected point to its descriptor. keypoint_id identifies the physical
// detection; orientation_variant distinguishes multiple descriptors for that point.
struct Feature {
    Keypoint keypoint;
    GradientDescriptor descriptor;
    int keypoint_id = -1;
    int orientation_variant = 0;
};

// Descriptor correspondence. Indices address the original Feature arrays;
// distance and ratio are descriptor-space measures, not geometric pixel errors.
struct Match {
    int index_a = -1;
    int index_b = -1;
    float distance = 0.0f;
    float ratio = 1.0f;
};

// Matched coordinates in images A and B. A B-to-A transform maps (bx,by) to (ax,ay).
struct PointCorrespondence {
    double ax = 0.0;
    double ay = 0.0;
    double bx = 0.0;
    double by = 0.0;
};

// Row-major 3x3 matrix used for Homography, camera rotation and intrinsics.
// The default value is the identity matrix.
struct Mat3 {
    std::array<double, 9> v{1, 0, 0,
                            0, 1, 0,
                            0, 0, 1};
    double& operator()(int r, int c) { return v[static_cast<std::size_t>(r) * 3 + c]; }
    double operator()(int r, int c) const { return v[static_cast<std::size_t>(r) * 3 + c]; }
};


struct Rect {
    int x = 0;
    int y = 0;
    int width = 0;
    int height = 0;
};

// Pipeline wall-clock durations in milliseconds. other_ms is time not assigned to
// one of the explicitly measured stages.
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

// Diagnostic evidence from spherical-camera fitting and validation.
// These fields report what happened; they do not themselves define optimizer policy.
// Pixel-valued fields use native-image pixels unless a field says otherwise.
struct CameraFitDiagnostics {
    std::size_t total_inliers = 0;
    std::size_t initial_y_candidates = 0;
    std::size_t camera_fit_train_points = 0;
    std::size_t camera_fit_holdout_points = 0;
    std::size_t selected_points = 0;
    int selected_mean_y_cutoff_percent = 0;
    int occupied_cells_a = 0;
    int occupied_cells_b = 0;
    std::size_t valid_projected_points = 0;
    int lm_iterations = 0;
    double initial_rmse_px = 0.0;
    double final_rmse_px = 0.0;
    double median_error_px = 0.0;
    double all_inlier_rmse_px = 0.0;
    double validation_rmse_px = 0.0;
    double validation_median_error_px = 0.0;
    double validation_p90_error_px = 0.0;
    std::size_t validation_points = 0;
    double validation_objective_ratio = 0.0;
    double post_warp_validation_rmse_px = 0.0;
    double post_warp_validation_median_error_px = 0.0;
    std::size_t post_warp_validation_points = 0;
    double post_warp_validation_p90_error_px = 0.0;
    double post_warp_rmse_px = 0.0;
    bool lm_converged = false;
    std::string lm_termination_reason = "not_run";
    double post_warp_median_error_px = 0.0;
    double post_warp_p90_error_px = 0.0;
    std::size_t post_warp_points = 0;
    double candidate_focal_px = 0.0;
    double homography_focal_prior_px = 0.0;
    double homography_focal_constraint_error = 0.0;
    double normalized_focal = 0.0;
    double normalized_focal_prior = 0.0;
    double focal_prior_delta_percent = 0.0;
    double focal_search_min_px = 0.0;
    double focal_search_max_px = 0.0;
    std::string focal_search_bound_side = "none";
    double lm_final_gradient_inf_norm = 0.0;
    double lm_final_step_norm = 0.0;
    double lm_final_lambda = 0.0;
    double lm_final_relative_improvement = 0.0;
    bool focal_at_search_bound = false;
    std::string y_selection_summary;
    std::string status = "not_attempted";
    std::string rejection_reason;
    bool line_roll_correction_applied = false;
    double horizontal_line_angle_a_deg = 0.0;
    double horizontal_line_angle_b_deg = 0.0;
    double line_confidence_a = 0.0;
    double line_confidence_b = 0.0;
    double line_band_spread_a_deg = 0.0;
    double line_band_spread_b_deg = 0.0;
    int line_edge_count_a = 0;
    int line_edge_count_b = 0;
    double proposed_line_roll_deg = 0.0;
    double applied_line_roll_deg = 0.0;
    double feature_cost_ratio_after_line = 1.0;
    double validation_cost_ratio_after_line = 1.0;
    std::string line_roll_decision = "not_evaluated";
    std::string line_roll_rejection_reason;
    int blend_radius_px = 0;
    int blend_pyramid_levels = 0;
    std::size_t parallax_risk_samples = 0;
    double parallax_residual_median_px = 0.0;
    double parallax_residual_p90_px = 0.0;
    double seam_risk_mean = 0.0;
    double seam_risk_max = 0.0;
    bool local_parallax_warp_applied = false;
    std::string local_parallax_warp_decision = "not_attempted";
    std::string local_parallax_warp_rejection_reason;
    std::size_t local_parallax_train_points = 0;
    std::size_t local_parallax_validation_points = 0;
    double local_parallax_validation_rmse_before_px = 0.0;
    double local_parallax_validation_rmse_after_px = 0.0;
    double local_parallax_validation_median_before_px = 0.0;
    double local_parallax_validation_median_after_px = 0.0;
    double local_parallax_validation_p90_before_px = 0.0;
    double local_parallax_validation_p90_after_px = 0.0;
    double local_parallax_external_validation_rmse_before_px = 0.0;
    double local_parallax_external_validation_rmse_after_px = 0.0;
    double local_parallax_external_validation_p90_before_px = 0.0;
    double local_parallax_external_validation_p90_after_px = 0.0;
    double global_camera_post_warp_validation_rmse_px = 0.0;
    double global_camera_post_warp_validation_p90_px = 0.0;
    double local_parallax_max_displacement_px = 0.0;
    double local_parallax_max_gradient = 0.0;
    double local_parallax_min_gain_threshold_px = 0.0;
};

// Validation evidence comparing planar Homography and spherical-camera candidates.
// Candidate scores are based on held-out correspondences; selected_model is the choice
// actually consumed by the renderer.
struct GeometryModelDiagnostics {
    std::string selected_model = "undecided"; // Internal values: spherical_camera, spherical_camera+local, global_homography.
    std::string decision = "not_evaluated";
    std::size_t validation_matches = 0;
    std::size_t homography_valid_points = 0;
    std::size_t spherical_valid_points = 0;
    double homography_validation_rmse_px = 0.0;
    double homography_validation_p90_px = 0.0;
    double spherical_validation_rmse_px = 0.0;
    double spherical_validation_p90_px = 0.0;
    double selected_validation_rmse_px = 0.0;
    double selected_validation_p90_px = 0.0;
    std::size_t selected_validation_points = 0; // Number of valid projections.
    std::size_t selected_consistent_points = 0;
    double selected_consistency_ratio = 0.0;
    double selected_raw_trimmed_rmse_px = 0.0;
    double selected_raw_p90_px = 0.0;
    std::size_t homography_consistent_points = 0;
    double homography_consistency_ratio = 0.0;
    double homography_raw_trimmed_rmse_px = 0.0;
    double homography_raw_p90_px = 0.0;
    std::size_t spherical_consistent_points = 0;
    double spherical_consistency_ratio = 0.0;
    double spherical_raw_trimmed_rmse_px = 0.0;
    double spherical_raw_p90_px = 0.0;
    bool homography_candidate_valid = false;
    bool spherical_candidate_valid = false;
    double homography_score = -1.0;
    double spherical_score = -1.0;
    double spherical_score_gain = 0.0; // homography_score - spherical_score
    double spherical_required_score_gain = 0.0;
};

// Configured engineering quality gate. PASS/WARNING/FAIL is not a human perceptual
// assessment and does not guarantee absence of visible seams or ghosting.
struct QualityDiagnostics {
    std::string status = "NOT_EVALUATED"; // Internal states: PASS, WARNING, FAIL.
    std::vector<std::string> warnings;
    std::vector<std::string> failures;
    double normalized_camera_holdout_rmse = 0.0;
    double normalized_camera_holdout_p90 = 0.0;
    double normalized_post_warp_holdout_rmse = 0.0;
    double normalized_post_warp_holdout_p90 = 0.0;
    double normalized_model_selection_rmse = 0.0;
    double normalized_model_selection_p90 = 0.0;
    double model_selection_consistency_ratio = 0.0;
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

// Optional, memory-heavy renderer trace. Masks are canvas-sized byte arrays; nonzero
// entries indicate valid pixels, overlap, ownership or seam membership. Intended for
// tests/debugging rather than normal production calls.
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

struct HomographyValidationSummary {
    std::size_t input_points = 0;
    std::size_t valid_points = 0;
    std::size_t consistent_points = 0;
    double consistency_ratio = 0.0;
    double rmse_px = 0.0;       // RMSE over points within the configured threshold.
    double median_px = 0.0;     // Median over points within the configured threshold.
    double p90_px = 0.0;        // 90th percentile over points within the configured threshold.
    double raw_p90_px = 0.0;    // 90th percentile over all valid points, including outliers.
};

// Counts, scale policies, selected-model evidence and final dimensions for reporting.
// Editing these values does not change algorithm behavior.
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
    bool spherical_warp = false;
    double estimated_focal_px = 0.0;
    double camera_fit_rmse_px = 0.0;
    CameraFitDiagnostics camera_fit;
    GeometryModelDiagnostics geometry_model;
    std::size_t raw_training_matches = 0;
    std::size_t raw_holdout_matches = 0;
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

// Complete pipeline outcome. success means an output was produced; stats.quality.status
// separately reports whether the configured quality checks passed.
struct PipelineResult {
    bool success = true;
    std::string failure_reason;
    Image panorama;
    StageTimes times;
    PipelineStats stats;
    Mat3 estimated_homography_b_to_a;
    bool has_estimated_homography = false;
};

} // End namespace stitch
