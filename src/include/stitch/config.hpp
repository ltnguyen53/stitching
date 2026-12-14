// Central compile-time algorithm policy and dimension-dependent runtime scaling formulas.
// Change a constant here only with a matching explanation and regression test.


#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>

namespace stitch {

// The 97 constants below are grouped by algorithm stage; they are not 97 independent user settings.
// Algorithm constants are compile-time values in this baseline. They are not CLI-tunable
// unless a value is explicitly copied into RuntimeScaleConfig and passed through the pipeline.
struct Config {
    // GROUP 1 — Feature budget and spatial distribution.
    // The keypoint budget uses 3,200 as its reference at a maximum image dimension of 1,920 px.
    // The runtime budget is derived from image area and clamped to [2,800, 4,000].
    static constexpr int reference_feature_budget = 3200;
    static constexpr int minimum_feature_budget = 2800;
    static constexpr int maximum_feature_budget = 4000;
    static constexpr int minimum_features_per_cell = 24;
    static constexpr int features_per_cell_average_multiplier = 2;

    // GROUP 2 — Harris detector and scale-space allocation.
    // Harris detection parameters for five Gaussian scale levels.
    // The scale ratio between consecutive levels is the square root of 2.
    static constexpr int harris_window_radius = 2;
    static constexpr float harris_k = 0.04f;
    static constexpr float relative_harris_threshold = 0.001f;
    static constexpr int nms_radius = 4;
    static constexpr int grid_cols = 10;
    static constexpr int grid_rows = 8;
    static constexpr int scale_space_levels = 5;
    static constexpr int scale_space_border = 12;
    static constexpr std::array<int, scale_space_levels> scale_level_feature_quotas{{
        850, 700, 650, 550, 450
    }};
    static constexpr float scale_space_step = 1.41421356237f;

    // GROUP 3 — Descriptor construction and normalization.
    // The gradient descriptor uses a 4x4 spatial grid and 8 orientation bins, for 128 dimensions.
    // RootSIFT normalization is enabled; secondary orientation assignment and affine-shape normalization are disabled.
    static constexpr float orientation_support_radius = 8.0f;
    static constexpr float descriptor_gaussian_sigma = 8.0f;
    static constexpr float orientation_gaussian_sigma = 5.0f;
    static constexpr float descriptor_scale_min = 1.0f;
    static constexpr float descriptor_scale_max = 4.0f;
    static constexpr float orientation_secondary_peak_ratio = 0.80f;
    static constexpr int orientation_max_variants_per_keypoint = 2;
    static constexpr bool use_root_sift_descriptor = true;
    static constexpr bool use_multi_orientation_assignment = false;
    static constexpr bool use_affine_shape_adaptation = false;
    static constexpr double affine_shape_max_condition = 9.0;
    static constexpr double affine_shape_adaptation_strength = 1.0;

    // GROUP 4 — Descriptor-match acceptance policy.
    // Filter matches using squared L2 distance, the Lowe ratio test, a distance threshold, and bidirectional checks.
    static constexpr float ratio_threshold = 0.78f;
    static constexpr float max_descriptor_distance = 1.15f;
    static constexpr bool mutual_cross_check = true;
    static constexpr float max_match_scale_ratio = 1.75f;

    // GROUP 5 — Coordinate scaling and robust homography estimation.
    // Threshold reference values are expressed in pixels.
    static constexpr int working_dimension_reference = 1920;

    // Homography estimation parameters. RANSAC uses a fixed seed for reproducibility.
    static constexpr int ransac_max_iterations = 3000;
    static constexpr double ransac_confidence = 0.995;
    static constexpr double ransac_reprojection_threshold_reference_px = 4.0;
    static constexpr double scale_reference_max_dimension = 1920.0;
    static constexpr std::size_t min_inliers = 12;
    static constexpr std::uint32_t ransac_seed = 20261103u;

    // GROUP 6 — Resource safety limits and panorama crop policy.
    // These are hard bounds to prevent pathological allocations, not quality knobs.
    // Canvas limits and cropping policy after warping and blending.
    static constexpr int canvas_margin = 2;
    static constexpr int max_canvas_dimension = 12000;
    static constexpr std::uint64_t max_canvas_pixels = 100000000ULL;
    static constexpr bool preserve_all_valid_content_crop = true;
    // GROUP 7 — Spherical camera fit and independent model validation.
    // Spherical-camera fitting and validation-split parameters.
    static constexpr double camera_initial_mean_y_cutoff = 0.90;
    static constexpr double camera_fit_max_error_fraction = 0.0120;
    static constexpr double camera_huber_reference_px = 4.0;
    static constexpr double camera_focal_prior_min_ratio = 1.00;
    static constexpr double camera_focal_prior_max_ratio = 1.08;
    static constexpr bool use_homography_focal_prior = true;
    static constexpr std::size_t camera_min_fit_points = 20;
    static constexpr double camera_min_valid_projection_fraction = 0.85;
    // 20% of matches are held out before RANSAC and are not used for model fitting.
    static constexpr double model_selection_holdout_fraction = 0.20;
    static constexpr std::size_t model_selection_min_holdout_matches = 12;
    static constexpr std::size_t model_selection_min_consistent_matches = 6;
    // Quality thresholds: held-out consistency below 25% is FAIL; below 45% is WARNING.
    static constexpr double model_selection_min_support_fail = 0.25;
    static constexpr double model_selection_min_support_warn = 0.45;
    // Select the spherical camera only if its held-out score exceeds Homography by at least 0.020.
    static constexpr double spherical_min_score_improvement = 0.020;

    static constexpr bool camera_require_lm_convergence = true;
    static constexpr bool camera_reject_focal_search_bound = false;
    static constexpr double local_warp_min_gain_reference_px = 0.35;
    static constexpr double prosac_growth_fraction = 0.50;

    static constexpr double camera_holdout_fraction = 0.20;
    static constexpr std::size_t camera_min_holdout_points = 12;
    static constexpr double camera_holdout_max_error_fraction = 0.0120;
    static constexpr double camera_line_holdout_cost_ratio = 1.05;

    // GROUP 8 — Parallax, seam, and final quality acceptance thresholds.
    // Parameters for parallax assessment and seam adjustment.
    static constexpr double seam_parallax_soft_threshold_reference_px = 1.5;
    static constexpr double seam_parallax_hard_threshold_reference_px = 8.0;
    static constexpr double seam_parallax_sigma_reference_px = 12.0;
    static constexpr double seam_parallax_energy_weight = 42.0;
    static constexpr double seam_parallax_blend_reduction = 0.65;
    static constexpr int seam_parallax_min_blend_radius_px = 3;
    static constexpr double seam_invalid_overlap_penalty = 1.0e9;

    // RMSE/P90 thresholds are normalized by the larger dimension of the two images.
    static constexpr double quality_post_warp_holdout_pass_fraction = 0.0018;
    static constexpr double quality_post_warp_holdout_fail_fraction = 0.0030;
    static constexpr double quality_post_warp_holdout_p90_warn_fraction = 0.0045;
    static constexpr double quality_post_warp_holdout_p90_fail_fraction = 0.0080;
    static constexpr double quality_camera_holdout_rmse_warn_fraction = 0.0050;
    static constexpr double quality_camera_holdout_rmse_fail_fraction = 0.0080;
    static constexpr double quality_camera_holdout_p90_warn_fraction = 0.0060;
    static constexpr double quality_camera_holdout_p90_fail_fraction = 0.0100;

    // GROUP 9 — Optional horizon/line-orientation roll correction.
    static constexpr int line_orientation_max_dimension = 1200;
    static constexpr std::array<std::array<double,2>,3> line_orientation_bands{{
        {{0.08,0.35}}, {{0.10,0.40}}, {{0.05,0.45}}
    }};
    static constexpr double line_orientation_gradient_quantile = 0.88;
    static constexpr float line_orientation_min_gradient = 1.0f;
    static constexpr float line_hough_gradient_floor = 60.0f;
    static constexpr std::size_t line_orientation_min_gradient_samples = 500;
    static constexpr std::size_t line_orientation_min_edge_points = 700;
    static constexpr double line_hough_angle_min_deg = -8.0;
    static constexpr double line_hough_angle_step_deg = 0.25;
    static constexpr int line_hough_angle_count = 65;
    static constexpr float line_hough_min_peak_vote = 500.0f;
    static constexpr int line_hough_max_peaks = 8;
    static constexpr int line_hough_rho_suppression_radius = 6;
    static constexpr double line_orientation_min_confidence = 1.12;
    static constexpr double line_orientation_max_band_spread_deg = 1.50;
    static constexpr double line_roll_min_correction_deg = 0.60;
    static constexpr double line_roll_max_correction_deg = 5.00;
    static constexpr double line_roll_max_feature_cost_ratio = 1.00;
};


// Convert a reference-size pixel threshold into the native-image coordinate system.
// This is required when feature locations have been mapped from working pixels back to input pixels.
// Pixel thresholds are scaled linearly because coordinates are measured in pixels.
inline double scaleReferencePixelThreshold(double reference_px,
                                           double input_max_dimension,
                                           double working_dimension) {
    const double safe_working = std::max(1.0, working_dimension);
    const double safe_input = std::max(1.0, input_max_dimension);
    return reference_px * safe_input / safe_working;
}

inline double localWarpMinimumGainThresholdPx(double input_max_dimension,
                                               double working_dimension =
                                                   Config::working_dimension_reference) {
    return scaleReferencePixelThreshold(
        Config::local_warp_min_gain_reference_px,
        input_max_dimension, working_dimension);
}

inline double cameraHuberDeltaNormalized(int working_dimension) {
    return Config::camera_huber_reference_px /
           static_cast<double>(std::max(1, working_dimension));
}

struct SeamParallaxThresholds {
    double soft_px = 0.0;
    double hard_px = 0.0;
    double sigma_px = 0.0;
};

inline SeamParallaxThresholds makeSeamParallaxThresholds(
    double native_max_dimension, int working_dimension) {
    const double safe_working = static_cast<double>(std::max(1, working_dimension));
    const double linear = std::max(1.0, native_max_dimension) / safe_working;
    return {
        Config::seam_parallax_soft_threshold_reference_px * linear,
        Config::seam_parallax_hard_threshold_reference_px * linear,
        std::clamp(Config::seam_parallax_sigma_reference_px * linear, 6.0, 48.0)
    };
}

// Derived per-image values: these scale budgets/radii without changing the compile-time algorithm policy.
struct RuntimeScaleConfig {
    double max_dimension = 0.0;
    double linear_scale = 1.0;
    double area_scale = 1.0;
    int max_features_total = 3200;
    std::array<int, 5> octave_feature_quotas{{850, 700, 650, 550, 450}};
    int max_features_per_cell = 45;
    double preprocess_sigma_px = 0.65;
    int blend_radius_px = 10;
    int blend_max_levels = 5;
};

// Compute the feature budget, Gaussian sigma, and blending parameters.
// Derive per-image runtime values from dimensions; this does not alter the compile-time policy.
inline RuntimeScaleConfig makeRuntimeScaleConfig(int width, int height) {
    RuntimeScaleConfig out;
    const double w = static_cast<double>(std::max(1, width));
    const double h = static_cast<double>(std::max(1, height));
    out.max_dimension = std::max(w, h);
    out.linear_scale = out.max_dimension / Config::scale_reference_max_dimension;
    out.area_scale = std::sqrt((w * h) / (1920.0 * 1080.0));

    const double budget_factor = std::pow(std::max(0.25, out.area_scale), 0.20);
    out.max_features_total = std::clamp(
        static_cast<int>(std::lround(Config::reference_feature_budget * budget_factor)),
        Config::minimum_feature_budget, Config::maximum_feature_budget);

    const auto& base_quotas = Config::scale_level_feature_quotas;
    constexpr int base_sum = Config::reference_feature_budget;
    std::array<double, 5> remainders{};
    int assigned = 0;
    for (std::size_t i = 0; i < out.octave_feature_quotas.size(); ++i) {
        const double exact = static_cast<double>(out.max_features_total) *
                             base_quotas[i] / base_sum;
        const int quota = static_cast<int>(std::floor(exact));
        out.octave_feature_quotas[i] = quota;
        remainders[i] = exact - quota;
        assigned += quota;
    }
    while (assigned < out.max_features_total) {
        const auto it = std::max_element(remainders.begin(), remainders.end());
        const std::size_t index = static_cast<std::size_t>(it - remainders.begin());
        ++out.octave_feature_quotas[index];
        *it = -1.0;
        ++assigned;
    }
    const int average_per_cell =
        (out.max_features_total + Config::grid_cols * Config::grid_rows - 1) /
        (Config::grid_cols * Config::grid_rows);
    out.max_features_per_cell = std::max(
        Config::minimum_features_per_cell,
        average_per_cell * Config::features_per_cell_average_multiplier);

    out.preprocess_sigma_px = std::clamp(0.65 * out.linear_scale, 0.35, 1.40);
    out.blend_radius_px = std::clamp(
        static_cast<int>(std::lround(10.0 * out.linear_scale)), 6, 24);
    const int octave_delta = static_cast<int>(std::floor(std::log2(std::max(0.5, out.linear_scale))));
    out.blend_max_levels = std::clamp(5 + octave_delta, 4, 6);
    return out;
}

}
