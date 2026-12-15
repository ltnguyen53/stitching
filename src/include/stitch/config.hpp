// Compile-time algorithm policy and dimension-dependent runtime scaling.
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>

namespace stitch {

struct Config {
    // Feature budget and spatial distribution.
    static constexpr int reference_feature_budget = 3200;
    static constexpr int minimum_feature_budget = 2800;
    static constexpr int maximum_feature_budget = 4000;
    static constexpr int minimum_features_per_cell = 24;
    static constexpr int features_per_cell_average_multiplier = 2;

    // Multi-scale Harris detector.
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

    // 128-dimensional gradient descriptor and RootSIFT normalization.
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

    // Descriptor matching.
    static constexpr float ratio_threshold = 0.78f;
    static constexpr float max_descriptor_distance = 1.15f;
    static constexpr bool mutual_cross_check = true;
    static constexpr float max_match_scale_ratio = 1.75f;

    // Coordinate scaling and Homography RANSAC.
    static constexpr int working_dimension_reference = 1920;
    static constexpr int ransac_max_iterations = 3000;
    static constexpr double ransac_confidence = 0.995;
    static constexpr double ransac_reprojection_threshold_reference_px = 4.0;
    static constexpr double scale_reference_max_dimension = 1920.0;
    static constexpr std::size_t min_inliers = 12;
    static constexpr std::uint32_t ransac_seed = 20261103u;
    static constexpr double prosac_growth_fraction = 0.50;

    // Independent spatial validation split and its quality gates.
    static constexpr double validation_holdout_fraction = 0.20;
    static constexpr std::size_t validation_min_holdout_matches = 12;
    static constexpr std::size_t validation_min_consistent_matches = 6;
    static constexpr double validation_min_support_fail = 0.25;
    static constexpr double validation_min_support_warn = 0.45;

    // Canvas safety and content-preserving crop.
    static constexpr int canvas_margin = 2;
    static constexpr int max_canvas_dimension = 12000;
    static constexpr std::uint64_t max_canvas_pixels = 100000000ULL;
    static constexpr bool preserve_all_valid_content_crop = true;

    // Seam search and Homography validation thresholds.
    static constexpr double seam_invalid_overlap_penalty = 1.0e9;
    static constexpr double quality_holdout_rmse_pass_fraction = 0.0018;
    static constexpr double quality_holdout_rmse_fail_fraction = 0.0030;
    static constexpr double quality_holdout_p90_warn_fraction = 0.0045;
    static constexpr double quality_holdout_p90_fail_fraction = 0.0080;
};

inline double scaleReferencePixelThreshold(double reference_px,
                                           double input_max_dimension,
                                           double working_dimension) {
    const double safe_working = std::max(1.0, working_dimension);
    const double safe_input = std::max(1.0, input_max_dimension);
    return reference_px * safe_input / safe_working;
}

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
        const double exact = static_cast<double>(out.max_features_total) * base_quotas[i] / base_sum;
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

} // namespace stitch
