// Orchestrates the six algorithm stages. This file owns data flow and timing, while the
// individual algorithms live in their corresponding modules. LEFT is reference A by default;
// RIGHT is moving B. Features are mapped back to native pixels before geometry estimation,
// therefore the RANSAC threshold must be expressed in the same native-pixel coordinate frame.

#include "stitch/pipeline.hpp"

#include "stitch/config.hpp"
#include "stitch/features.hpp"
#include "stitch/homography.hpp"
#include "stitch/matching.hpp"
#include "stitch/model_selection.hpp"
#include "stitch/preprocess.hpp"
#include "stitch/quality.hpp"
#include "stitch/resample.hpp"
#include "stitch/warp_blend.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <stdexcept>
#include <vector>


// MODULE OVERVIEW: Pipeline orchestration module: owns the ordered stages and timing boundaries. Algorithms live in focused modules; this file coordinates their inputs, outputs, diagnostics, and failure handling.
namespace stitch {
namespace {

using Clock = std::chrono::high_resolution_clock;

// Converts a steady-clock interval into milliseconds for stage-level profiling.
double elapsedMilliseconds(Clock::time_point start, Clock::time_point end) {
    return std::chrono::duration<double, std::milli>(end - start).count();
}

void mapFeaturesToNativeResolution(std::vector<Feature>& features,
                                   int native_width,
                                   int native_height,
                                   int working_width,
                                   int working_height) {
    const double scale_support = std::sqrt(
        (static_cast<double>(native_width) / working_width) *
        (static_cast<double>(native_height) / working_height));

    for (Feature& feature : features) {
        feature.keypoint.x = static_cast<float>(mapWorkingToNativeCoordinate(
            feature.keypoint.x, native_width, working_width));
        feature.keypoint.y = static_cast<float>(mapWorkingToNativeCoordinate(
            feature.keypoint.y, native_height, working_height));
        feature.keypoint.scale = static_cast<float>(feature.keypoint.scale * scale_support);
    }
}

std::vector<PointCorrespondence> makeCorrespondences(
    const std::vector<Match>& matches,
    const std::vector<Feature>& features_a,
    const std::vector<Feature>& features_b) {
    std::vector<PointCorrespondence> points;
    points.reserve(matches.size());

    for (const Match& match : matches) {
        if (match.index_a < 0 || match.index_b < 0 ||
            match.index_a >= static_cast<int>(features_a.size()) ||
            match.index_b >= static_cast<int>(features_b.size())) {
            continue;
        }

        const Keypoint& point_a = features_a[static_cast<std::size_t>(match.index_a)].keypoint;
        const Keypoint& point_b = features_b[static_cast<std::size_t>(match.index_b)].keypoint;
        points.push_back({point_a.x, point_a.y, point_b.x, point_b.y});
    }

    return points;
}

// Counts detected keypoints by pyramid level for benchmark diagnostics.
void countKeypointsByScale(const std::vector<Keypoint>& keypoints,
                           std::array<std::size_t, 5>& counts) {
    for (const Keypoint& keypoint : keypoints) {
        if (keypoint.octave >= 0 && keypoint.octave < static_cast<int>(counts.size())) {
            ++counts[static_cast<std::size_t>(keypoint.octave)];
        }
    }
}

} // End anonymous namespace

// Runs the complete C++ image-stitching path and records per-stage timing/diagnostics.
// Runs resampling, preprocessing, features, matching, geometry/model selection, and final warp/blend in order.
PipelineResult runPipeline(const Image& image_a,
                           const Image& image_b,
                           int working_dimension,
                           int holdout_offset) {
    PipelineResult result;
    const Clock::time_point total_start = Clock::now();

    // Stage 1 — prepare a bounded working image. Both inputs use the same maximum dimension,
    // while their aspect ratios are preserved. Grayscale conversion and smoothing follow resampling.

    if (image_a.empty() || image_b.empty()) {
        throw std::invalid_argument("Both input images must be valid RGB images.");
    }
    if (working_dimension < 256 || working_dimension > 8192) {
        throw std::invalid_argument("The working dimension must be in the range [256, 8192].");
    }
    if (holdout_offset < 0 || holdout_offset > 15) {
        throw std::invalid_argument("The validation split offset must be in the range [0, 15].");
    }

    result.stats.native_width_a = image_a.width;
    result.stats.native_height_a = image_a.height;
    result.stats.native_width_b = image_b.width;
    result.stats.native_height_b = image_b.height;
    result.stats.working_dimension = working_dimension;
    result.stats.holdout_offset = holdout_offset;

    Clock::time_point stage_start = Clock::now();
    const Image working_a = resizeToWorkingDimension(image_a, working_dimension);
    const Image working_b = resizeToWorkingDimension(image_b, working_dimension);
    result.times.resample_ms = elapsedMilliseconds(stage_start, Clock::now());

    result.stats.working_width_a = working_a.width;
    result.stats.working_height_a = working_a.height;
    result.stats.working_width_b = working_b.width;
    result.stats.working_height_b = working_b.height;

    stage_start = Clock::now();
    const GrayImage gray_a = toGrayAndBlur(working_a);
    const GrayImage gray_b = toGrayAndBlur(working_b);
    result.times.preprocess_ms = elapsedMilliseconds(stage_start, Clock::now());

    // Stage 2 — detect repeatable corners independently in each image.
    stage_start = Clock::now();
    const std::vector<Keypoint> keypoints_a = detectHarris(gray_a);
    const std::vector<Keypoint> keypoints_b = detectHarris(gray_b);
    result.times.detect_ms = elapsedMilliseconds(stage_start, Clock::now());

    result.stats.keypoints_a = keypoints_a.size();
    result.stats.keypoints_b = keypoints_b.size();
    countKeypointsByScale(keypoints_a, result.stats.keypoints_by_octave_a);
    countKeypointsByScale(keypoints_b, result.stats.keypoints_by_octave_b);

    const RuntimeScaleConfig policy_a = makeRuntimeScaleConfig(working_a.width, working_a.height);
    const RuntimeScaleConfig policy_b = makeRuntimeScaleConfig(working_b.width, working_b.height);
    result.stats.feature_budget_a = policy_a.max_features_total;
    result.stats.feature_budget_b = policy_b.max_features_total;
    result.stats.preprocess_sigma_px = policy_a.preprocess_sigma_px;

    // Stage 3 — describe each detected point before matching. Descriptor coordinates and
    // keypoint locations must share a consistent image scale; locations are mapped to native pixels below.
    stage_start = Clock::now();
    std::vector<Feature> features_a = describeGradient128(
        gray_a, keypoints_a, Config::use_root_sift_descriptor,
        Config::use_multi_orientation_assignment, Config::use_affine_shape_adaptation);
    std::vector<Feature> features_b = describeGradient128(
        gray_b, keypoints_b, Config::use_root_sift_descriptor,
        Config::use_multi_orientation_assignment, Config::use_affine_shape_adaptation);

    mapFeaturesToNativeResolution(features_a, image_a.width, image_a.height,
                                  working_a.width, working_a.height);
    mapFeaturesToNativeResolution(features_b, image_b.width, image_b.height,
                                  working_b.width, working_b.height);
    result.stats.descriptors_a = features_a.size();
    result.stats.descriptors_b = features_b.size();
    result.times.describe_ms = elapsedMilliseconds(stage_start, Clock::now());

    // Stage 4 — retain only mutually supported descriptor correspondences.
    stage_start = Clock::now();
    const std::vector<Match> matches = matchGradient128(
        features_a, features_b, &result.stats.matching, nullptr);
    result.times.matching_ms = elapsedMilliseconds(stage_start, Clock::now());
    result.stats.good_matches = matches.size();

    // Stage 5a — reserve spatially distributed matches for independent validation.
    // The held-out subset is not passed to the robust model-fitting step.
    stage_start = Clock::now();
    const SpatialMatchSplit split = splitMatchesForModelSelection(
        matches, features_a, features_b,
        image_a.width, image_a.height,
        image_b.width, image_b.height,
        holdout_offset);
    result.times.match_split_ms = elapsedMilliseconds(stage_start, Clock::now());
    result.stats.raw_training_matches = split.training.size();
    result.stats.raw_holdout_matches = split.validation.size();
    result.stats.geometry_model.validation_matches = split.validation.size();

    // Stage 5b — fit candidate geometry using training correspondences only.
    // The reprojection threshold is expressed in native-image pixels because feature locations
    // were mapped back from working resolution above.
    stage_start = Clock::now();
    const double maximum_dimension = static_cast<double>(std::max({
        image_a.width, image_a.height, image_b.width, image_b.height}));
    const RuntimeScaleConfig pair_policy = makeRuntimeScaleConfig(
        std::max(image_a.width, image_b.width),
        std::max(image_a.height, image_b.height));
    result.stats.blend_radius_px = pair_policy.blend_radius_px;
    // Keypoint coordinates are in native pixels at this point. Convert the reference
    // threshold (defined at 1920 px) into that same coordinate system: T = T_ref * D_native / D_working.
    const double ransac_threshold = scaleReferencePixelThreshold(
        Config::ransac_reprojection_threshold_reference_px,
        maximum_dimension, working_dimension);
    result.stats.ransac_threshold_px = ransac_threshold;

    HomographyResult homography;
    if (!estimateHomographyRansac(
            features_a, features_b, split.training, homography, ransac_threshold)) {
        result.success = false;
        result.failure_reason =
            "Homography could not be estimated because fewer than 12 geometrically consistent correspondences were available. "
            "Check the overlap region, scene stability, and camera displacement between the two images.";
        result.stats.quality.status = "FAIL";
        result.stats.quality.failures.push_back(result.failure_reason);
        result.times.homography_ms = elapsedMilliseconds(stage_start, Clock::now());
        result.times.total_ms = elapsedMilliseconds(total_start, Clock::now());
        const double measured_stage_total_ms = result.times.resample_ms + result.times.preprocess_ms +
            result.times.detect_ms + result.times.describe_ms + result.times.matching_ms +
            result.times.match_split_ms + result.times.homography_ms + result.times.warp_blend_ms +
            result.times.quality_ms;
        result.times.other_ms = std::max(0.0, result.times.total_ms - measured_stage_total_ms);
        return result;
    }

    result.estimated_homography_b_to_a = homography.b_to_a;
    result.has_estimated_homography = true;
    result.stats.inliers = homography.inlier_match_indices.size();
    result.stats.inlier_rmse = homography.rmse;

    std::vector<Match> inlier_matches;
    inlier_matches.reserve(homography.inlier_match_indices.size());
    for (int index : homography.inlier_match_indices) {
        if (index >= 0 && index < static_cast<int>(split.training.size())) {
            inlier_matches.push_back(split.training[static_cast<std::size_t>(index)]);
        }
    }

    const std::vector<PointCorrespondence> inlier_correspondences =
        makeCorrespondences(inlier_matches, features_a, features_b);
    const std::vector<PointCorrespondence> validation_correspondences =
        makeCorrespondences(split.validation, features_a, features_b);
    result.times.homography_ms = elapsedMilliseconds(stage_start, Clock::now());

    // Stage 6 — construct the panorama using the selected geometry; this includes
    // geometric validation, warping, exposure/seam handling, blending, and crop.
    stage_start = Clock::now();
    result.panorama = warpAndBlend(
        image_a, image_b, homography.b_to_a,
        inlier_correspondences,
        &result.stats.spherical_warp,
        &result.stats.estimated_focal_px,
        &result.stats.camera_fit_rmse_px,
        &result.stats.camera_fit,
        validation_correspondences,
        &result.stats.geometry_model,
        working_dimension,
        &result.stats.crop,
        nullptr);
    result.times.warp_blend_ms = elapsedMilliseconds(stage_start, Clock::now());

    result.stats.output_width = result.panorama.width;
    result.stats.output_height = result.panorama.height;
    result.success = !result.panorama.empty();
    if (!result.success) {
        result.failure_reason = "Geometric warping and blending did not produce a valid panorama.";
    }

    stage_start = Clock::now();
    result.stats.quality = evaluatePanoramaQuality(
        result.stats.spherical_warp,
        result.stats.camera_fit,
        image_a.width, image_a.height,
        image_b.width, image_b.height,
        result.success,
        &result.stats.geometry_model);
    result.times.quality_ms = elapsedMilliseconds(stage_start, Clock::now());

    result.times.total_ms = elapsedMilliseconds(total_start, Clock::now());
    const double measured_stage_total_ms = result.times.resample_ms + result.times.preprocess_ms +
        result.times.detect_ms + result.times.describe_ms + result.times.matching_ms +
        result.times.match_split_ms + result.times.homography_ms + result.times.warp_blend_ms +
        result.times.quality_ms;
    result.times.other_ms = std::max(0.0, result.times.total_ms - measured_stage_total_ms);
    return result;
}

// Returns the ordered high-level stages printed by the CLI and report.
const char* pipelineDescription() {
    return "Resize images to the working dimension -> convert RGB to grayscale and apply Gaussian smoothing -> "
           "detect multi-scale Harris keypoints -> compute 128-dimensional gradient descriptors and apply RootSIFT normalization -> "
           "match descriptors using bidirectional Lowe ratio tests and mutual cross-checking -> "
           "split a spatial validation set -> estimate Homography using Hartley-normalized DLT and RANSAC -> "
           "evaluate Global Homography and the spherical camera on the same validation set -> "
           "inverse-warp the images -> compensate exposure -> compute a seam using parallax residuals -> "
           "apply multi-band blending -> crop to the union of valid pixels.";
}

} // End namespace stitch
