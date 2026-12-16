// ============================================================================
// CUDA V1/V2/V3 - END-TO-END PIPELINE ORCHESTRATION
// ============================================================================
// This file connects the independently implemented Stage 1-6 APIs into the
// actual CUDA execution paths. Numerical image/feature computations
// remain in the CUDA stage translation units. CPU work is limited to the
// policies intentionally retained from V0: resize, candidate/match bookkeeping,
// validation split, RANSAC schedule/refit, canvas metadata, seam backtracking,
// crop and quality diagnostics.
// ============================================================================

#include "stitch/cuda_backend.hpp"

#include "stitch/config.hpp"
#include "stitch/homography.hpp"
#include "stitch/quality.hpp"
#include "stitch/resample.hpp"
#include "stitch/image_io.hpp"
#include "stitch/validation_split.hpp"

#include "stitch_cuda/cuda_check.cuh"
#include "stitch_cuda/cuda_image.cuh"
#include "stitch_cuda/cuda_stream.cuh"
#include "stitch_cuda/v1/cuda_v1_types.cuh"
#include "stitch_cuda/v1/stage1_preprocess.cuh"
#include "stitch_cuda/v1/stage2_harris.cuh"
#include "stitch_cuda/v1/stage3_description.cuh"
#include "stitch_cuda/v1/stage4_matching.cuh"
#include "stitch_cuda/v1/stage5_homography.cuh"
#include "stitch_cuda/v1/stage6_warp_blend.cuh"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace stitch {
namespace {

using Clock = std::chrono::steady_clock;

double elapsedMilliseconds(Clock::time_point start, Clock::time_point end) {
    return std::chrono::duration<double, std::milli>(end - start).count();
}

void countKeypointsByScale(const std::vector<Keypoint>& keypoints,
                           std::array<std::size_t, 5>& counts) {
    for (const Keypoint& point : keypoints) {
        if (point.octave >= 0 && point.octave < static_cast<int>(counts.size())) {
            ++counts[static_cast<std::size_t>(point.octave)];
        }
    }
}

// Stage 3 intentionally returns keypoint metadata on the host but keeps the
// 128-D descriptor arrays on the device. Validation splitting and Homography
// need only keypoint coordinates, so build lightweight Feature records whose
// descriptor payload remains default-initialized and is never used by Stage 4.
std::vector<Feature> makeFeatureMetadata(
    const std::vector<Keypoint>& keypoints,
    const std::vector<int>& keypoint_ids) {
    if (keypoints.size() != keypoint_ids.size()) {
        throw std::logic_error("CUDA V1 Stage 3 returned inconsistent keypoint metadata.");
    }

    std::vector<Feature> features(keypoints.size());
    for (std::size_t index = 0; index < keypoints.size(); ++index) {
        features[index].keypoint = keypoints[index];
        features[index].keypoint_id = keypoint_ids[index];
        features[index].orientation_variant = 0;
    }
    return features;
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

void writeBytes(const std::filesystem::path& path,
                const void* data,
                std::size_t byte_count) {
    std::ofstream output(path, std::ios::binary);
    if (!output) {
        throw std::runtime_error("Could not open intermediate dump file: " + path.string());
    }
    if (byte_count != 0) {
        output.write(static_cast<const char*>(data),
                     static_cast<std::streamsize>(byte_count));
    }
    if (!output) {
        throw std::runtime_error("Failed while writing intermediate dump file: " + path.string());
    }
}

void writeKeypointsCsv(const std::filesystem::path& path,
                       const std::vector<Keypoint>& keypoints) {
    std::ofstream output(path);
    if (!output) throw std::runtime_error("Could not open keypoint dump: " + path.string());
    output << "index,x,y,response,angle,scale,octave\n" << std::setprecision(10);
    for (std::size_t index = 0; index < keypoints.size(); ++index) {
        const Keypoint& point = keypoints[index];
        output << index << ',' << point.x << ',' << point.y << ',' << point.response << ','
               << point.angle << ',' << point.scale << ',' << point.octave << '\n';
    }
    if (!output) throw std::runtime_error("Failed while writing keypoint dump: " + path.string());
}

void writeMatchesCsv(const std::filesystem::path& path,
                     const std::vector<Match>& matches) {
    std::ofstream output(path);
    if (!output) throw std::runtime_error("Could not open match dump: " + path.string());
    output << "index_a,index_b,distance,ratio\n" << std::setprecision(10);
    for (const Match& match : matches) {
        output << match.index_a << ',' << match.index_b << ','
               << match.distance << ',' << match.ratio << '\n';
    }
    if (!output) throw std::runtime_error("Failed while writing match dump: " + path.string());
}

void writeGrayImageRaw(const std::filesystem::path& path,
                       const stitch_cuda::DeviceGrayImage& device_gray,
                       stitch_cuda::CudaStream& stream) {
    const std::size_t count = static_cast<std::size_t>(device_gray.width()) *
                              static_cast<std::size_t>(device_gray.height());
    std::vector<float> host(count);
    device_gray.download(host.data(), stream.get());
    stream.synchronize();
    writeBytes(path, host.data(), host.size() * sizeof(float));
}

void writeDescriptorDump(const std::filesystem::path& path,
                         const stitch_cuda::v1::DescribedDeviceFeaturesV1& features,
                         stitch_cuda::CudaStream& stream) {
    using stitch_cuda::v1::DeviceFeature;
    std::vector<DeviceFeature> host(features.size());
    if (!host.empty()) {
        features.device_features.copyToHost(host.data(), host.size(), stream.get());
        stream.synchronize();
    }
    std::ofstream output(path, std::ios::binary);
    if (!output) throw std::runtime_error("Could not open descriptor dump: " + path.string());
    for (const DeviceFeature& feature : host) {
        output.write(reinterpret_cast<const char*>(feature.descriptor),
                     sizeof(feature.descriptor));
    }
    if (!output) throw std::runtime_error("Failed while writing descriptor dump: " + path.string());
}

void writeByteMaskPgm(const std::filesystem::path& path,
                      const std::vector<std::uint8_t>& pixels,
                      int width, int height) {
    if (pixels.size() != static_cast<std::size_t>(width) * height) {
        throw std::logic_error("Intermediate mask dimensions do not match the pixel buffer.");
    }
    std::ofstream output(path, std::ios::binary);
    if (!output) throw std::runtime_error("Could not open mask dump: " + path.string());
    output << "P5\n" << width << ' ' << height << "\n255\n";
    output.write(reinterpret_cast<const char*>(pixels.data()),
                 static_cast<std::streamsize>(pixels.size()));
    if (!output) throw std::runtime_error("Failed while writing mask dump: " + path.string());
}

void dumpStage6Diagnostics(const std::filesystem::path& directory,
                           const stitch_cuda::v1::Stage6WarpBlendDiagnosticsV1& diagnostics) {
    const int width = diagnostics.canvas_width;
    const int height = diagnostics.canvas_height;
    if (!diagnostics.warped_a.empty()) saveJpeg(diagnostics.warped_a, (directory / "stage6_warped_a.jpg").string(), 95);
    if (!diagnostics.warped_b.empty()) saveJpeg(diagnostics.warped_b, (directory / "stage6_warped_b.jpg").string(), 95);
    if (!diagnostics.panorama_before_crop.empty()) saveJpeg(
        diagnostics.panorama_before_crop, (directory / "stage6_panorama_before_crop.jpg").string(), 95);
    if (!diagnostics.valid_a.empty()) writeByteMaskPgm(directory / "stage6_valid_a.pgm", diagnostics.valid_a, width, height);
    if (!diagnostics.valid_b.empty()) writeByteMaskPgm(directory / "stage6_valid_b.pgm", diagnostics.valid_b, width, height);
    if (!diagnostics.source_ownership.empty()) writeByteMaskPgm(
        directory / "stage6_source_ownership.pgm", diagnostics.source_ownership, width, height);
    if (!diagnostics.overlap_mask.empty()) writeByteMaskPgm(
        directory / "stage6_overlap_mask.pgm", diagnostics.overlap_mask, width, height);
    if (!diagnostics.seam_mask.empty()) writeByteMaskPgm(
        directory / "stage6_seam_mask.pgm", diagnostics.seam_mask, width, height);

    std::ofstream seam_output(directory / "stage6_seam_path.csv");
    if (!seam_output) throw std::runtime_error("Could not open Stage 6 seam-path dump.");
    seam_output << "row,seam_x\n";
    for (std::size_t row = 0; row < diagnostics.seam_x_by_row.size(); ++row) {
        seam_output << row << ',' << diagnostics.seam_x_by_row[row] << '\n';
    }
    if (!seam_output) throw std::runtime_error("Failed while writing Stage 6 seam-path dump.");
}

void dumpIntermediates(const std::filesystem::path& directory,
                       const stitch_cuda::DeviceGrayImage& gray_a,
                       const stitch_cuda::DeviceGrayImage& gray_b,
                       const stitch_cuda::v1::HarrisDetectionResultV1& harris_a,
                       const stitch_cuda::v1::HarrisDetectionResultV1& harris_b,
                       const stitch_cuda::v1::DescribedDeviceFeaturesV1& described_a,
                       const stitch_cuda::v1::DescribedDeviceFeaturesV1& described_b,
                       const stitch_cuda::v1::Stage4MatchingResultV1& matching,
                       const SpatialMatchSplit& split,
                       const stitch_cuda::v1::Stage5HomographyResultV1& homography,
                       const stitch_cuda::v1::Stage6WarpBlendDiagnosticsV1& stage6,
                       stitch_cuda::CudaStream& stream) {
    std::filesystem::create_directories(directory);

    // Raw float arrays are stored without conversion so an external script can
    // compare numeric values directly. Width/height are recorded in the manifest.
    writeGrayImageRaw(directory / "stage1_gray_a.f32", gray_a, stream);
    writeGrayImageRaw(directory / "stage1_gray_b.f32", gray_b, stream);
    writeKeypointsCsv(directory / "stage2_keypoints_a.csv", harris_a.keypoints);
    writeKeypointsCsv(directory / "stage2_keypoints_b.csv", harris_b.keypoints);
    writeKeypointsCsv(directory / "stage3_native_keypoints_a.csv", described_a.keypoints);
    writeKeypointsCsv(directory / "stage3_native_keypoints_b.csv", described_b.keypoints);
    writeDescriptorDump(directory / "stage3_descriptors_a.f32x128", described_a, stream);
    writeDescriptorDump(directory / "stage3_descriptors_b.f32x128", described_b, stream);
    writeMatchesCsv(directory / "stage4_matches_all.csv", matching.matches);
    writeMatchesCsv(directory / "stage5_training_matches.csv", split.training);
    writeMatchesCsv(directory / "stage5_holdout_matches.csv", split.validation);

    std::ofstream homography_output(directory / "stage5_homography_b_to_a.txt");
    if (!homography_output) throw std::runtime_error("Could not open Homography dump.");
    homography_output << std::setprecision(17);
    for (int row = 0; row < 3; ++row) {
        for (int column = 0; column < 3; ++column) {
            if (column) homography_output << ' ';
            homography_output << homography.homography.b_to_a(row, column);
        }
        homography_output << '\n';
    }
    homography_output << "inlier_rmse_px " << homography.homography.rmse << '\n';
    homography_output << "inlier_match_indices";
    for (int index : homography.homography.inlier_match_indices) homography_output << ' ' << index;
    homography_output << '\n';
    if (!homography_output) throw std::runtime_error("Failed while writing Homography dump.");

    dumpStage6Diagnostics(directory, stage6);

    std::ofstream manifest(directory / "manifest.txt");
    if (!manifest) throw std::runtime_error("Could not open intermediate dump manifest.");
    manifest << "CUDA V1 intermediate dump\n"
             << "gray_a_width " << gray_a.width() << "\n"
             << "gray_a_height " << gray_a.height() << "\n"
             << "gray_b_width " << gray_b.width() << "\n"
             << "gray_b_height " << gray_b.height() << "\n"
             << "descriptor_dimension 128\n"
             << "descriptor_a_count " << described_a.size() << "\n"
             << "descriptor_b_count " << described_b.size() << "\n"
             << "stage2_keypoints_a " << harris_a.keypoints.size() << "\n"
             << "stage2_keypoints_b " << harris_b.keypoints.size() << "\n"
             << "stage4_matches " << matching.matches.size() << "\n"
             << "stage5_training_matches " << split.training.size() << "\n"
             << "stage5_holdout_matches " << split.validation.size() << "\n"
             << "stage6_canvas_width " << stage6.canvas_width << "\n"
             << "stage6_canvas_height " << stage6.canvas_height << "\n"
             << "stage6_exposure_gain " << stage6.exposure_gain << "\n";
    if (!manifest) throw std::runtime_error("Failed while writing intermediate dump manifest.");
}

} // namespace

CudaFoundationStatus initializeCudaV1Foundation() {
    CudaFoundationStatus status;
    status.runtime = queryCudaRuntimeInfo();
    status.foundation_ready = status.runtime.backend_compiled &&
                             status.runtime.runtime_available;

    if (!status.runtime.backend_compiled) {
        status.message = "CUDA backend was not compiled.";
    } else if (!status.runtime.runtime_available) {
        status.message = status.runtime.error_message;
    } else {
        status.message =
            "CUDA runtime and device are initialized. The end-to-end orchestration "
            "connects all six stage APIs; execute --version 1, 2 or 3 with real input "
            "images to verify the complete CUDA panorama on this device.";
    }
    return status;
}

PipelineResult runCudaV1Pipeline(
    const Image& image_a,
    const Image& image_b,
    int working_dimension,
    int holdout_offset,
    const RenderOptions& render_options,
    const std::string& dump_directory,
    bool use_tiled_nms,
    bool compact_stage2_candidates) {
    PipelineResult result;

    if (image_a.empty() || image_b.empty()) {
        throw std::invalid_argument("Both input images must be valid RGB images.");
    }
    if (working_dimension < 256 || working_dimension > 8192) {
        throw std::invalid_argument("The working dimension must be in the range [256, 8192].");
    }
    if (holdout_offset < 0 || holdout_offset > 15) {
        throw std::invalid_argument("The validation split offset must be in the range [0, 15].");
    }

    const CudaRuntimeInfo runtime = queryCudaRuntimeInfo();
    if (!runtime.backend_compiled || !runtime.runtime_available) {
        throw std::runtime_error(runtime.error_message.empty()
            ? "CUDA V1 requires a compiled CUDA backend and an available NVIDIA device."
            : runtime.error_message);
    }

    // Start the end-to-end timer after the CUDA capability/device probe. The
    // probe is setup/dispatch work, not part of a timed pipeline invocation.
    const Clock::time_point total_start = Clock::now();

    result.stats.native_width_a = image_a.width;
    result.stats.native_height_a = image_a.height;
    result.stats.native_width_b = image_b.width;
    result.stats.native_height_b = image_b.height;
    result.stats.working_dimension = working_dimension;
    result.stats.holdout_offset = holdout_offset;

    // One non-blocking coordinator stream is sufficient for the Basic CUDA
    // baseline. A/B stages are independent but deliberately run sequentially;
    // concurrent streams are deferred until their benefit is measured.
    stitch_cuda::CudaStream stream;

    // ---------------------------------------------------------------------
    // Stage 0: resize remains CPU-side, exactly as agreed for V1.
    // ---------------------------------------------------------------------
    Clock::time_point stage_start = Clock::now();
    const Image working_a = resizeToWorkingDimension(image_a, working_dimension);
    const Image working_b = resizeToWorkingDimension(image_b, working_dimension);
    result.times.resample_ms = elapsedMilliseconds(stage_start, Clock::now());
    result.stats.working_width_a = working_a.width;
    result.stats.working_height_a = working_a.height;
    result.stats.working_width_b = working_b.width;
    result.stats.working_height_b = working_b.height;

    const RuntimeScaleConfig scale_a = makeRuntimeScaleConfig(working_a.width, working_a.height);
    const RuntimeScaleConfig scale_b = makeRuntimeScaleConfig(working_b.width, working_b.height);
    result.stats.feature_budget_a = scale_a.max_features_total;
    result.stats.feature_budget_b = scale_b.max_features_total;
    result.stats.preprocess_sigma_px = scale_a.preprocess_sigma_px;

    // ---------------------------------------------------------------------
    // Stage 1: upload each working RGB image, grayscale and Gaussian H/V.
    // The two images use the same stream but maintain independent buffers.
    // ---------------------------------------------------------------------
    stage_start = Clock::now();
    auto preprocessed_a = stitch_cuda::v1::runStage1PreprocessingV1(working_a, stream);
    auto preprocessed_b = stitch_cuda::v1::runStage1PreprocessingV1(working_b, stream);
    result.times.preprocess_ms = elapsedMilliseconds(stage_start, Clock::now());
    result.cuda_timing.stage1_recorded_device_ms =
        preprocessed_a.timing.total_gpu_ms + preprocessed_b.timing.total_gpu_ms;
    result.cuda_timing.host_to_device_ms +=
        preprocessed_a.timing.host_to_device_ms + preprocessed_b.timing.host_to_device_ms;

    // ---------------------------------------------------------------------
    // Stage 2: Harris pyramid/detection on both images. Deterministic feature
    // selection remains in the stage API's host policy, like V0.
    // ---------------------------------------------------------------------
    stage_start = Clock::now();
    auto harris_a = stitch_cuda::v1::runStage2HarrisDetectionV1(
        preprocessed_a.gray, stream, use_tiled_nms, compact_stage2_candidates);
    auto harris_b = stitch_cuda::v1::runStage2HarrisDetectionV1(
        preprocessed_b.gray, stream, use_tiled_nms, compact_stage2_candidates);
    result.times.detect_ms = elapsedMilliseconds(stage_start, Clock::now());
    result.stats.keypoints_a = harris_a.keypoints.size();
    result.stats.keypoints_b = harris_b.keypoints.size();
    countKeypointsByScale(harris_a.keypoints, result.stats.keypoints_by_octave_a);
    countKeypointsByScale(harris_b.keypoints, result.stats.keypoints_by_octave_b);
    result.cuda_timing.stage2_recorded_device_ms =
        harris_a.timing.total_gpu_ms + harris_b.timing.total_gpu_ms;
    for (const auto* harris : {&harris_a, &harris_b}) {
        auto& diagnostics = result.cuda_timing;
        diagnostics.stage2_host_selection_ms += harris->timing.host_candidate_selection_ms;
        for (const auto& level : harris->timing.levels) {
            diagnostics.device_to_host_ms += level.candidate_download_ms;
            diagnostics.stage2_scale_space_ms += level.scale_blur_ms + level.resample_ms;
            diagnostics.stage2_sobel_ms += level.sobel_products_ms;
            diagnostics.stage2_harris_ms += level.harris_response_ms;
            diagnostics.stage2_block_max_ms += level.block_max_ms;
            diagnostics.stage2_nms_ms += level.nms_subpixel_ms;
            diagnostics.stage2_download_ms += level.candidate_download_ms;
            const std::size_t pixel_count =
                static_cast<std::size_t>(level.width) * level.height;
            diagnostics.stage2_scale_pixels += pixel_count;
            diagnostics.stage2_records_downloaded +=
                level.candidate_records_downloaded;
            diagnostics.stage2_nms_survivors += level.candidate_count;
        }
    }

    // ---------------------------------------------------------------------
    // Stage 3: descriptor computation and RootSIFT. Descriptor arrays stay on
    // device; only compact keypoint metadata is copied to the host.
    // ---------------------------------------------------------------------
    stage_start = Clock::now();
    auto described_a = stitch_cuda::v1::runStage3DescriptionV1(
        preprocessed_a.gray, harris_a.keypoints, image_a.width, image_a.height, stream);
    auto described_b = stitch_cuda::v1::runStage3DescriptionV1(
        preprocessed_b.gray, harris_b.keypoints, image_b.width, image_b.height, stream);
    result.times.describe_ms = elapsedMilliseconds(stage_start, Clock::now());
    result.stats.descriptors_a = described_a.size();
    result.stats.descriptors_b = described_b.size();
    result.cuda_timing.stage3_recorded_device_ms =
        described_a.timing.total_gpu_ms + described_b.timing.total_gpu_ms;
    result.cuda_timing.host_to_device_ms +=
        described_a.timing.keypoint_upload_ms + described_a.timing.valid_index_upload_ms +
        described_b.timing.keypoint_upload_ms + described_b.timing.valid_index_upload_ms;
    result.cuda_timing.device_to_host_ms +=
        described_a.timing.valid_flag_download_ms + described_a.timing.metadata_download_ms +
        described_b.timing.valid_flag_download_ms + described_b.timing.metadata_download_ms;

    // Stage 4/5 host code needs coordinates and physical IDs, not descriptors.
    // Keep the descriptor matrices resident in described_a/b for GPU matching.
    std::vector<Feature> features_a = makeFeatureMetadata(
        described_a.keypoints, described_a.keypoint_ids);
    std::vector<Feature> features_b = makeFeatureMetadata(
        described_b.keypoints, described_b.keypoint_ids);

    // ---------------------------------------------------------------------
    // Stage 4: pairwise squared-L2 and nearest-two stay on GPU. Lowe ratio,
    // mutual validation, stable sorting and physical duplicate policy stay CPU.
    // ---------------------------------------------------------------------
    stage_start = Clock::now();
    auto matching = stitch_cuda::v1::runStage4MatchingV1(described_a, described_b, stream);
    result.times.matching_ms = elapsedMilliseconds(stage_start, Clock::now());
    result.stats.good_matches = matching.matches.size();
    result.stats.matching.possible_pairs = matching.diagnostics.possible_pairs;
    result.stats.matching.scale_rejected_pairs = matching.diagnostics.scale_rejected_pairs;
    result.stats.matching.descriptor_evaluations = matching.diagnostics.distance_pairs_computed;
    result.stats.matching.early_abandoned_pairs = 0; // V1 computes the full distance matrix.
    result.stats.matching.ratio_pass = matching.diagnostics.forward_ratio_pass;
    result.stats.matching.reverse_ratio_pass = matching.diagnostics.reverse_ratio_pass;
    result.stats.matching.mutual_pass = matching.diagnostics.mutual_pass;
    result.stats.matching.physical_duplicate_rejected =
        matching.diagnostics.physical_duplicate_rejected;
    result.cuda_timing.stage4_recorded_device_ms = matching.timing.total_gpu_ms;
    result.cuda_timing.device_to_host_ms += matching.timing.nearest_results_download_ms;

    // ---------------------------------------------------------------------
    // Host-side spatial hold-out partition is identical to V0.
    // ---------------------------------------------------------------------
    stage_start = Clock::now();
    const SpatialMatchSplit split = splitMatchesForValidation(
        matching.matches, features_a, features_b,
        image_a.width, image_a.height, image_b.width, image_b.height,
        holdout_offset);
    result.times.match_split_ms = elapsedMilliseconds(stage_start, Clock::now());
    result.stats.raw_training_matches = split.training.size();
    result.stats.raw_holdout_matches = split.validation.size();

    // ---------------------------------------------------------------------
    // Stage 5: GPU normalized DLT/Jacobi/scoring; CPU deterministic schedule,
    // ordered best-model control, adaptive stopping and two final refits.
    // ---------------------------------------------------------------------
    stage_start = Clock::now();
    const double maximum_dimension = static_cast<double>(std::max({
        image_a.width, image_a.height, image_b.width, image_b.height}));
    const double ransac_threshold = scaleReferencePixelThreshold(
        Config::ransac_reprojection_threshold_reference_px,
        maximum_dimension, working_dimension);
    result.stats.ransac_threshold_px = ransac_threshold;

    auto homography = stitch_cuda::v1::runStage5HomographyV1(
        features_a, features_b, split.training, ransac_threshold, stream);
    result.cuda_timing.stage5_recorded_device_ms = homography.timing.total_gpu_ms;
    result.cuda_timing.host_to_device_ms +=
        homography.timing.correspondence_upload_ms + homography.timing.sample_upload_ms;
    result.cuda_timing.device_to_host_ms += homography.timing.result_download_ms;
    if (!homography.success) {
        result.success = false;
        result.failure_reason =
            "CUDA V1 Homography failed: fewer than 12 geometrically consistent training correspondences "
            "were found. Check overlap, scene stability and feature matching.";
        result.stats.quality.status = "FAIL";
        result.stats.quality.failures.push_back(result.failure_reason);
        result.times.homography_ms = elapsedMilliseconds(stage_start, Clock::now());
        result.times.total_ms = elapsedMilliseconds(total_start, Clock::now());
        const double measured = result.times.resample_ms + result.times.preprocess_ms +
            result.times.detect_ms + result.times.describe_ms + result.times.matching_ms +
            result.times.match_split_ms + result.times.homography_ms;
        result.times.other_ms = std::max(0.0, result.times.total_ms - measured);
        result.cuda_timing.total_recorded_device_ms =
            result.cuda_timing.stage1_recorded_device_ms + result.cuda_timing.stage2_recorded_device_ms +
            result.cuda_timing.stage3_recorded_device_ms + result.cuda_timing.stage4_recorded_device_ms +
            result.cuda_timing.stage5_recorded_device_ms;
        return result;
    }

    result.estimated_homography_b_to_a = homography.homography.b_to_a;
    result.has_estimated_homography = true;
    result.stats.inliers = homography.homography.inlier_match_indices.size();
    result.stats.inlier_rmse = homography.homography.rmse;
    const std::vector<PointCorrespondence> validation_correspondences =
        makeCorrespondences(split.validation, features_a, features_b);
    result.stats.homography_validation = evaluateHomographyHoldout(
        homography.homography.b_to_a, validation_correspondences, ransac_threshold);
    result.times.homography_ms = elapsedMilliseconds(stage_start, Clock::now());

    // ---------------------------------------------------------------------
    // Stage 6 always receives the original/native RGB images, not the resized
    // feature-detection images. H is estimated in native pixel-center coords.
    // ---------------------------------------------------------------------
    stage_start = Clock::now();
    const RuntimeScaleConfig render_policy = makeRuntimeScaleConfig(
        std::max(image_a.width, image_b.width), std::max(image_a.height, image_b.height));
    result.stats.blend_radius_px = render_policy.blend_radius_px;

    const bool collect_debug = !dump_directory.empty();
    auto stage6 = stitch_cuda::v1::runStage6WarpBlendV1(
        image_a, image_b, homography.homography.b_to_a,
        render_options, stream, collect_debug);
    result.panorama = std::move(stage6.panorama);
    result.stats.crop = stage6.diagnostics.crop;
    result.times.warp_blend_ms = elapsedMilliseconds(stage_start, Clock::now());
    result.cuda_timing.stage6_recorded_device_ms = stage6.timing.total_gpu_ms;
    result.cuda_timing.host_to_device_ms +=
        stage6.timing.input_upload_ms + stage6.timing.seam_upload_ms;
    result.cuda_timing.device_to_host_ms +=
        stage6.timing.exposure_ratio_download_ms + stage6.timing.row_bounds_download_ms +
        stage6.timing.seam_metadata_download_ms + stage6.timing.output_download_ms +
        stage6.timing.debug_download_ms;

    result.stats.output_width = result.panorama.width;
    result.stats.output_height = result.panorama.height;
    result.success = !result.panorama.empty();
    if (!result.success) {
        result.failure_reason = "CUDA V1 warping and blending did not produce a valid panorama.";
        result.stats.quality.status = "FAIL";
        result.stats.quality.failures.push_back(result.failure_reason);
    }

    if (collect_debug) {
        const std::filesystem::path directory(dump_directory);
        dumpIntermediates(directory, preprocessed_a.gray, preprocessed_b.gray,
                          harris_a, harris_b, described_a, described_b,
                          matching, split, homography, stage6.diagnostics, stream);
        result.cuda_timing.intermediates_dumped = true;
        result.cuda_timing.dump_directory = directory.string();
    }

    stage_start = Clock::now();
    result.stats.quality = evaluatePanoramaQuality(
        result.stats.homography_validation,
        image_a.width, image_a.height, image_b.width, image_b.height,
        result.success);
    result.times.quality_ms = elapsedMilliseconds(stage_start, Clock::now());

    result.times.total_ms = elapsedMilliseconds(total_start, Clock::now());
    const double measured = result.times.resample_ms + result.times.preprocess_ms +
        result.times.detect_ms + result.times.describe_ms + result.times.matching_ms +
        result.times.match_split_ms + result.times.homography_ms + result.times.warp_blend_ms +
        result.times.quality_ms;
    result.times.other_ms = std::max(0.0, result.times.total_ms - measured);

    result.cuda_timing.total_recorded_device_ms =
        result.cuda_timing.stage1_recorded_device_ms + result.cuda_timing.stage2_recorded_device_ms +
        result.cuda_timing.stage3_recorded_device_ms + result.cuda_timing.stage4_recorded_device_ms +
        result.cuda_timing.stage5_recorded_device_ms + result.cuda_timing.stage6_recorded_device_ms;
    return result;
}

} // namespace stitch
