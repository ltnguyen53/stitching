// CLI for the sequential CPU Homography-only panorama pipeline.
#include "stitch/config.hpp"
#include "stitch/cuda_backend.hpp"
#include "stitch/image_io.hpp"
#include "stitch/pipeline.hpp"

#include <algorithm>
#include <cstdlib>
#include <exception>
#include <iomanip>
#include <filesystem>
#include <iostream>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

struct ProgramOptions {
    std::string left_image_path;
    std::string right_image_path;
    std::string panorama_path;
    int version = -1;
    int runs = 5;
    int working_dimension = stitch::Config::working_dimension_reference;
    int validation_offset = 0;
    std::string reference_image = "left";
    bool strict_quality = false;
    std::string dump_intermediates_directory;
    stitch::RenderOptions render_options;
};

void printUsage(const char* program_name) {
    std::cout << "USAGE:\n  " << program_name
              << " <left_image_path.jpg> <right_image_path.jpg> <panorama_path.jpg> --version 0|1|2|3"
              << " [--runs N] [--working-dimension PX] [--validation-offset N]"
              << " [--reference-image left|right] [--strict-quality]\n"
              << " [--disable-exposure-compensation] [--disable-seam-finding]"
              << " [--disable-multiband-blending] [--dump-intermediates DIR]\n\n"
              << "Version 0: sequential CPU Homography-only reference implementation.\n"
              << "Version 1: complete six-stage Basic CUDA pipeline (requires CUDA build and NVIDIA GPU).\n"
              << "Version 2: V1 with shared-memory tiled NMS in Stage 2.\n"
              << "Version 3: V2 with GPU compaction of surviving Stage 2 candidates.\n"
              << "Pipeline: resize -> preprocess -> Harris features -> 128D RootSIFT descriptors -> "
              << "matching -> spatial validation split -> Homography RANSAC/validation -> "
              << "projective warp -> exposure compensation -> seam finding -> multi-band blending -> crop.\n";
}

std::string getArgumentValue(int& index, int argc, char** argv, const std::string& option_name) {
    if (index + 1 >= argc)
        throw std::runtime_error("Missing value for option " + option_name + ".");
    return argv[++index];
}

ProgramOptions parseArguments(int argc, char** argv) {
    if (argc == 2 && std::string(argv[1]) == "--help") {
        printUsage(argv[0]);
        std::exit(0);
    }
    if (argc < 5) {
        printUsage(argv[0]);
        throw std::runtime_error("Provide the LEFT image path, RIGHT image path, panorama output path, and --version 0|1|2|3.");
    }

    ProgramOptions options;
    options.left_image_path = argv[1];
    options.right_image_path = argv[2];
    options.panorama_path = argv[3];
    for (int i = 4; i < argc; ++i) {
        const std::string option = argv[i];
        if (option == "--version") options.version = std::stoi(getArgumentValue(i, argc, argv, option));
        else if (option == "--runs") options.runs = std::stoi(getArgumentValue(i, argc, argv, option));
        else if (option == "--working-dimension") options.working_dimension = std::stoi(getArgumentValue(i, argc, argv, option));
        else if (option == "--validation-offset") options.validation_offset = std::stoi(getArgumentValue(i, argc, argv, option));
        else if (option == "--reference-image") options.reference_image = getArgumentValue(i, argc, argv, option);
        else if (option == "--strict-quality") options.strict_quality = true;
        else if (option == "--dump-intermediates")
            options.dump_intermediates_directory = getArgumentValue(i, argc, argv, option);
        else if (option == "--disable-exposure-compensation")
            options.render_options.exposure_compensation = false;
        else if (option == "--disable-seam-finding")
            options.render_options.dynamic_seam_finding = false;
        else if (option == "--disable-multiband-blending")
            options.render_options.multi_band_blending = false;
        else if (option == "--help") {
            printUsage(argv[0]);
            std::exit(0);
        } else {
            throw std::runtime_error("Unknown option: " + option + ". Use --help to display usage information.");
        }
    }

    if (options.version < 0 || options.version > 3)
        throw std::runtime_error(
            "--version accepts only 0 (CPU V0), 1 (CUDA V1), 2 (CUDA V2) or 3 (CUDA V3).");
    if (options.runs < 1) throw std::runtime_error("--runs must be at least 1.");
    if (options.working_dimension < 256 || options.working_dimension > 8192)
        throw std::runtime_error("--working-dimension must be in the range [256, 8192].");
    if (options.validation_offset < 0 || options.validation_offset > 15)
        throw std::runtime_error("--validation-offset must be in the range [0, 15].");
    if (options.reference_image != "left" && options.reference_image != "right")
        throw std::runtime_error("--reference-image accepts only left or right.");
    return options;
}

double calculateMean(const std::vector<double>& values) {
    if (values.empty()) return 0.0;
    return std::accumulate(values.begin(), values.end(), 0.0) / static_cast<double>(values.size());
}

double calculateMinimum(const std::vector<double>& values) {
    if (values.empty()) return 0.0;
    return *std::min_element(values.begin(), values.end());
}

void printTiming(const char* label, const std::vector<double>& values) {
    std::cout << label << ": " << calculateMean(values) << '\n';
}

const char* qualityStatusLabel(const std::string& status) {
    if (status == "PASS") return "PASS";
    if (status == "WARNING") return "WARNING";
    return "FAIL";
}

} // namespace

int main(int argc, char** argv) {
    try {
        const ProgramOptions options = parseArguments(argc, argv);

        const bool use_cuda = options.version >= 1;
        const bool use_tiled_nms = options.version >= 2;
        const bool compact_stage2_candidates = options.version >= 3;
        const char* cuda_program_name = options.version == 3
            ? "Panorama stitching - CUDA V3 Tiled NMS with Candidate Compaction\n"
            : (options.version == 2
                ? "Panorama stitching - CUDA V2 Shared-Memory Tiled NMS\n"
                : "Panorama stitching - CUDA V1 Basic\n");

        stitch::CudaRuntimeInfo cuda_runtime;
        if (use_cuda) {
            const stitch::CudaFoundationStatus cuda_status =
                stitch::initializeCudaV1Foundation();
            cuda_runtime = cuda_status.runtime;

            std::cout << "PROGRAM: " << cuda_program_name
                      << "VERSION: " << options.version << '\n'
                      << "CUDA_BACKEND_COMPILED: " << (cuda_runtime.backend_compiled ? "YES" : "NO") << '\n'
                      << "CUDA_RUNTIME_AVAILABLE: " << (cuda_runtime.runtime_available ? "YES" : "NO") << '\n'
                      << "CUDA_DEVICE_COUNT: " << cuda_runtime.device_count << '\n';
            if (cuda_runtime.runtime_available) {
                std::cout << "CUDA_DEVICE_ORDINAL: " << cuda_runtime.device_ordinal << '\n'
                          << "CUDA_DEVICE_NAME: " << cuda_runtime.device_name << '\n'
                          << "CUDA_COMPUTE_CAPABILITY: "
                          << cuda_runtime.compute_capability_major << '.'
                          << cuda_runtime.compute_capability_minor << '\n'
                          << "CUDA_RUNTIME_VERSION: " << cuda_runtime.runtime_version << '\n'
                          << "CUDA_DRIVER_VERSION: " << cuda_runtime.driver_version << '\n'
                          << "CUDA_TOTAL_MEMORY_BYTES: " << cuda_runtime.total_memory_bytes << '\n'
                          << "CUDA_FREE_MEMORY_BYTES: " << cuda_runtime.free_memory_bytes << '\n';
            }
            if (!cuda_runtime.error_message.empty())
                std::cout << "CUDA_DIAGNOSTIC: " << cuda_runtime.error_message << '\n';

            if (!cuda_runtime.backend_compiled || !cuda_runtime.runtime_available) {
                std::cout << "CUDA_FOUNDATION_STATUS: NOT_READY\n"
                          << "V1_IMPLEMENTED_KERNELS: 24/24 (SOURCE IMPLEMENTED; RUNTIME NOT VERIFIED)\n"
                          << "V1_IMPLEMENTED_STAGES: 6/6 (STAGE APIS INTEGRATED IN SOURCE)\n"
                          << "V1_PIPELINE_STATUS: CUDA_BACKEND_UNAVAILABLE\n"
                          << "CUDA_STATUS_MESSAGE: " << cuda_status.message << '\n';
                return 2;
            }
            std::cout << "CUDA_FOUNDATION_STATUS: READY\n"
                      << "V1_IMPLEMENTED_KERNELS: 24/24\n"
                      << "V1_IMPLEMENTED_STAGES: 6/6\n"
                      << "V1_PIPELINE_STATUS: READY_TO_EXECUTE\n"
                      << "CUDA_STATUS_MESSAGE: " << cuda_status.message << '\n';
        }

        const stitch::Image left = stitch::loadJpeg(options.left_image_path);
        const stitch::Image right = stitch::loadJpeg(options.right_image_path);
        const bool use_left_as_reference = options.reference_image == "left";
        const stitch::Image& image_a = use_left_as_reference ? left : right;
        const stitch::Image& image_b = use_left_as_reference ? right : left;

        std::cout << "PROGRAM: "
                  << (use_cuda ? cuda_program_name
                               : "Panorama stitching - sequential CPU Homography-only\n")
                  << "TRANSFORM_MODEL: GLOBAL_HOMOGRAPHY\n"
                  << "INPUT_LEFT_SIZE: " << left.width << " x " << left.height << " px\n"
                  << "INPUT_RIGHT_SIZE: " << right.width << " x " << right.height << " px\n"
                  << "REFERENCE_IMAGE: " << options.reference_image << '\n'
                  << "MOVING_IMAGE: " << (use_left_as_reference ? "right" : "left") << '\n'
                  << "WORKING_DIMENSION: " << options.working_dimension << " px\n"
                  << "VALIDATION_OFFSET: " << options.validation_offset << '\n'
                  << "RUNS: " << options.runs << '\n'
                  << "EXPOSURE_COMPENSATION: " << (options.render_options.exposure_compensation ? "ENABLED" : "DISABLED") << '\n'
                  << "DYNAMIC_PROGRAMMING_SEAM: " << (options.render_options.dynamic_seam_finding ? "ENABLED" : "DISABLED") << '\n'
                  << "MULTIBAND_BLENDING: " << (options.render_options.multi_band_blending ? "ENABLED" : "DISABLED") << '\n'
                  << "PIPELINE_DESCRIPTION: "
                  << (use_cuda
                      ? (options.version == 3
                          ? "CUDA V3: resize(CPU) -> preprocess(GPU) -> Harris tiled NMS + candidate compaction(GPU) -> descriptor(GPU) -> "
                            "matching(GPU distance/nearest-two + CPU policy) -> Homography(GPU fit/score + CPU control) -> "
                            "warp/exposure/seam/blending(GPU core + CPU metadata/post-processing)"
                          : (options.version == 2
                          ? "CUDA V2: resize(CPU) -> preprocess(GPU) -> Harris tiled NMS(GPU) -> descriptor(GPU) -> "
                            "matching(GPU distance/nearest-two + CPU policy) -> Homography(GPU fit/score + CPU control) -> "
                            "warp/exposure/seam/blending(GPU core + CPU metadata/post-processing)"
                          : "CUDA V1: resize(CPU) -> preprocess(GPU) -> Harris(GPU) -> descriptor(GPU) -> "
                        "matching(GPU distance/nearest-two + CPU policy) -> Homography(GPU fit/score + CPU control) -> "
                        "warp/exposure/seam/blending(GPU core + CPU metadata/post-processing)"))
                      : stitch::pipelineDescription()) << '\n'
                  << "INTERMEDIATE_DUMP: "
                  << (options.dump_intermediates_directory.empty() ? "DISABLED" : options.dump_intermediates_directory) << '\n';

        // Warm-up and timed runs never write debug intermediates. When requested,
        // a separate diagnostic execution is performed after timing so disk I/O
        // and debug D2H copies cannot contaminate the benchmark measurements.
        const auto run_selected_pipeline = [&]() {
            if (use_cuda) {
                return stitch::runCudaV1Pipeline(
                    image_a, image_b, options.working_dimension, options.validation_offset,
                    options.render_options, std::string{},
                    use_tiled_nms, compact_stage2_candidates);
            }
            return stitch::runPipeline(
                image_a, image_b, options.working_dimension, options.validation_offset,
                options.render_options);
        };

        const stitch::PipelineResult warmup = run_selected_pipeline();
        if (!warmup.success) {
            std::cout << "EXECUTION_STATUS: FAIL\nQUALITY_STATUS: FAIL\n"
                      << "QUALITY_FAILURE: " << warmup.failure_reason << '\n';
            return 1;
        }

        std::vector<double> resample_times, preprocess_times, detection_times, description_times;
        std::vector<double> matching_times, split_times, homography_times, warp_blend_times;
        std::vector<double> quality_times, other_times, total_times;
        for (auto* samples : {&resample_times, &preprocess_times, &detection_times,
                              &description_times, &matching_times, &split_times,
                              &homography_times, &warp_blend_times, &quality_times,
                              &other_times, &total_times}) {
            samples->reserve(static_cast<std::size_t>(options.runs));
        }

        std::vector<stitch::CudaPipelineTimingDiagnostics> cuda_samples;
        stitch::PipelineResult final_result;
        for (int run_index = 0; run_index < options.runs; ++run_index) {
            final_result = run_selected_pipeline();
            if (!final_result.success) throw std::runtime_error(final_result.failure_reason);
            resample_times.push_back(final_result.times.resample_ms);
            preprocess_times.push_back(final_result.times.preprocess_ms);
            detection_times.push_back(final_result.times.detect_ms);
            description_times.push_back(final_result.times.describe_ms);
            matching_times.push_back(final_result.times.matching_ms);
            split_times.push_back(final_result.times.match_split_ms);
            homography_times.push_back(final_result.times.homography_ms);
            warp_blend_times.push_back(final_result.times.warp_blend_ms);
            quality_times.push_back(final_result.times.quality_ms);
            other_times.push_back(final_result.times.other_ms);
            total_times.push_back(final_result.times.total_ms);
            cuda_samples.push_back(final_result.cuda_timing);
            std::cout << "RUN: " << (run_index + 1) << '/' << options.runs << " - "
                      << std::fixed << std::setprecision(2)
                      << final_result.times.total_ms << " ms\n";
        }

        if (use_cuda && !options.dump_intermediates_directory.empty()) {
            const stitch::PipelineResult dump_result = stitch::runCudaV1Pipeline(
                image_a, image_b, options.working_dimension, options.validation_offset,
                options.render_options, options.dump_intermediates_directory,
                use_tiled_nms, compact_stage2_candidates);
            if (!dump_result.success) {
                throw std::runtime_error(
                    "The untimed intermediate-dump execution failed: " + dump_result.failure_reason);
            }
            final_result.cuda_timing.intermediates_dumped = true;
            final_result.cuda_timing.dump_directory = options.dump_intermediates_directory;
        }

        stitch::saveJpeg(final_result.panorama, options.panorama_path, 95);
        const auto& validation = final_result.stats.homography_validation;
        std::cout << std::defaultfloat << std::setprecision(10)
                  << "EXECUTION_STATUS: PASS\n"
                  << "PANORAMA_PATH: " << options.panorama_path << '\n'
                  << "PANORAMA_OUTPUT_WIDTH_PX: " << final_result.panorama.width << '\n'
                  << "PANORAMA_OUTPUT_HEIGHT_PX: " << final_result.panorama.height << '\n'
                  << "PANORAMA_OUTPUT_CANVAS_SIZE: " << final_result.panorama.width << " x "
                  << final_result.panorama.height << " px\n"
                  << "VALID_PIXEL_RETENTION_RATIO: " << final_result.stats.crop.valid_pixel_retention_ratio << '\n'
                  << "VALID_PIXELS_BEFORE_CROP: " << final_result.stats.crop.valid_pixels_before_crop << '\n'
                  << "VALID_PIXELS_RETAINED: " << final_result.stats.crop.valid_pixels_retained << '\n'
                  << "KEYPOINTS_IMAGE_A: " << final_result.stats.keypoints_a << '\n'
                  << "KEYPOINTS_IMAGE_B: " << final_result.stats.keypoints_b << '\n'
                  << "DESCRIPTORS_IMAGE_A: " << final_result.stats.descriptors_a << '\n'
                  << "DESCRIPTORS_IMAGE_B: " << final_result.stats.descriptors_b << '\n'
                  << "WORKING_WIDTH_A: " << final_result.stats.working_width_a << '\n'
                  << "WORKING_HEIGHT_A: " << final_result.stats.working_height_a << '\n'
                  << "WORKING_WIDTH_B: " << final_result.stats.working_width_b << '\n'
                  << "WORKING_HEIGHT_B: " << final_result.stats.working_height_b << '\n'
                  << "FEATURE_BUDGET_A: " << final_result.stats.feature_budget_a << '\n'
                  << "FEATURE_BUDGET_B: " << final_result.stats.feature_budget_b << '\n'
                  << "GAUSSIAN_SIGMA_PX: " << final_result.stats.preprocess_sigma_px << '\n'
                  << "RANSAC_THRESHOLD_PX: " << final_result.stats.ransac_threshold_px << '\n'
                  << "BLEND_RADIUS_PX: " << final_result.stats.blend_radius_px << '\n'
                  << "GOOD_MATCHES: " << final_result.stats.good_matches << '\n'
                  << "POSSIBLE_DESCRIPTOR_PAIRS: " << final_result.stats.matching.possible_pairs << '\n'
                  << "SCALE_REJECTED_PAIRS: " << final_result.stats.matching.scale_rejected_pairs << '\n'
                  << "DESCRIPTOR_DISTANCE_EVALUATIONS: " << final_result.stats.matching.descriptor_evaluations << '\n'
                  << "EARLY_ABANDONED_PAIRS: " << final_result.stats.matching.early_abandoned_pairs << '\n'
                  << "FORWARD_RATIO_PASSES: " << final_result.stats.matching.ratio_pass << '\n'
                  << "REVERSE_RATIO_PASSES: " << final_result.stats.matching.reverse_ratio_pass << '\n'
                  << "MUTUAL_CROSS_CHECK_PASSES: " << final_result.stats.matching.mutual_pass << '\n'
                  << "DUPLICATE_MATCHES_REJECTED: " << final_result.stats.matching.physical_duplicate_rejected << '\n'
                  << "TRAINING_MATCHES: " << final_result.stats.raw_training_matches << '\n'
                  << "TRAINING_INLIERS: " << final_result.stats.inliers << '\n'
                  << "HOLDOUT_MATCHES: " << final_result.stats.raw_holdout_matches << '\n'
                  << "HOMOGRAPHY_VALID_POINTS: " << validation.valid_points << '\n'
                  << "HOMOGRAPHY_CONSISTENT_POINTS: " << validation.consistent_points << '\n'
                  << "HOMOGRAPHY_CONSISTENCY_RATIO: " << validation.consistency_ratio << '\n'
                  << "HOMOGRAPHY_HOLDOUT_RMSE_PX: " << validation.rmse_px << '\n'
                  << "HOMOGRAPHY_HOLDOUT_MEDIAN_PX: " << validation.median_px << '\n'
                  << "HOMOGRAPHY_HOLDOUT_P90_PX: " << validation.p90_px << '\n'
                  << "HOMOGRAPHY_HOLDOUT_RAW_P90_PX: " << validation.raw_p90_px << '\n'
                  << "NORMALIZED_HOLDOUT_RMSE: " << final_result.stats.quality.normalized_holdout_rmse << '\n'
                  << "NORMALIZED_HOLDOUT_P90: " << final_result.stats.quality.normalized_holdout_p90 << '\n'
                  << "QUALITY_STATUS: " << qualityStatusLabel(final_result.stats.quality.status) << '\n';

        if (use_cuda) {
            const auto& cuda = final_result.cuda_timing;
            std::cout << "CUDA_V" << options.version << "_PIPELINE_STATUS: FULL_PIPELINE_EXECUTED\n"
                      << "CUDA_STAGE1_RECORDED_DEVICE_MS: " << cuda.stage1_recorded_device_ms << '\n'
                      << "CUDA_STAGE2_RECORDED_DEVICE_MS: " << cuda.stage2_recorded_device_ms << '\n'
                      << "CUDA_STAGE3_RECORDED_DEVICE_MS: " << cuda.stage3_recorded_device_ms << '\n'
                      << "CUDA_STAGE4_RECORDED_DEVICE_MS: " << cuda.stage4_recorded_device_ms << '\n'
                      << "CUDA_STAGE5_RECORDED_DEVICE_MS: " << cuda.stage5_recorded_device_ms << '\n'
                      << "CUDA_STAGE6_RECORDED_DEVICE_MS: " << cuda.stage6_recorded_device_ms << '\n'
                      << "CUDA_TOTAL_RECORDED_DEVICE_MS: " << cuda.total_recorded_device_ms << '\n'
                      << "CUDA_H2D_EVENT_MS: " << cuda.host_to_device_ms << '\n'
                      << "CUDA_D2H_EVENT_MS: " << cuda.device_to_host_ms << '\n'
                      << "CUDA_INTERMEDIATES_DUMPED: " << (cuda.intermediates_dumped ? "YES" : "NO") << '\n';
            if (cuda.intermediates_dumped)
                std::cout << "CUDA_INTERMEDIATES_DIRECTORY: " << cuda.dump_directory << '\n';
        }

        for (std::size_t level = 0; level < final_result.stats.keypoints_by_octave_a.size(); ++level) {
            std::cout << "KEYPOINTS_IMAGE_A_SCALE_" << (level + 1) << ": "
                      << final_result.stats.keypoints_by_octave_a[level] << '\n';
            std::cout << "KEYPOINTS_IMAGE_B_SCALE_" << (level + 1) << ": "
                      << final_result.stats.keypoints_by_octave_b[level] << '\n';
        }

        if (final_result.has_estimated_homography) {
            const char* direction = use_left_as_reference ? "RIGHT_TO_LEFT" : "LEFT_TO_RIGHT";
            std::cout << "ESTIMATED_HOMOGRAPHY_" << direction << ": ";
            for (std::size_t i = 0; i < final_result.estimated_homography_b_to_a.v.size(); ++i) {
                if (i != 0) std::cout << ',';
                std::cout << std::setprecision(12) << final_result.estimated_homography_b_to_a.v[i];
            }
            std::cout << '\n';
        }
        for (const std::string& warning : final_result.stats.quality.warnings)
            std::cout << "QUALITY_WARNING: " << warning << '\n';
        for (const std::string& failure : final_result.stats.quality.failures)
            std::cout << "QUALITY_FAILURE: " << failure << '\n';

        std::cout << std::fixed << std::setprecision(3) << "\nAVERAGE_STAGE_TIMES_MS\n";
        printTiming("RESAMPLE_TIME_MS", resample_times);
        printTiming("PREPROCESS_TIME_MS", preprocess_times);
        printTiming("KEYPOINT_DETECTION_TIME_MS", detection_times);
        printTiming("DESCRIPTOR_TIME_MS", description_times);
        printTiming("MATCHING_TIME_MS", matching_times);
        printTiming("HOLDOUT_SPLIT_TIME_MS", split_times);
        printTiming("HOMOGRAPHY_ESTIMATION_TIME_MS", homography_times);
        printTiming("WARP_AND_BLEND_TIME_MS", warp_blend_times);
        printTiming("QUALITY_EVALUATION_TIME_MS", quality_times);
        printTiming("UNACCOUNTED_TIME_MS", other_times);
        std::cout << "END_TO_END_AVERAGE_MS: " << calculateMean(total_times)
                  << "\nEND_TO_END_MINIMUM_MS: " << calculateMinimum(total_times) << '\n';

        if (use_cuda) {
            // Stage 2 breakdown: mean over timed runs, both images, all levels.
            using Sample = stitch::CudaPipelineTimingDiagnostics;
            const auto mean = [&](double Sample::*field) {
                double sum = 0.0;
                for (const Sample& sample : cuda_samples) sum += sample.*field;
                return sum / static_cast<double>(cuda_samples.size());
            };
            const double scale_space = mean(&Sample::stage2_scale_space_ms);
            const double sobel = mean(&Sample::stage2_sobel_ms);
            const double harris = mean(&Sample::stage2_harris_ms);
            const double block_max = mean(&Sample::stage2_block_max_ms);
            const double nms = mean(&Sample::stage2_nms_ms);
            const double download = mean(&Sample::stage2_download_ms);
            const double selection = mean(&Sample::stage2_host_selection_ms);
            double nms_minimum = cuda_samples.front().stage2_nms_ms;
            for (const Sample& sample : cuda_samples)
                nms_minimum = std::min(nms_minimum, sample.stage2_nms_ms);
            const double other = calculateMean(detection_times) -
                (scale_space + sobel + harris + block_max + nms + download + selection);
            std::cout << "STAGE2_SCALE_SPACE_MS: " << scale_space << '\n'
                      << "STAGE2_SOBEL_MS: " << sobel << '\n'
                      << "STAGE2_HARRIS_RESPONSE_MS: " << harris << '\n'
                      << "STAGE2_BLOCK_MAX_MS: " << block_max << '\n'
                      << "STAGE2_NMS_KERNEL_MS: " << nms << '\n'
                      << "STAGE2_NMS_KERNEL_MIN_MS: " << nms_minimum << '\n'
                      << "STAGE2_CANDIDATE_DOWNLOAD_MS: " << download << '\n'
                      << "STAGE2_HOST_SELECTION_MS: " << selection << '\n'
                      << "STAGE2_HOST_OTHER_MS: " << other << '\n'
                      << "STAGE2_SCALE_PIXELS: "
                      << final_result.cuda_timing.stage2_scale_pixels << '\n'
                      << "STAGE2_RECORDS_DOWNLOADED: "
                      << final_result.cuda_timing.stage2_records_downloaded << '\n'
                      << "STAGE2_NMS_SURVIVORS: "
                      << final_result.cuda_timing.stage2_nms_survivors << '\n';
        }

        if (options.strict_quality) {
            if (final_result.stats.quality.status == "FAIL") return 3;
            if (final_result.stats.quality.status == "WARNING") return 2;
        }
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "PROGRAM_ERROR: " << error.what() << '\n';
        return 1;
    }
}
