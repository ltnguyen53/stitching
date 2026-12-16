// Panorama stitching CLI: sequential CPU V0 and Basic CUDA V1.
#include "stitch/config.hpp"
#include "stitch/image_io.hpp"
#include "stitch/pipeline.hpp"

#ifndef STITCH_HAS_CUDA
#define STITCH_HAS_CUDA 0
#endif

#if STITCH_HAS_CUDA
#include "stitch_cuda/cuda_backend.hpp"
#include "stitch_cuda/cuda_pipeline.hpp"
#endif

#include <algorithm>
#include <cstdlib>
#include <exception>
#include <iomanip>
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
    bool cuda_smoke_test = false;
    stitch::RenderOptions render_options;
};

void printUsage(const char* program_name) {
    std::cout
        << "USAGE:\n  " << program_name
        << " <left_image_path.jpg> <right_image_path.jpg> <panorama_path.jpg> --version <0|1>"
        << " [--runs N] [--working-dimension PX] [--validation-offset N]"
        << " [--reference-image left|right] [--strict-quality]\n"
        << " [--disable-exposure-compensation] [--disable-seam-finding]"
        << " [--disable-multiband-blending]\n\n"
        << "CUDA runtime diagnostic (not a project version):\n  " << program_name
        << " --cuda-smoke-test\n\n"
        << "Version 0: sequential CPU Homography-only reference pipeline.\n"
        << "Version 1: Basic CUDA panorama pipeline; independent A/B feature branches use separate streams,"
           " then join before matching.\n"
        << "CUDA V1 uses straightforward kernels and keeps image-processing stages on the GPU.\n"
        << "Pipeline: resampling -> preprocessing -> Harris detection -> 128D RootSIFT -> matching -> "
        << "spatial validation split -> Homography RANSAC/hold-out validation -> inverse warp -> "
        << "exposure compensation -> DP seam -> multi-band blending -> crop -> quality evaluation.\n";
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
    if (argc == 2 && std::string(argv[1]) == "--cuda-smoke-test") {
        ProgramOptions options;
        options.cuda_smoke_test = true;
        return options;
    }
    if (argc < 5) {
        printUsage(argv[0]);
        throw std::runtime_error(
            "Provide two input images, an output image, and --version 0 or --version 1. "
            "Use --cuda-smoke-test for a standalone runtime diagnostic.");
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
        else if (option == "--disable-exposure-compensation") options.render_options.exposure_compensation = false;
        else if (option == "--disable-seam-finding") options.render_options.dynamic_seam_finding = false;
        else if (option == "--disable-multiband-blending") options.render_options.multi_band_blending = false;
        else if (option == "--help") {
            printUsage(argv[0]);
            std::exit(0);
        } else {
            throw std::runtime_error("Unknown option: " + option + ". Use --help to display usage information.");
        }
    }

    if (options.version != 0 && options.version != 1)
        throw std::runtime_error("--version currently accepts 0 (CPU) or 1 (Basic CUDA).");
#if !STITCH_HAS_CUDA
    if (options.version == 1)
        throw std::runtime_error(
            "CUDA_BACKEND_STATUS: NOT_BUILT. Reconfigure with -DSTITCH_ENABLE_CUDA=ON on a CUDA toolkit runtime.");
#endif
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

        if (options.cuda_smoke_test) {
#if STITCH_HAS_CUDA
            const stitch::cuda_backend::SmokeTestResult smoke = stitch::cuda_backend::runSmokeTest();
            const auto& device = smoke.device;
            const double memory_mib = static_cast<double>(device.total_global_memory_bytes) / (1024.0 * 1024.0);
            std::cout << std::fixed << std::setprecision(3)
                      << "PROGRAM: CUDA runtime diagnostic\n"
                      << "CUDA_BACKEND_STATUS: " << (smoke.passed ? "PASS" : "FAIL") << '\n'
                      << "CUDA_DEVICE_INDEX: " << device.device_index << '\n'
                      << "CUDA_DEVICE_NAME: " << device.name << '\n'
                      << "CUDA_COMPUTE_CAPABILITY: " << device.compute_major << '.' << device.compute_minor << '\n'
                      << "CUDA_GLOBAL_MEMORY_MIB: " << memory_mib << '\n'
                      << "CUDA_MULTIPROCESSORS: " << device.multiprocessor_count << '\n'
                      << "CUDA_WARP_SIZE: " << device.warp_size << '\n'
                      << "CUDA_MAX_THREADS_PER_BLOCK: " << device.max_threads_per_block << '\n'
                      << "CUDA_DRIVER_VERSION: " << device.driver_version << '\n'
                      << "CUDA_RUNTIME_VERSION: " << device.runtime_version << '\n'
                      << "CUDA_SMOKE_ELEMENTS_CHECKED: " << smoke.elements_checked << '\n'
                      << "CUDA_SMOKE_OUTPUT_SUM: " << smoke.output_sum << '\n'
                      << "CUDA_SMOKE_KERNEL_TIME_MS: " << smoke.kernel_time_ms << '\n'
                      << "CUDA_SMOKE_MESSAGE: " << smoke.message << '\n';
            return smoke.passed ? 0 : 1;
#else
            std::cerr << "CUDA_BACKEND_STATUS: NOT_BUILT\n"
                      << "Build with -DSTITCH_ENABLE_CUDA=ON in a CUDA toolkit environment.\n";
            return 2;
#endif
        }

        const stitch::Image left = stitch::loadJpeg(options.left_image_path);
        const stitch::Image right = stitch::loadJpeg(options.right_image_path);
        const bool use_left_as_reference = options.reference_image == "left";
        const stitch::Image& image_a = use_left_as_reference ? left : right;
        const stitch::Image& image_b = use_left_as_reference ? right : left;

#if STITCH_HAS_CUDA
        stitch::cuda_backend::DeviceInfo cuda_device;
        if (options.version == 1) cuda_device = stitch::cuda_backend::queryActiveDevice();
#endif

        const auto run_pipeline = [&](const stitch::Image& a, const stitch::Image& b) {
            if (options.version == 0)
                return stitch::runPipeline(a, b, options.working_dimension,
                                           options.validation_offset, options.render_options);
#if STITCH_HAS_CUDA
            return stitch::cuda_backend::runPipelineCuda(a, b, options.working_dimension,
                                                          options.validation_offset, options.render_options);
#else
            throw std::runtime_error("CUDA V1 is not available in this CPU-only build.");
#endif
        };

        std::cout << "PROGRAM: Panorama stitching - "
                  << (options.version == 0 ? "sequential CPU Homography-only" : "Basic CUDA V1") << '\n'
                  << "VERSION: " << options.version << '\n'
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
                  << "MULTIBAND_BLENDING: " << (options.render_options.multi_band_blending ? "ENABLED" : "DISABLED") << '\n';
#if STITCH_HAS_CUDA
        if (options.version == 1) {
            std::cout << "CUDA_DEVICE_NAME: " << cuda_device.name << '\n'
                      << "CUDA_COMPUTE_CAPABILITY: " << cuda_device.compute_major << '.' << cuda_device.compute_minor << '\n'
                      << "CUDA_RUNTIME_VERSION: " << cuda_device.runtime_version << '\n'
                      << "CUDA_STREAM_TOPOLOGY: TWO_INDEPENDENT_IMAGE_STREAMS_JOIN_BEFORE_MATCHING\n";
        }
#endif
        if (options.version == 0)
            std::cout << "PIPELINE_DESCRIPTION: " << stitch::pipelineDescription() << '\n';

        // One untimed warm-up, as required by the course benchmark protocol.
        stitch::PipelineResult warmup = run_pipeline(image_a, image_b);
        if (!warmup.success) {
            std::cout << "EXECUTION_STATUS: FAIL\nQUALITY_STATUS: FAIL\n"
                      << "QUALITY_FAILURE: " << warmup.failure_reason << '\n';
            return 1;
        }

        std::vector<double> resample_times, preprocess_times, detection_times, description_times;
        std::vector<double> matching_times, split_times, homography_times, warp_blend_times;
        std::vector<double> quality_times, other_times, total_times;
        std::vector<double> h2d_times, d2h_times, kernel_times;
        for (auto* samples : {&resample_times, &preprocess_times, &detection_times,
                              &description_times, &matching_times, &split_times,
                              &homography_times, &warp_blend_times, &quality_times,
                              &other_times, &total_times, &h2d_times, &d2h_times, &kernel_times})
            samples->reserve(static_cast<std::size_t>(options.runs));

        stitch::PipelineResult final_result;
        for (int run_index = 0; run_index < options.runs; ++run_index) {
            final_result = run_pipeline(image_a, image_b);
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
            h2d_times.push_back(final_result.times.input_images_h2d_ms);
            d2h_times.push_back(final_result.times.final_panorama_d2h_ms);
            kernel_times.push_back(final_result.times.cuda_stage_device_span_sum_ms);
            std::cout << "RUN: " << (run_index + 1) << '/' << options.runs << " - "
                      << std::fixed << std::setprecision(2) << final_result.times.total_ms << " ms\n";
        }

        stitch::saveJpeg(final_result.panorama, options.panorama_path, 95);
        const auto& validation = final_result.stats.homography_validation;
        std::cout << std::defaultfloat << std::setprecision(10)
                  << "EXECUTION_STATUS: PASS\n"
                  << "PANORAMA_PATH: " << options.panorama_path << '\n'
                  << "PANORAMA_OUTPUT_WIDTH_PX: " << final_result.panorama.width << '\n'
                  << "PANORAMA_OUTPUT_HEIGHT_PX: " << final_result.panorama.height << '\n'
                  << "PANORAMA_OUTPUT_CANVAS_SIZE: " << final_result.panorama.width << " x " << final_result.panorama.height << " px\n"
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
        if (options.version == 1) {
            printTiming("INPUT_IMAGES_H2D_TIME_MS", h2d_times);
            printTiming("FINAL_PANORAMA_D2H_TIME_MS", d2h_times);
            printTiming("CUDA_MEASURED_STAGE_SPAN_SUM_MS", kernel_times);
        }
        std::cout << "END_TO_END_AVERAGE_MS: " << calculateMean(total_times)
                  << "\nEND_TO_END_MINIMUM_MS: " << calculateMinimum(total_times) << '\n';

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
