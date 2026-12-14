// Command-line boundary for the C++ pipeline. It validates arguments, loads the two JPEGs,
// selects which input is reference A, performs one untimed warm-up, runs the requested timed
// repetitions, saves the final panorama, and prints machine-readable key/value diagnostics.
// Python experiment scripts consume these diagnostics; they do not implement stitching.

#include "stitch/config.hpp"
#include "stitch/image_io.hpp"
#include "stitch/pipeline.hpp"

#include <algorithm>
#include <cstdlib>
#include <exception>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>


// MODULE OVERVIEW: Command-line application boundary: parses user options, loads the two inputs, invokes the C++ pipeline, and prints machine-readable diagnostics. Image stitching itself is implemented in stitching_core.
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
};

// Prints supported command-line options and their defaults for reproducible runs.
void printUsage(const char* program_name) {
    std::cout
        << "USAGE:\n  " << program_name
        << " <left_image_path.jpg> <right_image_path.jpg> <panorama_path.jpg> --version 0"
        << " [--runs N] [--working-dimension PX] [--validation-offset N]"
        << " [--reference-image left|right] [--strict-quality]\n\n"
        << "This is the sequential CPU implementation.\n"
        << "The program estimates a global Homography, evaluates the spherical camera on the same independent validation set, and selects a model automatically.\n"
        << "Multi-Plane and Ground-Plane experimental modes are not implemented.\n"
        << "Options: --version 0, --runs N, --working-dimension PX, --validation-offset N, --reference-image left|right, --strict-quality.\n";
}

// Reads the value following a CLI option and advances the argument cursor.
std::string getArgumentValue(int& index, int argc, char** argv, const std::string& option_name) {
    if (index + 1 >= argc) {
        throw std::runtime_error("Missing value for option " + option_name + ".");
    }
    return argv[++index];
}

// Validates CLI arguments and builds the immutable options passed to the pipeline.
ProgramOptions parseArguments(int argc, char** argv) {
    if (argc == 2 && std::string(argv[1]) == "--help") {
        printUsage(argv[0]);
        std::exit(0);
    }
    if (argc < 5) {
        printUsage(argv[0]);
        throw std::runtime_error("Provide the LEFT image path, RIGHT image path, panorama output path, and --version 0.");
    }

    ProgramOptions options;
    options.left_image_path = argv[1];
    options.right_image_path = argv[2];
    options.panorama_path = argv[3];

    for (int i = 4; i < argc; ++i) {
        const std::string option = argv[i];
        if (option == "--version") {
            options.version = std::stoi(getArgumentValue(i, argc, argv, option));
        } else if (option == "--runs") {
            options.runs = std::stoi(getArgumentValue(i, argc, argv, option));
        } else if (option == "--working-dimension") {
            options.working_dimension = std::stoi(getArgumentValue(i, argc, argv, option));
        } else if (option == "--validation-offset") {
            options.validation_offset = std::stoi(getArgumentValue(i, argc, argv, option));
        } else if (option == "--reference-image") {
            options.reference_image = getArgumentValue(i, argc, argv, option);
        } else if (option == "--strict-quality") {
            options.strict_quality = true;
        } else if (option == "--help") {
            printUsage(argv[0]);
            std::exit(0);
        } else {
            throw std::runtime_error("Unknown option: " + option + ". Use --help to display usage information.");
        }
    }

    if (options.version != 0) {
        throw std::runtime_error("Only the compatibility selector --version 0 is supported.");
    }
    if (options.runs < 1) {
        throw std::runtime_error("--runs must be at least 1.");
    }
    if (options.working_dimension < 256 || options.working_dimension > 8192) {
        throw std::runtime_error("--working-dimension must be in the range [256, 8192].");
    }
    if (options.validation_offset < 0 || options.validation_offset > 15) {
        throw std::runtime_error("--validation-offset must be in the range [0, 15].");
    }
    if (options.reference_image != "left" && options.reference_image != "right") {
        throw std::runtime_error("--reference-image accepts only left or right.");
    }
    return options;
}

// Computes the arithmetic mean of measured run durations; empty input returns zero.
double calculateMean(const std::vector<double>& values) {
    if (values.empty()) return 0.0;
    return std::accumulate(values.begin(), values.end(), 0.0) /
           static_cast<double>(values.size());
}

// Computes the minimum measured duration; empty input returns zero.
double calculateMinimum(const std::vector<double>& values) {
    if (values.empty()) return 0.0;
    return *std::min_element(values.begin(), values.end());
}

// Emits machine-readable timing labels consumed by the benchmark CSV parser.
void printTiming(const char* label, const std::vector<double>& values) {
    std::cout << label << ": " << calculateMean(values) << '\n';
}

// Converts internal quality status into a stable report label.
const char* qualityStatusLabel(const std::string& status) {
    if (status == "PASS") return "PASS";
    if (status == "WARNING") return "WARNING";
    return "FAIL";
}

// Converts the selected geometry enum/name into a stable human-readable label.
const char* modelName(const std::string& model) {
    if (model == "global_homography") return "Global Homography";
    if (model == "spherical_camera") return "Spherical Camera";
    if (model == "spherical_camera+local" ||
        model == "spherical_camera+validated_local") return "Spherical Camera with Validated Local Correction";
    return "Undecided";
}

// Explains why model selection accepted Homography or the spherical camera.
const char* explainModelDecision(const std::string& decision_code) {
    if (decision_code == "homography_only_valid_consensus")
        return "Only Homography satisfies the validation-set consensus criteria.";
    if (decision_code == "spherical_only_valid_consensus")
        return "Only the spherical camera satisfies the validation-set consensus criteria.";
    if (decision_code == "spherical_exceeds_minimum_score_gain")
        return "The spherical camera improves the validation score by more than the configured minimum.";
    if (decision_code == "homography_preferred_spherical_gain_below_margin")
        return "Homography is retained because the spherical-camera improvement is below the configured minimum.";
    if (decision_code == "no_valid_consensus_homography_fallback")
        return "No model satisfies the consensus criteria; the fallback Homography is used.";
    return "No explanation is available for this decision code.";
}

} // End anonymous namespace

// CLI entry point; all image algorithms are delegated to stitch::runPipeline().
int main(int argc, char** argv) {
    try {
        const ProgramOptions options = parseArguments(argc, argv);
        const stitch::Image left = stitch::loadJpeg(options.left_image_path);
        const stitch::Image right = stitch::loadJpeg(options.right_image_path);
        const bool use_left_as_reference = options.reference_image == "left";
        const stitch::Image& image_a = use_left_as_reference ? left : right;
        const stitch::Image& image_b = use_left_as_reference ? right : left;

        std::cout << "PROGRAM: Panorama stitching - sequential CPU\n"
                  << "INPUT_LEFT_SIZE: " << left.width << " x " << left.height << " px\n"
                  << "INPUT_RIGHT_SIZE: " << right.width << " x " << right.height << " px\n"
                  << "REFERENCE_IMAGE: " << options.reference_image << '\n'
                  << "MOVING_IMAGE: " << (use_left_as_reference ? "right" : "left") << '\n'
                  << "WORKING_DIMENSION: " << options.working_dimension << " px\n"
                  << "VALIDATION_OFFSET: " << options.validation_offset << '\n'
                  << "RUNS: " << options.runs << '\n'
                  << "PIPELINE_DESCRIPTION: " << stitch::pipelineDescription() << '\n';

        const stitch::PipelineResult warmup_result = stitch::runPipeline(
            image_a, image_b, options.working_dimension, options.validation_offset);
        if (!warmup_result.success) {
            std::cout << "EXECUTION_STATUS: FAIL\n"
                      << "QUALITY_STATUS: FAIL\n"
                      << "QUALITY_FAILURE: " << warmup_result.failure_reason << '\n';
            return 1;
        }

        std::vector<double> resample_times, preprocess_times;
        std::vector<double> detection_times, description_times;
        std::vector<double> matching_times, split_times, homography_times;
        std::vector<double> warp_blend_times, quality_times;
        std::vector<double> other_times, total_times;
        for (auto* samples : {&resample_times, &preprocess_times,
                                &detection_times, &description_times,
                                &matching_times, &split_times, &homography_times,
                                &warp_blend_times, &quality_times,
                                &other_times, &total_times}) {
            samples->reserve(static_cast<std::size_t>(options.runs));
        }

        stitch::PipelineResult final_result;
        for (int run_index = 0; run_index < options.runs; ++run_index) {
            final_result = stitch::runPipeline(
                image_a, image_b, options.working_dimension, options.validation_offset);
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
            std::cout << "RUN: " << (run_index + 1) << '/' << options.runs << " - "
                      << std::fixed << std::setprecision(2)
                      << final_result.times.total_ms << " ms\n";
        }

        stitch::saveJpeg(final_result.panorama, options.panorama_path, 95);
        std::cout << std::defaultfloat << std::setprecision(10)
                  << "EXECUTION_STATUS: PASS\n"
                  << "PANORAMA_PATH: " << options.panorama_path << '\n'
                  << "PANORAMA_OUTPUT_WIDTH_PX: " << final_result.panorama.width << '\n'
                  << "PANORAMA_OUTPUT_HEIGHT_PX: " << final_result.panorama.height << '\n'
                  << "PANORAMA_OUTPUT_CANVAS_SIZE: "
                  << final_result.panorama.width << " x " << final_result.panorama.height << " px\n"
                  << "VALID_PIXEL_RETENTION_RATIO: " << final_result.stats.crop.valid_pixel_retention_ratio << '\n'
                  << "VALID_PIXELS_BEFORE_CROP: " << final_result.stats.crop.valid_pixels_before_crop << '\n'
                  << "VALID_PIXELS_RETAINED: " << final_result.stats.crop.valid_pixels_retained << '\n'
                  << "SELECTED_MODEL: " << modelName(final_result.stats.geometry_model.selected_model) << '\n'
                  << "MODEL_SELECTION_DECISION: " << explainModelDecision(final_result.stats.geometry_model.decision) << '\n'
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
                  << "TRAINING_INLIERS: " << final_result.stats.inliers << '\n'
                  << "HOLDOUT_MATCHES: " << final_result.stats.geometry_model.validation_matches << '\n'
                  << "HOMOGRAPHY_VALID_POINTS: " << final_result.stats.geometry_model.homography_valid_points << '\n'
                  << "SPHERICAL_VALID_POINTS: " << final_result.stats.geometry_model.spherical_valid_points << '\n'
                  << "HOMOGRAPHY_CANDIDATE_VALID: " << (final_result.stats.geometry_model.homography_candidate_valid ? 1 : 0) << '\n'
                  << "SPHERICAL_CANDIDATE_VALID: " << (final_result.stats.geometry_model.spherical_candidate_valid ? 1 : 0) << '\n'
                  << "HOMOGRAPHY_VALIDATION_SCORE: " << final_result.stats.geometry_model.homography_score << '\n'
                  << "SPHERICAL_VALIDATION_SCORE: " << final_result.stats.geometry_model.spherical_score << '\n'
                  << "SPHERICAL_SCORE_GAIN: " << final_result.stats.geometry_model.spherical_score_gain << '\n'
                  << "SPHERICAL_REQUIRED_SCORE_GAIN: " << final_result.stats.geometry_model.spherical_required_score_gain << '\n'
                  << "SELECTED_HOLDOUT_CONSISTENT_POINTS: " << final_result.stats.geometry_model.selected_consistent_points << '\n'
                  << "SELECTED_HOLDOUT_CONSISTENCY_RATIO: " << final_result.stats.geometry_model.selected_consistency_ratio << '\n'
                  << "SELECTED_HOLDOUT_RMSE_PX: " << final_result.stats.geometry_model.selected_validation_rmse_px << '\n'
                  << "SELECTED_HOLDOUT_P90_PX: " << final_result.stats.geometry_model.selected_validation_p90_px << '\n'
                  << "HOMOGRAPHY_HOLDOUT_CONSISTENT_POINTS: " << final_result.stats.geometry_model.homography_consistent_points << '\n'
                  << "HOMOGRAPHY_HOLDOUT_CONSISTENCY_RATIO: " << final_result.stats.geometry_model.homography_consistency_ratio << '\n'
                  << "HOMOGRAPHY_HOLDOUT_RMSE_PX: " << final_result.stats.geometry_model.homography_validation_rmse_px << '\n'
                  << "HOMOGRAPHY_HOLDOUT_P90_PX: " << final_result.stats.geometry_model.homography_validation_p90_px << '\n'
                  << "NORMALIZED_HOLDOUT_RMSE: " << final_result.stats.quality.normalized_model_selection_rmse << '\n'
                  << "NORMALIZED_HOLDOUT_P90: " << final_result.stats.quality.normalized_model_selection_p90 << '\n'
                  << "QUALITY_STATUS: " << qualityStatusLabel(final_result.stats.quality.status) << '\n';

        for (std::size_t level = 0; level < final_result.stats.keypoints_by_octave_a.size(); ++level) {
            std::cout << "KEYPOINTS_IMAGE_A_SCALE_" << (level + 1) << ": "
                      << final_result.stats.keypoints_by_octave_a[level] << '\n';
            std::cout << "KEYPOINTS_IMAGE_B_SCALE_" << (level + 1) << ": "
                      << final_result.stats.keypoints_by_octave_b[level] << '\n';
        }

        if (final_result.has_estimated_homography) {
            const char* homography_direction =
                use_left_as_reference ? "RIGHT_TO_LEFT" : "LEFT_TO_RIGHT";
            std::cout << "ESTIMATED_HOMOGRAPHY_" << homography_direction << ": ";
            for (std::size_t i = 0; i < final_result.estimated_homography_b_to_a.v.size(); ++i) {
                if (i != 0) std::cout << ',';
                std::cout << std::setprecision(12) << final_result.estimated_homography_b_to_a.v[i];
            }
            std::cout << '\n';
        }
        for (const std::string& warning : final_result.stats.quality.warnings) {
            std::cout << "QUALITY_WARNING: " << warning << '\n';
        }
        for (const std::string& error : final_result.stats.quality.failures) {
            std::cout << "QUALITY_FAILURE: " << error << '\n';
        }

        std::cout << std::fixed << std::setprecision(3)
                  << "\nAVERAGE_STAGE_TIMES_MS\n";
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
