#!/usr/bin/env python3
"""Benchmark CPU V0 or Basic CUDA V1 on the same prepared panorama dataset."""

from __future__ import annotations

from cli_parser import EnglishArgumentParser
import csv
import re
import subprocess
from pathlib import Path

STANDARD_PAIRS = ("pair_01", "pair_02", "pair_03")
RESOLUTION_LEVELS = ("small", "medium", "large")
INPUT_SIZES = {
    "small": (1280, 720),
    "medium": (1920, 1080),
    "large": (3840, 2160),
}
WORKING_DIMENSION_BY_LEVEL = {"small": 1280, "medium": 1920, "large": 3840}

CSV_HEADERS = {
    "pair": "Pair", "pair_type": "Pair type", "resolution": "Input resolution",
    "input_width": "Input width (px)", "input_height": "Input height (px)",
    "runs": "Timed runs", "working_dimension": "Working dimension (px)",
    "execution_status": "Execution status", "quality_status": "Quality status",
    "input_left_size": "LEFT input size", "input_right_size": "RIGHT input size",
    "keypoints_a": "Keypoints in image A", "keypoints_b": "Keypoints in image B",
    "descriptors_a": "Descriptors in image A", "descriptors_b": "Descriptors in image B",
    "feature_budget_a": "Feature budget A", "feature_budget_b": "Feature budget B",
    "preprocess_sigma_px": "Gaussian sigma (px)", "ransac_threshold_px": "RANSAC threshold (px)",
    "blend_radius_px": "Blend radius (px)", "good_matches": "Good matches",
    "working_width_a": "Working width of image A (px)",
    "working_height_a": "Working height of image A (px)",
    "working_width_b": "Working width of image B (px)",
    "working_height_b": "Working height of image B (px)",
    "possible_descriptor_pairs": "Possible descriptor pairs",
    "scale_rejected_pairs": "Pairs rejected by scale difference",
    "descriptor_distance_evaluations": "Descriptor distance evaluations",
    "early_abandoned_pairs": "Early-abandoned pairs",
    "forward_ratio_pass": "Forward Lowe-ratio passes (A to B)",
    "reverse_ratio_pass": "Reverse Lowe-ratio passes (B to A)",
    "mutual_cross_check_pass": "Mutual cross-check passes",
    "duplicate_matches_rejected": "Duplicate matches rejected",
    "training_matches": "Training matches", "training_inliers": "Training inliers",
    "holdout_matches": "Held-out matches",
    "homography_valid_points": "Valid held-out Homography projections",
    "homography_consistent_points": "Homography-consistent held-out points",
    "homography_consistency_ratio": "Homography held-out consistency ratio",
    "homography_holdout_rmse_px": "Homography held-out RMSE (px)",
    "homography_holdout_median_px": "Homography held-out median error (px)",
    "homography_holdout_p90_px": "Homography held-out P90 error (px)",
    "homography_holdout_raw_p90_px": "Homography raw held-out P90 error (px)",
    "normalized_holdout_rmse": "Normalized Homography hold-out RMSE",
    "normalized_holdout_p90": "Normalized Homography hold-out P90",
    "valid_pixel_retention_ratio": "Valid-pixel retention ratio after crop",
    "valid_canvas_coverage_ratio": "Valid canvas coverage ratio",
    "valid_pixels_before_crop": "Valid pixels before crop",
    "valid_pixels_retained": "Valid pixels retained after crop",
    "panorama_output_width": "Panorama output width (px)",
    "panorama_output_height": "Panorama output height (px)",
    "panorama_output_size": "Panorama output size",
    "quality_warnings": "Quality warnings", "quality_failures": "Quality failures",
    "output_path": "Panorama path", "exit_code": "Exit code", "log_path": "Run log path",
    "resample_ms": "Resampling time (ms)", "preprocess_ms": "Preprocessing time (ms)",
    "keypoint_detection_ms": "Keypoint detection time (ms)",
    "descriptor_ms": "Descriptor time (ms)", "matching_ms": "Matching time (ms)",
    "match_split_ms": "Spatial validation split time (ms)",
    "homography_ransac_ms": "Homography estimation and validation time (ms)",
    "warp_blend_ms": "Projective warp and blending time (ms)",
    "quality_evaluation_ms": "Quality evaluation time (ms)",
    "unaccounted_ms": "Time outside individual stage timers (ms)",
    "end_to_end_ms": "End-to-end average time (ms)",
    "end_to_end_min_ms": "End-to-end minimum time (ms)",
    "input_images_h2d_ms": "Input images H2D time (ms)",
    "final_panorama_d2h_ms": "Final panorama D2H time (ms)",
    "cuda_measured_stage_span_sum_ms": "Measured CUDA stage-span sum (ms)",
    "error": "Execution error",
}
for scale_level in range(1, 6):
    CSV_HEADERS[f"keypoints_a_scale_{scale_level}"] = f"Keypoints in image A at scale level {scale_level}"
    CSV_HEADERS[f"keypoints_b_scale_{scale_level}"] = f"Keypoints in image B at scale level {scale_level}"


def extract_value(pattern: str, text: str, default: str = "") -> str:
    result = re.search(pattern, text, flags=re.MULTILINE)
    return result.group(1).strip() if result else default


def run_case(executable: Path, pair_dir: Path, level: str,
             results_dir: Path, runs: int, working_dimension: int,
             version: int) -> dict[str, str]:
    left_path = pair_dir / level / "left.jpg"
    right_path = pair_dir / level / "right.jpg"
    if not left_path.is_file() or not right_path.is_file():
        raise FileNotFoundError(f"Missing input image: {left_path} or {right_path}")

    case_dir = results_dir / f"V{version}" / pair_dir.name / level
    case_dir.mkdir(parents=True, exist_ok=True)
    panorama_path = case_dir / "panorama.jpg"
    log_path = case_dir / "run.log"
    command = [
        str(executable), str(left_path), str(right_path), str(panorama_path),
        "--version", str(version), "--runs", str(runs),
        "--working-dimension", str(working_dimension), "--validation-offset", "0",
        "--reference-image", "left",
    ]
    process = subprocess.run(command, text=True, stdout=subprocess.PIPE,
                             stderr=subprocess.STDOUT, check=False)
    log_path.write_text(process.stdout, encoding="utf-8")

    execution_status = extract_value(r"^EXECUTION_STATUS:\s*(PASS|FAIL)\s*$", process.stdout, "FAIL")
    quality_status = extract_value(r"^QUALITY_STATUS:\s*(PASS|WARNING|FAIL)\s*$", process.stdout, "NOT_REPORTED")
    input_width, input_height = INPUT_SIZES[level]
    row = {
        "version": f"V{version}",
        "pair": pair_dir.name,
        "pair_type": "challenging" if pair_dir.name == "challenging_pair" else "standard",
        "resolution": level, "input_width": str(input_width), "input_height": str(input_height),
        "runs": str(runs), "working_dimension": str(working_dimension),
        "execution_status": execution_status, "quality_status": quality_status,
        "input_left_size": extract_value(r"^INPUT_LEFT_SIZE:\s*(.+)$", process.stdout),
        "input_right_size": extract_value(r"^INPUT_RIGHT_SIZE:\s*(.+)$", process.stdout),
        "cuda_device_name": extract_value(r"^CUDA_DEVICE_NAME:\s*(.+)$", process.stdout),
        "cuda_compute_capability": extract_value(r"^CUDA_COMPUTE_CAPABILITY:\s*(.+)$", process.stdout),
        "cuda_runtime_version": extract_value(r"^CUDA_RUNTIME_VERSION:\s*(.+)$", process.stdout),
        "cuda_stream_topology": extract_value(r"^CUDA_STREAM_TOPOLOGY:\s*(.+)$", process.stdout),
        "working_width_a": extract_value(r"^WORKING_WIDTH_A:\s*(\d+)$", process.stdout),
        "working_height_a": extract_value(r"^WORKING_HEIGHT_A:\s*(\d+)$", process.stdout),
        "working_width_b": extract_value(r"^WORKING_WIDTH_B:\s*(\d+)$", process.stdout),
        "working_height_b": extract_value(r"^WORKING_HEIGHT_B:\s*(\d+)$", process.stdout),
        "possible_descriptor_pairs": extract_value(r"^POSSIBLE_DESCRIPTOR_PAIRS:\s*(\d+)$", process.stdout),
        "scale_rejected_pairs": extract_value(r"^SCALE_REJECTED_PAIRS:\s*(\d+)$", process.stdout),
        "descriptor_distance_evaluations": extract_value(r"^DESCRIPTOR_DISTANCE_EVALUATIONS:\s*(\d+)$", process.stdout),
        "early_abandoned_pairs": extract_value(r"^EARLY_ABANDONED_PAIRS:\s*(\d+)$", process.stdout),
        "forward_ratio_pass": extract_value(r"^FORWARD_RATIO_PASSES:\s*(\d+)$", process.stdout),
        "reverse_ratio_pass": extract_value(r"^REVERSE_RATIO_PASSES:\s*(\d+)$", process.stdout),
        "mutual_cross_check_pass": extract_value(r"^MUTUAL_CROSS_CHECK_PASSES:\s*(\d+)$", process.stdout),
        "duplicate_matches_rejected": extract_value(r"^DUPLICATE_MATCHES_REJECTED:\s*(\d+)$", process.stdout),
        "keypoints_a": extract_value(r"^KEYPOINTS_IMAGE_A:\s*(\d+)$", process.stdout),
        "keypoints_b": extract_value(r"^KEYPOINTS_IMAGE_B:\s*(\d+)$", process.stdout),
        "descriptors_a": extract_value(r"^DESCRIPTORS_IMAGE_A:\s*(\d+)$", process.stdout),
        "descriptors_b": extract_value(r"^DESCRIPTORS_IMAGE_B:\s*(\d+)$", process.stdout),
        "feature_budget_a": extract_value(r"^FEATURE_BUDGET_A:\s*(\d+)$", process.stdout),
        "feature_budget_b": extract_value(r"^FEATURE_BUDGET_B:\s*(\d+)$", process.stdout),
        "preprocess_sigma_px": extract_value(r"^GAUSSIAN_SIGMA_PX:\s*([0-9.eE+-]+)$", process.stdout),
        "ransac_threshold_px": extract_value(r"^RANSAC_THRESHOLD_PX:\s*([0-9.eE+-]+)$", process.stdout),
        "blend_radius_px": extract_value(r"^BLEND_RADIUS_PX:\s*(\d+)$", process.stdout),
        "good_matches": extract_value(r"^GOOD_MATCHES:\s*(\d+)$", process.stdout),
        "training_matches": extract_value(r"^TRAINING_MATCHES:\s*(\d+)$", process.stdout),
        "training_inliers": extract_value(r"^TRAINING_INLIERS:\s*(\d+)$", process.stdout),
        "holdout_matches": extract_value(r"^HOLDOUT_MATCHES:\s*(\d+)$", process.stdout),
        "homography_valid_points": extract_value(r"^HOMOGRAPHY_VALID_POINTS:\s*(\d+)$", process.stdout),
        "homography_consistent_points": extract_value(r"^HOMOGRAPHY_CONSISTENT_POINTS:\s*(\d+)$", process.stdout),
        "homography_consistency_ratio": extract_value(r"^HOMOGRAPHY_CONSISTENCY_RATIO:\s*([0-9.eE+-]+)$", process.stdout),
        "homography_holdout_rmse_px": extract_value(r"^HOMOGRAPHY_HOLDOUT_RMSE_PX:\s*([0-9.eE+-]+)$", process.stdout),
        "homography_holdout_median_px": extract_value(r"^HOMOGRAPHY_HOLDOUT_MEDIAN_PX:\s*([0-9.eE+-]+)$", process.stdout),
        "homography_holdout_p90_px": extract_value(r"^HOMOGRAPHY_HOLDOUT_P90_PX:\s*([0-9.eE+-]+)$", process.stdout),
        "homography_holdout_raw_p90_px": extract_value(r"^HOMOGRAPHY_HOLDOUT_RAW_P90_PX:\s*([0-9.eE+-]+)$", process.stdout),
        "normalized_holdout_rmse": extract_value(r"^NORMALIZED_HOLDOUT_RMSE:\s*([0-9.eE+-]+)$", process.stdout),
        "normalized_holdout_p90": extract_value(r"^NORMALIZED_HOLDOUT_P90:\s*([0-9.eE+-]+)$", process.stdout),
        "valid_pixel_retention_ratio": extract_value(r"^VALID_PIXEL_RETENTION_RATIO:\s*([0-9.eE+-]+)$", process.stdout),
        "valid_pixels_before_crop": extract_value(r"^VALID_PIXELS_BEFORE_CROP:\s*(\d+)$", process.stdout),
        "valid_pixels_retained": extract_value(r"^VALID_PIXELS_RETAINED:\s*(\d+)$", process.stdout),
        "panorama_output_width": extract_value(r"^PANORAMA_OUTPUT_WIDTH_PX:\s*(\d+)$", process.stdout),
        "panorama_output_height": extract_value(r"^PANORAMA_OUTPUT_HEIGHT_PX:\s*(\d+)$", process.stdout),
        "panorama_output_size": extract_value(r"^PANORAMA_OUTPUT_CANVAS_SIZE:\s*(.+)$", process.stdout),
        "quality_warnings": " | ".join(re.findall(r"^QUALITY_WARNING:\s*(.+)$", process.stdout, re.MULTILINE)),
        "quality_failures": " | ".join(re.findall(r"^QUALITY_FAILURE:\s*(.+)$", process.stdout, re.MULTILINE)),
        "output_path": str(panorama_path) if panorama_path.is_file() else "",
        "exit_code": str(process.returncode), "log_path": str(log_path),
    }
    width = int(row["panorama_output_width"] or 0)
    height = int(row["panorama_output_height"] or 0)
    retained = int(row["valid_pixels_retained"] or 0)
    row["valid_canvas_coverage_ratio"] = f"{retained / (width * height):.10f}" if width * height else ""

    for scale in range(1, 6):
        row[f"keypoints_a_scale_{scale}"] = extract_value(
            rf"^KEYPOINTS_IMAGE_A_SCALE_{scale}:\s*(\d+)$", process.stdout)
        row[f"keypoints_b_scale_{scale}"] = extract_value(
            rf"^KEYPOINTS_IMAGE_B_SCALE_{scale}:\s*(\d+)$", process.stdout)

    timing_fields = {
        "resample_ms": "RESAMPLE_TIME_MS", "preprocess_ms": "PREPROCESS_TIME_MS",
        "keypoint_detection_ms": "KEYPOINT_DETECTION_TIME_MS", "descriptor_ms": "DESCRIPTOR_TIME_MS",
        "matching_ms": "MATCHING_TIME_MS", "match_split_ms": "HOLDOUT_SPLIT_TIME_MS",
        "homography_ransac_ms": "HOMOGRAPHY_ESTIMATION_TIME_MS", "warp_blend_ms": "WARP_AND_BLEND_TIME_MS",
        "quality_evaluation_ms": "QUALITY_EVALUATION_TIME_MS", "unaccounted_ms": "UNACCOUNTED_TIME_MS",
        "end_to_end_ms": "END_TO_END_AVERAGE_MS", "end_to_end_min_ms": "END_TO_END_MINIMUM_MS",
        "input_images_h2d_ms": "INPUT_IMAGES_H2D_TIME_MS",
        "final_panorama_d2h_ms": "FINAL_PANORAMA_D2H_TIME_MS",
        "cuda_measured_stage_span_sum_ms": "CUDA_MEASURED_STAGE_SPAN_SUM_MS",
    }
    for column, key in timing_fields.items():
        row[column] = extract_value(rf"^{key}:\s*([0-9.eE+-]+)\s*$", process.stdout)

    if execution_status != "PASS" or not panorama_path.is_file():
        row["execution_status"] = "FAIL"
        row["error"] = extract_value(r"^PROGRAM_ERROR:\s*(.+)$", process.stdout,
                                      "The program did not create a panorama.")
    else:
        row["error"] = ""
    print(f"{pair_dir.name:18s} | {level:6s} | execution={row['execution_status']} | quality={quality_status}")
    return row


def main() -> int:
    parser = EnglishArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True, help="Prepared dataset directory.")
    parser.add_argument("--executable", type=Path, required=True, help="Path to the compiled panorama executable.")
    parser.add_argument("--results-dir", type=Path, required=True,
                        help="Directory for panoramas, run logs, and the summary CSV.")
    parser.add_argument("--version", type=int, choices=(0, 1), default=0,
                        help="Pipeline version: 0=CPU Sequential, 1=Basic CUDA.")
    parser.add_argument("--runs", type=int, default=5, help="Timed repetitions after one untimed warm-up run.")
    parser.add_argument("--scale-policy", choices=("resolution-aware", "fixed"), default="resolution-aware",
                        help="Use 1280/1920/3840 for Small/Medium/Large, or one fixed dimension.")
    parser.add_argument("--fixed-working-dimension", type=int, default=None,
                        help="Use only with --scale-policy fixed.")
    args = parser.parse_args()

    executable = args.executable.resolve()
    if not executable.is_file():
        raise SystemExit(f"Compiled executable not found: {executable}")
    if args.runs < 1:
        raise SystemExit("--runs must be at least 1.")
    if args.scale_policy == "fixed":
        if args.fixed_working_dimension is None or not 256 <= args.fixed_working_dimension <= 8192:
            raise SystemExit("The fixed scale policy requires --fixed-working-dimension in [256, 8192].")
    elif args.fixed_working_dimension is not None:
        raise SystemExit("Do not use --fixed-working-dimension with the resolution-aware policy.")
    if not args.dataset.is_dir():
        raise SystemExit(f"Dataset directory not found: {args.dataset}")

    pair_names = list(STANDARD_PAIRS)
    if not (args.dataset / "challenging_pair").is_dir():
        raise SystemExit("The prepared dataset must include challenging_pair. Run scripts/prepare_dataset.py first.")
    pair_names.append("challenging_pair")

    rows = []
    for pair_name in pair_names:
        pair_dir = args.dataset / pair_name
        if not pair_dir.is_dir():
            raise SystemExit(f"Required image pair is missing: {pair_dir}")
        for level in RESOLUTION_LEVELS:
            working_dimension = (WORKING_DIMENSION_BY_LEVEL[level] if args.scale_policy == "resolution-aware"
                                 else args.fixed_working_dimension)
            rows.append(run_case(executable, pair_dir, level, args.results_dir,
                                 args.runs, int(working_dimension), args.version))

    args.results_dir.mkdir(parents=True, exist_ok=True)
    summary_csv = args.results_dir / "benchmark_summary.csv"
    columns = list(rows[0].keys())
    with summary_csv.open("w", newline="", encoding="utf-8-sig") as file:
        headers = [CSV_HEADERS.get(column, column) for column in columns]
        writer = csv.DictWriter(file, fieldnames=headers)
        writer.writeheader()
        for row in rows:
            writer.writerow({CSV_HEADERS.get(column, column): value for column, value in row.items()})

    failures = sum(row["execution_status"] != "PASS" for row in rows)
    warnings = sum(row["quality_status"] == "WARNING" for row in rows)
    quality_failures = sum(row["quality_status"] == "FAIL" for row in rows)
    print(f"TOTAL_CASES_RUN: {len(rows)}")
    print(f"EXECUTION_FAILURES: {failures}")
    print(f"QUALITY_WARNINGS: {warnings}")
    print(f"QUALITY_FAILURES: {quality_failures}")
    print(f"SUMMARY_CSV_PATH: {summary_csv.resolve()}")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
