#!/usr/bin/env python3
"""Run the CPU baseline on a synthetic pair and measure reprojection error against its ground-truth Homography."""

from __future__ import annotations

import json
import re
import subprocess
from pathlib import Path

import numpy as np

from cli_parser import EnglishArgumentParser

ESTIMATED_MATRIX_KEY = "ESTIMATED_HOMOGRAPHY_RIGHT_TO_LEFT"


def read_estimated_homography(log_text: str) -> np.ndarray:
    match = re.search(rf"^{ESTIMATED_MATRIX_KEY}:\s*(.+)$", log_text, flags=re.MULTILINE)
    if match is None:
        raise RuntimeError("The executable did not print the estimated RIGHT-to-LEFT Homography matrix.")
    coefficients = [float(value.strip()) for value in match.group(1).split(",")]
    if len(coefficients) != 9:
        raise RuntimeError(f"Expected 9 Homography coefficients, received {len(coefficients)}.")
    homography = np.asarray(coefficients, dtype=np.float64).reshape(3, 3)
    if not np.isfinite(homography).all():
        raise RuntimeError("The estimated Homography contains non-finite coefficients.")
    return homography


def project_points(homography: np.ndarray, points: np.ndarray) -> np.ndarray:
    homogeneous = np.column_stack((points, np.ones(len(points), dtype=np.float64)))
    projected = (homography @ homogeneous.T).T
    denominator = projected[:, 2]
    if np.any(np.abs(denominator) < 1e-12):
        raise RuntimeError("The Homography maps at least one test point to infinity.")
    return projected[:, :2] / denominator[:, None]


def generate_independent_test_points(
    ground_truth: np.ndarray,
    width: int,
    height: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate a grid in RIGHT and retain points whose projections lie inside LEFT."""
    x_values = np.linspace(0.05 * (width - 1), 0.95 * (width - 1), 11)
    y_values = np.linspace(0.05 * (height - 1), 0.95 * (height - 1), 11)
    right_points = np.asarray(
        [[x, y] for y in y_values for x in x_values], dtype=np.float64
    )
    left_points = project_points(ground_truth, right_points)
    valid = (
        (left_points[:, 0] >= 0) & (left_points[:, 0] < width)
        & (left_points[:, 1] >= 0) & (left_points[:, 1] < height)
    )
    right_points = right_points[valid]
    left_points = left_points[valid]
    if len(right_points) < 12:
        raise RuntimeError(
            f"Generated only {len(right_points)} valid test points; at least 12 are required."
        )
    return right_points, left_points


def main() -> int:
    parser = EnglishArgumentParser(description=__doc__)
    parser.add_argument("--executable", type=Path, required=True, help="Path to the compiled panorama executable.")
    parser.add_argument(
        "--synthetic-dir", type=Path, required=True,
        help="Directory containing LEFT, RIGHT, and ground_truth.json.",
    )
    parser.add_argument(
        "--results-dir", type=Path, required=True,
        help="Directory for the panorama, run log, and validation report.",
    )
    parser.add_argument("--runs", type=int, default=1, help="Number of timed runs; default: 1.")
    args = parser.parse_args()

    left_path = args.synthetic_dir / "left.jpg"
    right_path = args.synthetic_dir / "right.jpg"
    ground_truth_path = args.synthetic_dir / "ground_truth.json"
    for required_path in (args.executable, left_path, right_path, ground_truth_path):
        if not required_path.is_file():
            raise SystemExit(f"Required file not found: {required_path}")

    metadata = json.loads(ground_truth_path.read_text(encoding="utf-8"))
    if metadata.get("homography_direction") != "RIGHT_TO_LEFT":
        raise RuntimeError("The ground-truth matrix must use the RIGHT_TO_LEFT direction.")
    width, height = map(int, metadata["image_size_px"])
    ground_truth = np.asarray(metadata["ground_truth_homography"], dtype=np.float64)
    if ground_truth.shape != (3, 3) or not np.isfinite(ground_truth).all():
        raise RuntimeError("The ground-truth Homography must be a finite 3x3 matrix.")

    right_test_points, left_ground_truth_points = generate_independent_test_points(
        ground_truth, width, height
    )
    working_dimension = max(width, height)
    args.results_dir.mkdir(parents=True, exist_ok=True)
    panorama_path = args.results_dir / "synthetic_panorama.jpg"
    log_path = args.results_dir / "synthetic_run.log"
    command = [
        str(args.executable), str(left_path), str(right_path), str(panorama_path),
        "--version", "0", "--runs", str(args.runs),
        "--working-dimension", str(working_dimension), "--validation-offset", "0",
        "--reference-image", "left",
    ]
    process = subprocess.run(
        command, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, check=False
    )
    log_path.write_text(process.stdout, encoding="utf-8")
    if process.returncode != 0 or not panorama_path.is_file():
        raise RuntimeError(
            "The stitching pipeline did not complete on the synthetic pair. See log: " + str(log_path)
        )

    estimated = read_estimated_homography(process.stdout)
    left_estimated_points = project_points(estimated, right_test_points)
    errors = np.linalg.norm(left_estimated_points - left_ground_truth_points, axis=1)
    metrics = {
        "test_point_count": int(len(errors)),
        "mean_reprojection_error_px": float(np.mean(errors)),
        "median_reprojection_error_px": float(np.median(errors)),
        "reprojection_rmse_px": float(np.sqrt(np.mean(errors ** 2))),
        "reprojection_p90_px": float(np.percentile(errors, 90)),
        "maximum_reprojection_error_px": float(np.max(errors)),
    }
    report = {
        "homography_direction": "RIGHT_TO_LEFT",
        "ground_truth_homography": ground_truth.tolist(),
        "estimated_homography": estimated.tolist(),
        "reprojection_error_metrics": metrics,
    }
    report_path = args.results_dir / "homography_validation.json"
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    print("SYNTHETIC_VALIDATION_STATUS: PASS")
    print(f"SYNTHETIC_IMAGE_SIZE: {width} x {height} px")
    print(f"INITIAL_OVERLAP_PERCENT: {metadata['overlap_percent']:.2f}%")
    print(f"INDEPENDENT_TEST_POINT_COUNT: {metrics['test_point_count']}")
    print(f"MEAN_REPROJECTION_ERROR_PX: {metrics['mean_reprojection_error_px']:.6f}")
    print(f"MEDIAN_REPROJECTION_ERROR_PX: {metrics['median_reprojection_error_px']:.6f}")
    print(f"REPROJECTION_RMSE_PX: {metrics['reprojection_rmse_px']:.6f}")
    print(f"REPROJECTION_P90_PX: {metrics['reprojection_p90_px']:.6f}")
    print(f"MAXIMUM_REPROJECTION_ERROR_PX: {metrics['maximum_reprojection_error_px']:.6f}")
    print(f"VALIDATION_REPORT: {report_path}")
    print(f"RUN_LOG: {log_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
