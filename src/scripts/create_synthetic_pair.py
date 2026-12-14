#!/usr/bin/env python3
"""Create an overlapping synthetic image pair and save its known Homography."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

from cli_parser import EnglishArgumentParser


def project_point(homography: np.ndarray, x: float, y: float) -> tuple[float, float]:
    """Project a 2D point using a 3x3 Homography matrix."""
    projected = homography @ np.array([x, y, 1.0], dtype=np.float64)
    if abs(projected[2]) < 1e-12:
        raise ValueError("The Homography maps the test point to infinity.")
    return float(projected[0] / projected[2]), float(projected[1] / projected[2])


def create_synthetic_pair(
    source_image_path: Path,
    output_dir: Path,
    requested_overlap: float = 0.55,
) -> dict:
    """Create two 4:3 crops from one source image and projectively warp the RIGHT crop."""
    with Image.open(source_image_path) as opened_image:
        source_image = ImageOps.exif_transpose(opened_image).convert("RGB")

    source_width, source_height = source_image.size
    if source_width < 900 or source_height < 600 or source_width <= source_height:
        raise ValueError("The source image must be landscape and at least 900x600 px.")
    if not 0.30 <= requested_overlap <= 0.70:
        raise ValueError("The requested overlap must be between 30% and 70%.")

    # Select the largest 4:3 crop width for which both overlapping crops fit in the source.
    # For crop width w and horizontal displacement dx = w * (1 - overlap):
    # dx + w <= W, or w * (2 - overlap) <= W.
    max_width_by_source = int(source_width / (2.0 - requested_overlap))
    max_width_by_height = int((4.0 / 3.0) * source_height)
    tile_width = min(max_width_by_source, max_width_by_height)
    tile_height = int(round(tile_width * 3.0 / 4.0))
    horizontal_offset = int(round(tile_width * (1.0 - requested_overlap)))

    # Correct a one-pixel overflow caused by integer rounding.
    while horizontal_offset + tile_width > source_width:
        tile_width -= 1
        tile_height = int(round(tile_width * 3.0 / 4.0))
        horizontal_offset = int(round(tile_width * (1.0 - requested_overlap)))

    if tile_width < 600 or tile_height < 450:
        raise ValueError("Cannot create two sufficiently large overlapping crops from the source image.")

    y0 = max(0, (source_height - tile_height) // 2)
    left_image = source_image.crop((0, y0, tile_width, y0 + tile_height))
    right_crop = source_image.crop(
        (horizontal_offset, y0, horizontal_offset + tile_width, y0 + tile_height)
    )

    # G maps coordinates in the original RIGHT crop to coordinates in the saved RIGHT image.
    g = np.array(
        [
            [0.9992, -0.0180, 24.0],
            [0.0180, 0.9972, -22.0],
            [1.2e-6, -0.8e-6, 1.0],
        ],
        dtype=np.float64,
    )
    g /= g[2, 2]
    g_inverse = np.linalg.inv(g)

    # T maps the original RIGHT crop coordinates to the corresponding LEFT crop coordinates.
    translation = np.array(
        [
            [1.0, 0.0, float(horizontal_offset)],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )

    # H_GT maps points in the saved RIGHT image to corresponding points in the saved LEFT image.
    ground_truth = translation @ g_inverse
    ground_truth /= ground_truth[2, 2]

    # Pillow expects the inverse mapping from destination pixels to source coordinates.
    inverse_coefficients = g_inverse.reshape(-1)
    right_image = right_crop.transform(
        (tile_width, tile_height),
        Image.Transform.PERSPECTIVE,
        data=tuple(float(value) for value in inverse_coefficients[:8]),
        resample=Image.Resampling.BICUBIC,
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    left_image.save(output_dir / "left.jpg", quality=98, subsampling=0)
    right_image.save(output_dir / "right.jpg", quality=98, subsampling=0)

    actual_overlap = 100.0 * (tile_width - horizontal_offset) / tile_width
    metadata = {
        "image_size_px": [tile_width, tile_height],
        "overlap_percent": round(actual_overlap, 2),
        "homography_direction": "RIGHT_TO_LEFT",
        "ground_truth_homography": [
            [round(float(value), 12) for value in row] for row in ground_truth
        ],
    }
    ground_truth_path = output_dir / "ground_truth.json"
    ground_truth_path.write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    print(f"Synthetic image pair created: {tile_width} x {tile_height} px.")
    print(f"Actual initial overlap: {metadata['overlap_percent']:.2f}%.")
    print(f"LEFT image: {output_dir / 'left.jpg'}")
    print(f"RIGHT image: {output_dir / 'right.jpg'}")
    print(f"Ground-truth Homography saved: {ground_truth_path}")
    print("Homography direction: RIGHT_TO_LEFT.")
    return metadata


def main() -> int:
    parser = EnglishArgumentParser(description=__doc__)
    parser.add_argument("--source-image", type=Path, required=True, help="Path to the landscape source image.")
    parser.add_argument(
        "--output-dir", type=Path, required=True,
        help="Directory in which LEFT, RIGHT, and ground_truth.json will be saved.",
    )
    parser.add_argument(
        "--overlap", type=float, default=0.55,
        help="Requested initial overlap ratio; default: 0.55.",
    )
    args = parser.parse_args()
    if not args.source_image.is_file():
        raise SystemExit(f"Source image not found: {args.source_image}")
    create_synthetic_pair(args.source_image, args.output_dir, args.overlap)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
