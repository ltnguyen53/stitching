#!/usr/bin/env python3
"""Center-crop input images to 16:9 and create the three required fixed resolutions."""

from __future__ import annotations

import re
from pathlib import Path

from PIL import Image, ImageOps

from cli_parser import EnglishArgumentParser

INPUT_SIZES = {
    "small": (1280, 720),
    "medium": (1920, 1080),
    "large": (3840, 2160),
}
STANDARD_PAIRS = ("pair_01", "pair_02", "pair_03")
CHALLENGING_PAIR_ALIASES = (
    "challenging_pair", "pair_challenging", "challenging", "challenge", "pair_04"
)
SUPPORTED_IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


def normalize_directory_name(name: str) -> str:
    """Normalize a directory name so pair01 and pair_01 are treated equivalently."""
    return re.sub(r"[^a-z0-9]+", "", name.lower())


def find_pair_directory(root_dir: Path, aliases: tuple[str, ...]) -> Path | None:
    directories = {
        normalize_directory_name(path.name): path
        for path in root_dir.iterdir()
        if path.is_dir()
    }
    for alias in aliases:
        normalized = normalize_directory_name(alias)
        if normalized in directories:
            return directories[normalized]
    return None


def find_image_file(pair_dir: Path, side: str) -> Path:
    candidates: list[Path] = []
    for path in pair_dir.iterdir():
        if not path.is_file() or path.suffix.lower() not in SUPPORTED_IMAGE_EXTENSIONS:
            continue
        normalized_stem = re.sub(r"[^a-z0-9]+", "_", path.stem.lower()).strip("_")
        if side in normalized_stem.split("_") or normalized_stem == side:
            candidates.append(path)

    if len(candidates) != 1:
        found = ", ".join(path.name for path in candidates) if candidates else "no matching file"
        raise FileNotFoundError(
            f"Directory {pair_dir} must contain exactly one {side} image; found: {found}. "
            "Name the files left.jpg and right.jpg."
        )
    return candidates[0]


def center_crop_to_16_9(image: Image.Image) -> Image.Image:
    """Center-crop an image to 16:9 without resizing the retained pixel region."""
    image = ImageOps.exif_transpose(image).convert("RGB")
    width, height = image.size
    target_ratio = 16.0 / 9.0

    if width / height > target_ratio:
        retained_width = round(height * target_ratio)
        x0 = (width - retained_width) // 2
        image = image.crop((x0, 0, x0 + retained_width, height))
    elif width / height < target_ratio:
        retained_height = round(width / target_ratio)
        y0 = (height - retained_height) // 2
        image = image.crop((0, y0, width, y0 + retained_height))
    return image


def prepare_one_pair(pair_name: str, source_pair_dir: Path, output_root: Path) -> int:
    left_source = find_image_file(source_pair_dir, "left")
    right_source = find_image_file(source_pair_dir, "right")
    image_count = 0

    for side, source_path in (("left", left_source), ("right", right_source)):
        with Image.open(source_path) as source_image:
            cropped_image = center_crop_to_16_9(source_image)
            for level, target_size in INPUT_SIZES.items():
                resized_image = cropped_image.resize(target_size, Image.Resampling.LANCZOS)
                output_path = output_root / pair_name / level / f"{side}.jpg"
                output_path.parent.mkdir(parents=True, exist_ok=True)
                resized_image.save(output_path, quality=95, subsampling=0, optimize=True)
                image_count += 1
    return image_count


def main() -> int:
    parser = EnglishArgumentParser(description=__doc__)
    parser.add_argument(
        "--input-dataset", type=Path, required=True,
        help="Directory containing three standard pairs and one challenging pair.",
    )
    parser.add_argument(
        "--output-dir", type=Path, required=True,
        help="Output directory for the 16:9 images at the three required resolutions.",
    )
    args = parser.parse_args()

    if not args.input_dataset.is_dir():
        raise SystemExit(f"Input dataset directory not found: {args.input_dataset}")

    total_images = 0
    for pair_name in STANDARD_PAIRS:
        alias_without_underscore = pair_name.replace("_", "")
        source_pair_dir = find_pair_directory(
            args.input_dataset, (pair_name, alias_without_underscore)
        )
        if source_pair_dir is None:
            raise SystemExit(
                f"Required standard image pair is missing: {pair_name} "
                f"(also accepts {alias_without_underscore})."
            )
        total_images += prepare_one_pair(pair_name, source_pair_dir, args.output_dir)
        print(f"Prepared {pair_name} from directory {source_pair_dir.name}.")

    challenging_dir = find_pair_directory(args.input_dataset, CHALLENGING_PAIR_ALIASES)
    if challenging_dir is None:
        raise SystemExit(
            "The challenging pair is missing. The Midterm PDF requires three standard pairs "
            "from three sites and one challenging pair. Accepted directory names: "
            "challenge, challenging_pair, pair_challenging, or pair04."
        )

    total_images += prepare_one_pair("challenging_pair", challenging_dir, args.output_dir)
    print(f"Prepared challenging_pair from directory {challenging_dir.name}.")
    print(f"TOTAL_PREPARED_IMAGES: {total_images}")
    print(f"RAW_DATASET_DIRECTORY: {args.input_dataset.resolve()}")
    print(f"PREPARED_DATASET_DIRECTORY: {args.output_dir.resolve()}")
    print("REQUIRED_INPUT_SIZES: Small 1280x720; Medium 1920x1080; Large 3840x2160.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
