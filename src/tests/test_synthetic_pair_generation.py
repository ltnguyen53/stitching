#!/usr/bin/env python3
# Purpose: Verify crop dimensions and the actual overlap ratio of the generated synthetic pair.

from __future__ import annotations

import importlib.util
import json
import sys
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = PROJECT_ROOT / "scripts"
sys.path.insert(0, str(SCRIPTS_DIR))
SCRIPT_PATH = SCRIPTS_DIR / "create_synthetic_pair.py"
MODULE_SPEC = importlib.util.spec_from_file_location("create_synthetic_pair", SCRIPT_PATH)
MODULE = importlib.util.module_from_spec(MODULE_SPEC)
assert MODULE_SPEC is not None and MODULE_SPEC.loader is not None
MODULE_SPEC.loader.exec_module(MODULE)


def main() -> int:
    rng = np.random.default_rng(20261112)
    source_array = rng.integers(0, 256, size=(1080, 1920, 3), dtype=np.uint8)

    with tempfile.TemporaryDirectory(prefix="synthetic_pair_test_") as temporary_dir:
        work_dir = Path(temporary_dir)
        source_path = work_dir / "source_image.jpg"
        output_dir = work_dir / "synthetic_dataset"
        Image.fromarray(source_array, mode="RGB").save(source_path, quality=98)

        MODULE.create_synthetic_pair(source_path, output_dir, 0.55)
        metadata = json.loads((output_dir / "ground_truth.json").read_text(encoding="utf-8"))

        width, height = metadata["image_size_px"]
        actual_overlap = metadata["overlap_percent"]
        assert width > 0 and height > 0
        assert abs((width / height) - (4.0 / 3.0)) < 0.002
        assert abs(actual_overlap - 55.0) <= 0.1, (
            f"Actual overlap differs from the requested value: {actual_overlap}%"
        )
        assert metadata["homography_direction"] == "RIGHT_TO_LEFT"
        assert np.asarray(metadata["ground_truth_homography"]).shape == (3, 3)
        assert (output_dir / "left.jpg").is_file()
        assert (output_dir / "right.jpg").is_file()

    print("Synthetic pair generation test: PASS (crop size and overlap are valid).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
