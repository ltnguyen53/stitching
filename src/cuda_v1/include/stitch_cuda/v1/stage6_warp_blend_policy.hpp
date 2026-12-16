// CPU-side deterministic helpers for Stage 6 CUDA orchestration.
// This header deliberately has no CUDA runtime dependency so geometry,
// exposure selection, seam backtracking and crop rules can be regression-tested
// in the ordinary CPU-only build.
#pragma once

#include "stitch/types.hpp"

#include <cstddef>
#include <string>
#include <cstdint>
#include <vector>

namespace stitch_cuda::v1 {

struct Stage6CanvasGeometryHostV1 {
    int canvas_width = 0;
    int canvas_height = 0;
    double canvas_to_a[9]{};
    double canvas_to_b[9]{};
    double a_to_canvas[9]{};
    double b_to_canvas[9]{};
};

// Reproduces V0's projected-corner bounds, two-pixel canvas margin and inverse
// transforms. Returns false and writes an explanatory message for invalid H or
// a canvas that violates V0's safety limits.
bool computeStage6CanvasGeometryHostV1(
    int image_a_width,
    int image_a_height,
    int image_b_width,
    int image_b_height,
    const stitch::Mat3& b_to_a,
    Stage6CanvasGeometryHostV1& geometry,
    std::string* error_message = nullptr);

// V0 uses nth_element at index floor(N/2), then clamps the selected ratio to
// [0.97, 1.03]. Fewer than 64 usable samples means no exposure correction.
float selectExposureGainHostV1(std::vector<float> valid_ratios);

// V0's non-DP ablation seam: midpoint of the valid overlap bounds per row.
std::vector<int> makeOverwriteSeamHostV1(
    const std::vector<int>& row_min,
    const std::vector<int>& row_max,
    int width,
    int height);

// Reconstructs the seam from the final DP costs and int8 predecessor offsets,
// then applies V0's five-row median smoothing and extends the endpoint values
// above/below the overlap ROI.
std::vector<int> backtrackAndSmoothSeamHostV1(
    int width,
    int height,
    int min_x,
    int min_y,
    int roi_width,
    int roi_height,
    const std::vector<double>& final_cost,
    const std::vector<std::int8_t>& backpointers);

// Smallest axis-aligned rectangle containing all nonzero validity-mask pixels.
// An empty mask returns the complete canvas, matching V0.
stitch::Rect validContentBoundsHostV1(
    const std::vector<std::uint8_t>& valid_union,
    int width,
    int height,
    std::size_t* valid_pixel_count = nullptr);

// V0's runtime pyramid-depth policy, including the later small-patch reduction.
int stage6PyramidLevelLimitHostV1(int patch_width, int patch_height,
                                  int max_pyramid_levels);

} // namespace stitch_cuda::v1
