#include "stitch_cuda/v1/stage6_warp_blend_policy.hpp"

#include <cmath>
#include <cstdint>
#include <iostream>
#include <limits>
#include <string>
#include <vector>

namespace {

bool require(bool condition, const char* message) {
    if (!condition) std::cerr << "FAIL: " << message << '\n';
    return condition;
}

bool testIdentityCanvasGeometry() {
    stitch::Mat3 identity;
    stitch_cuda::v1::Stage6CanvasGeometryHostV1 geometry;
    std::string error;
    if (!require(stitch_cuda::v1::computeStage6CanvasGeometryHostV1(
            640, 480, 640, 480, identity, geometry, &error),
            "identity homography should produce valid canvas geometry")) return false;
    if (!require(geometry.canvas_width == 644 && geometry.canvas_height == 484,
                 "V0 canvas must include the two-pixel margin on every side")) return false;
    if (!require(std::abs(geometry.canvas_to_a[2] + 2.0) < 1e-12 &&
                 std::abs(geometry.canvas_to_a[5] + 2.0) < 1e-12,
                 "canvas-to-A transform should translate by -2 pixels")) return false;
    if (!require(std::abs(geometry.canvas_to_b[2] + 2.0) < 1e-12 &&
                 std::abs(geometry.canvas_to_b[5] + 2.0) < 1e-12,
                 "canvas-to-B transform should match for identical images")) return false;
    return true;
}

bool testInvalidCanvasGeometry() {
    stitch::Mat3 singular;
    singular.v = {0,0,0, 0,0,0, 0,0,0};
    stitch_cuda::v1::Stage6CanvasGeometryHostV1 geometry;
    std::string error;
    const bool ok = stitch_cuda::v1::computeStage6CanvasGeometryHostV1(
        64, 48, 64, 48, singular, geometry, &error);
    return require(!ok && !error.empty(),
                   "singular projective matrix must be rejected with an explanation");
}

bool testExposureMedianPolicy() {
    if (!require(stitch_cuda::v1::selectExposureGainHostV1(
            std::vector<float>(63, 1.20f)) == 1.0f,
            "fewer than 64 exposure ratios must return unity gain")) return false;
    if (!require(std::abs(stitch_cuda::v1::selectExposureGainHostV1(
            std::vector<float>(64, 1.20f)) - 1.03f) < 1e-6f,
            "median gain must be clamped to 1.03")) return false;
    if (!require(std::abs(stitch_cuda::v1::selectExposureGainHostV1(
            std::vector<float>(64, 0.80f)) - 0.97f) < 1e-6f,
            "median gain must be clamped to 0.97")) return false;
    std::vector<float> ratios(65, 1.0f);
    ratios[0] = 0.9f;
    ratios[64] = 1.1f;
    return require(std::abs(stitch_cuda::v1::selectExposureGainHostV1(ratios) - 1.0f) < 1e-6f,
                   "odd-sized exposure sample set must select its middle element");
}

bool testOverwriteSeamPolicy() {
    const std::vector<int> row_min{3, 2, 7, 9};
    const std::vector<int> row_max{8, 5, 6, 12};
    const auto seam = stitch_cuda::v1::makeOverwriteSeamHostV1(row_min, row_max, 20, 4);
    return require(seam == std::vector<int>({5, 3, 10, 10}),
                   "overwrite seam must use midpoint only for rows with overlap");
}

bool testBacktrackAndMedianSmoothing() {
    constexpr int width = 11;
    constexpr int height = 9;
    constexpr int min_x = 2;
    constexpr int min_y = 1;
    constexpr int roi_width = 5;
    constexpr int roi_height = 7;
    const double inf = std::numeric_limits<double>::infinity();
    std::vector<double> final_cost(roi_width, inf);
    final_cost[2] = 0.0;
    std::vector<std::int8_t> back(
        static_cast<std::size_t>(roi_width) * roi_height, 0);
    // The predecessor offsets describe a short path which moves right and then
    // returns; five-row median smoothing should remove the isolated excursion.
    back[static_cast<std::size_t>(4) * roi_width + 2] = 1;
    back[static_cast<std::size_t>(3) * roi_width + 3] = 1;
    back[static_cast<std::size_t>(2) * roi_width + 4] = -1;
    back[static_cast<std::size_t>(1) * roi_width + 3] = -1;
    const auto seam = stitch_cuda::v1::backtrackAndSmoothSeamHostV1(
        width, height, min_x, min_y, roi_width, roi_height, final_cost, back);
    if (!require(seam.size() == height, "backtracking must return one x coordinate per canvas row")) return false;
    if (!require(seam.front() == seam[1] && seam.back() == seam[height - 2],
                 "seam endpoints outside the overlap ROI must be extended")) return false;
    for (int x : seam) {
        if (!require(x >= min_x && x < min_x + roi_width,
                     "backtracked seam must remain inside the DP ROI")) return false;
    }

    std::vector<double> no_path(roi_width, inf);
    const auto fallback = stitch_cuda::v1::backtrackAndSmoothSeamHostV1(
        width, height, min_x, min_y, roi_width, roi_height, no_path, back);
    return require(fallback == std::vector<int>(height, width / 2),
                   "unreachable DP endpoint must fall back to the canvas midpoint");
}

bool testCropBoundsAndPyramidPolicy() {
    const std::vector<std::uint8_t> mask{
        0,0,0,0,0,
        0,1,1,0,0,
        0,1,1,1,0,
        0,0,0,0,0};
    std::size_t count = 0;
    const stitch::Rect bounds = stitch_cuda::v1::validContentBoundsHostV1(
        mask, 5, 4, &count);
    if (!require(bounds.x == 1 && bounds.y == 1 && bounds.width == 3 && bounds.height == 2,
                 "crop bounds must be the smallest rectangle containing valid pixels")) return false;
    if (!require(count == 5, "crop helper must count valid pixels")) return false;
    const stitch::Rect empty_bounds = stitch_cuda::v1::validContentBoundsHostV1(
        std::vector<std::uint8_t>(20, 0), 5, 4, &count);
    if (!require(empty_bounds.x == 0 && empty_bounds.y == 0 &&
                 empty_bounds.width == 5 && empty_bounds.height == 4 && count == 0,
                 "empty validity mask must retain the full canvas")) return false;
    if (!require(stitch_cuda::v1::stage6PyramidLevelLimitHostV1(512, 512, 5) == 5,
                 "large patches should retain the configured pyramid depth")) return false;
    return require(stitch_cuda::v1::stage6PyramidLevelLimitHostV1(24, 24, 6) == 2,
                   "small patches should reduce pyramid depth by the V0 rule");
}

} // namespace

int main() {
    bool ok = true;
    ok = testIdentityCanvasGeometry() && ok;
    ok = testInvalidCanvasGeometry() && ok;
    ok = testExposureMedianPolicy() && ok;
    ok = testOverwriteSeamPolicy() && ok;
    ok = testBacktrackAndMedianSmoothing() && ok;
    ok = testCropBoundsAndPyramidPolicy() && ok;
    if (!ok) return 1;
    std::cout << "Stage 6 host policy tests passed.\n";
    return 0;
}
