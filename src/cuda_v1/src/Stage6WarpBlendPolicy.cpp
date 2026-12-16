#include "stitch_cuda/v1/stage6_warp_blend_policy.hpp"
#include "stitch/config.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <numeric>
#include <string>

namespace stitch_cuda::v1 {
namespace {

using Matrix3 = std::array<double, 9>;

Matrix3 multiply3x3(const Matrix3& a, const Matrix3& b) {
    Matrix3 c{};
    for (int row = 0; row < 3; ++row) {
        for (int k = 0; k < 3; ++k) {
            for (int col = 0; col < 3; ++col) {
                c[static_cast<std::size_t>(row) * 3 + col] +=
                    a[static_cast<std::size_t>(row) * 3 + k] *
                    b[static_cast<std::size_t>(k) * 3 + col];
            }
        }
    }
    return c;
}

bool invert3x3(const Matrix3& m, Matrix3& inverse) {
    const double a=m[0], b=m[1], c=m[2];
    const double d=m[3], e=m[4], f=m[5];
    const double g=m[6], h=m[7], i=m[8];
    const double determinant = a*(e*i-f*h)-b*(d*i-f*g)+c*(d*h-e*g);
    if (!std::isfinite(determinant) || std::abs(determinant) < 1.0e-12) {
        return false;
    }
    const double scale = 1.0 / determinant;
    inverse = {(e*i-f*h)*scale, (c*h-b*i)*scale, (b*f-c*e)*scale,
               (f*g-d*i)*scale, (a*i-c*g)*scale, (c*d-a*f)*scale,
               (d*h-e*g)*scale, (b*g-a*h)*scale, (a*e-b*d)*scale};
    return true;
}

bool projectPoint(const Matrix3& h, double x, double y,
                  double& projected_x, double& projected_y) {
    const double z = h[6]*x + h[7]*y + h[8];
    if (!std::isfinite(z) || std::abs(z) < 1.0e-12) return false;
    projected_x = (h[0]*x + h[1]*y + h[2]) / z;
    projected_y = (h[3]*x + h[4]*y + h[5]) / z;
    return std::isfinite(projected_x) && std::isfinite(projected_y);
}

} // namespace

bool computeStage6CanvasGeometryHostV1(
    int image_a_width, int image_a_height,
    int image_b_width, int image_b_height,
    const stitch::Mat3& b_to_a,
    Stage6CanvasGeometryHostV1& geometry,
    std::string* error_message) {
    geometry = {};
    const auto fail = [&](const char* message) {
        if (error_message) *error_message = message;
        return false;
    };
    if (image_a_width <= 0 || image_a_height <= 0 ||
        image_b_width <= 0 || image_b_height <= 0) {
        return fail("Stage 6 received an empty input image.");
    }

    const std::array<std::array<double, 2>, 4> corners_b{{
        {0.0, 0.0},
        {static_cast<double>(image_b_width - 1), 0.0},
        {static_cast<double>(image_b_width - 1),
         static_cast<double>(image_b_height - 1)},
        {0.0, static_cast<double>(image_b_height - 1)}}};

    double min_x = 0.0;
    double min_y = 0.0;
    double max_x = image_a_width - 1.0;
    double max_y = image_a_height - 1.0;
    const Matrix3 b_to_a_values = b_to_a.v;
    for (const auto& corner : corners_b) {
        double x = 0.0, y = 0.0;
        if (!projectPoint(b_to_a_values, corner[0], corner[1], x, y)) {
            return fail("The projective transform is invalid when computing panorama bounds.");
        }
        min_x = std::min(min_x, x);
        min_y = std::min(min_y, y);
        max_x = std::max(max_x, x);
        max_y = std::max(max_y, y);
    }

    constexpr int margin = stitch::Config::canvas_margin;
    const double canvas_width_double = std::ceil(max_x) - std::floor(min_x) + 1.0 + 2.0*margin;
    const double canvas_height_double = std::ceil(max_y) - std::floor(min_y) + 1.0 + 2.0*margin;
    if (!std::isfinite(canvas_width_double) || !std::isfinite(canvas_height_double) ||
        canvas_width_double <= 0.0 || canvas_height_double <= 0.0 ||
        canvas_width_double > stitch::Config::max_canvas_dimension ||
        canvas_height_double > stitch::Config::max_canvas_dimension) {
        return fail("The panorama canvas exceeds the permitted dimension limit.");
    }
    const int canvas_width = static_cast<int>(canvas_width_double);
    const int canvas_height = static_cast<int>(canvas_height_double);
    const std::uint64_t canvas_pixels =
        static_cast<std::uint64_t>(canvas_width) * static_cast<std::uint64_t>(canvas_height);
    if (canvas_pixels > stitch::Config::max_canvas_pixels) {
        return fail("The panorama canvas exceeds the permitted pixel limit.");
    }

    const double tx = -std::floor(min_x) + margin;
    const double ty = -std::floor(min_y) + margin;
    const Matrix3 a_to_canvas{1.0, 0.0, tx,
                              0.0, 1.0, ty,
                              0.0, 0.0, 1.0};
    const Matrix3 b_to_canvas = multiply3x3(a_to_canvas, b_to_a_values);
    Matrix3 canvas_to_a{}, canvas_to_b{};
    if (!invert3x3(a_to_canvas, canvas_to_a) ||
        !invert3x3(b_to_canvas, canvas_to_b)) {
        return fail("Cannot invert the transform from an input image to the output canvas.");
    }

    geometry.canvas_width = canvas_width;
    geometry.canvas_height = canvas_height;
    std::copy(canvas_to_a.begin(), canvas_to_a.end(), geometry.canvas_to_a);
    std::copy(canvas_to_b.begin(), canvas_to_b.end(), geometry.canvas_to_b);
    std::copy(a_to_canvas.begin(), a_to_canvas.end(), geometry.a_to_canvas);
    std::copy(b_to_canvas.begin(), b_to_canvas.end(), geometry.b_to_canvas);
    if (error_message) error_message->clear();
    return true;
}

float selectExposureGainHostV1(std::vector<float> valid_ratios) {
    if (valid_ratios.size() < 64) return 1.0f;
    const auto middle = valid_ratios.begin() +
                        static_cast<std::ptrdiff_t>(valid_ratios.size() / 2);
    std::nth_element(valid_ratios.begin(), middle, valid_ratios.end());
    return std::clamp(*middle, 0.97f, 1.03f);
}

std::vector<int> makeOverwriteSeamHostV1(
    const std::vector<int>& row_min, const std::vector<int>& row_max,
    int width, int height) {
    std::vector<int> seam(static_cast<std::size_t>(height), width / 2);
    for (int y = 0; y < height; ++y) {
        const int left = row_min[static_cast<std::size_t>(y)];
        const int right = row_max[static_cast<std::size_t>(y)];
        if (right >= left) seam[static_cast<std::size_t>(y)] = (left + right) / 2;
    }
    return seam;
}

std::vector<int> backtrackAndSmoothSeamHostV1(
    int width, int height, int min_x, int min_y,
    int roi_width, int roi_height,
    const std::vector<double>& final_cost,
    const std::vector<std::int8_t>& backpointers) {
    std::vector<int> seam(static_cast<std::size_t>(height), width / 2);
    if (roi_width <= 0 || roi_height <= 0 ||
        final_cost.size() != static_cast<std::size_t>(roi_width) ||
        backpointers.size() != static_cast<std::size_t>(roi_width) * roi_height ||
        min_y < 0 || min_y + roi_height > height ||
        min_x < 0 || min_x + roi_width > width) {
        return seam;
    }

    int end_rx = 0;
    for (int rx = 1; rx < roi_width; ++rx) {
        if (final_cost[static_cast<std::size_t>(rx)] <
            final_cost[static_cast<std::size_t>(end_rx)]) {
            end_rx = rx;
        }
    }
    if (!std::isfinite(final_cost[static_cast<std::size_t>(end_rx)])) return seam;

    int rx = end_rx;
    for (int ry = roi_height - 1; ry >= 0; --ry) {
        const int y = min_y + ry;
        seam[static_cast<std::size_t>(y)] = min_x + rx;
        if (ry > 0) {
            const std::int8_t dx = backpointers[
                static_cast<std::size_t>(ry) * roi_width + rx];
            rx = std::clamp(rx + static_cast<int>(dx), 0, roi_width - 1);
        }
    }

    const int max_y = min_y + roi_height - 1;
    for (int y = 0; y < min_y; ++y) seam[static_cast<std::size_t>(y)] = seam[static_cast<std::size_t>(min_y)];
    for (int y = max_y + 1; y < height; ++y) seam[static_cast<std::size_t>(y)] = seam[static_cast<std::size_t>(max_y)];

    std::vector<int> smoothed = seam;
    for (int y = min_y + 2; y <= max_y - 2; ++y) {
        std::array<int, 5> values{};
        for (int k = -2; k <= 2; ++k) {
            values[static_cast<std::size_t>(k + 2)] = seam[static_cast<std::size_t>(y + k)];
        }
        std::sort(values.begin(), values.end());
        smoothed[static_cast<std::size_t>(y)] = values[2];
    }
    return smoothed;
}

stitch::Rect validContentBoundsHostV1(
    const std::vector<std::uint8_t>& valid_union,
    int width, int height, std::size_t* valid_pixel_count) {
    int min_x = width;
    int min_y = height;
    int max_x = -1;
    int max_y = -1;
    std::size_t count = 0;
    for (int y = 0; y < height; ++y) {
        const std::size_t row = static_cast<std::size_t>(y) * width;
        for (int x = 0; x < width; ++x) {
            if (valid_union[row + static_cast<std::size_t>(x)] == 0) continue;
            ++count;
            min_x = std::min(min_x, x);
            min_y = std::min(min_y, y);
            max_x = std::max(max_x, x);
            max_y = std::max(max_y, y);
        }
    }
    if (valid_pixel_count) *valid_pixel_count = count;
    if (max_x < min_x || max_y < min_y) return {0, 0, width, height};
    return {min_x, min_y, max_x - min_x + 1, max_y - min_y + 1};
}

int stage6PyramidLevelLimitHostV1(int patch_width, int patch_height,
                                  int max_pyramid_levels) {
    int levels = std::clamp(max_pyramid_levels, 3, 6);
    while (levels > 2 && (std::min(patch_width, patch_height) >> levels) < 12) {
        --levels;
    }
    return levels;
}

} // namespace stitch_cuda::v1
