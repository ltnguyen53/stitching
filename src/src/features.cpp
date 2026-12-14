// Feature stage overview:
// 1) A five-level pyramid samples the image at scale factors 1, sqrt(2), ... .
// 2) Harris scores are computed from locally summed image-gradient products.
// 3) Thresholding + non-maximum suppression retain spatially distinct corner candidates.
// 4) A quadratic fit around each response peak estimates a sub-pixel offset.
// 5) Per-cell and per-scale quotas prevent all features clustering in one textured region.
// 6) A dominant gradient orientation makes the 128-value descriptor rotation-normalized.
// This is Harris detection plus a SIFT-style descriptor; it is not the DoG SIFT detector.

#include "stitch/features.hpp"
#include "stitch/config.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <limits>
#include <vector>


// MODULE OVERVIEW: Feature extraction module: builds a multi-scale Harris keypoint set, assigns local orientation, and computes normalized 128-D gradient descriptors. Detection and description are separate stages so each can be tested independently.
namespace stitch {
namespace {

constexpr float kPi = 3.14159265358979323846f;
constexpr float kTwoPi = 2.0f * kPi;

struct Candidate {
    int x = 0;
    int y = 0;
    float response = 0.0f;
    float offset_x = 0.0f;
    float offset_y = 0.0f;
};

// Builds a summed-area table so rectangular window statistics can be queried in constant time.
std::vector<double> makeIntegral(const std::vector<float>& values, int width, int height) {
    const int stride = width + 1;
    std::vector<double> integral(static_cast<std::size_t>(width + 1) * (height + 1), 0.0);
    for (int y = 1; y <= height; ++y) {
        double row_sum = 0.0;
        for (int x = 1; x <= width; ++x) {
            row_sum += values[static_cast<std::size_t>(y - 1) * width + (x - 1)];
            integral[static_cast<std::size_t>(y) * stride + x] =
                integral[static_cast<std::size_t>(y - 1) * stride + x] + row_sum;
        }
    }
    return integral;
}

double boxSum(const std::vector<double>& integral, int width,
              int x0, int y0, int x1, int y1) {
    const int stride = width + 1;
    return integral[static_cast<std::size_t>(y1) * stride + x1]
         - integral[static_cast<std::size_t>(y0) * stride + x1]
         - integral[static_cast<std::size_t>(y1) * stride + x0]
         + integral[static_cast<std::size_t>(y0) * stride + x0];
}

// Bilinearly samples a grayscale image; out-of-image coordinates are handled by the caller.
float sampleBilinear(const GrayImage& image, float x, float y) {
    if (x < 0.0f || y < 0.0f || x > image.width - 1.0f || y > image.height - 1.0f)
        return 0.0f;
    const int x0 = static_cast<int>(std::floor(x));
    const int y0 = static_cast<int>(std::floor(y));
    const int x1 = std::min(x0 + 1, image.width - 1);
    const int y1 = std::min(y0 + 1, image.height - 1);
    const float dx = x - x0;
    const float dy = y - y0;
    return (1.0f - dy) * ((1.0f - dx) * image.at(x0, y0) + dx * image.at(x1, y0))
         + dy * ((1.0f - dx) * image.at(x0, y1) + dx * image.at(x1, y1));
}

// Estimates the horizontal image derivative at a possibly subpixel location.
float gradXAt(const GrayImage& image, float x, float y, float step) {
    return (sampleBilinear(image, x + step, y) - sampleBilinear(image, x - step, y)) / (2.0f * step);
}
// Estimates the vertical image derivative at a possibly subpixel location.
float gradYAt(const GrayImage& image, float x, float y, float step) {
    return (sampleBilinear(image, x, y + step) - sampleBilinear(image, x, y - step)) / (2.0f * step);
}

// Builds the next scale-space image using the configured sqrt(2) scale step.
GrayImage downsampleSqrt2(const GrayImage& input) {
    static constexpr float kernel[5] = {1.0f / 16.0f, 4.0f / 16.0f,
                                        6.0f / 16.0f, 4.0f / 16.0f, 1.0f / 16.0f};
    GrayImage horizontal{input.width, input.height,
                         std::vector<float>(input.pixels.size(), 0.0f)};
    GrayImage blurred{input.width, input.height,
                      std::vector<float>(input.pixels.size(), 0.0f)};
    for (int y = 0; y < input.height; ++y) {
        for (int x = 0; x < input.width; ++x) {
            float sum = 0.0f;
            for (int k = -2; k <= 2; ++k) {
                const int xx = std::clamp(x + k, 0, input.width - 1);
                sum += kernel[k + 2] * input.at(xx, y);
            }
            horizontal.at(x, y) = sum;
        }
    }
    for (int y = 0; y < input.height; ++y) {
        for (int x = 0; x < input.width; ++x) {
            float sum = 0.0f;
            for (int k = -2; k <= 2; ++k) {
                const int yy = std::clamp(y + k, 0, input.height - 1);
                sum += kernel[k + 2] * horizontal.at(x, yy);
            }
            blurred.at(x, y) = sum;
        }
    }

    const float step = Config::scale_space_step;
    GrayImage output;
    output.width = std::max(1, static_cast<int>(std::lround(input.width / step)));
    output.height = std::max(1, static_cast<int>(std::lround(input.height / step)));
    output.pixels.resize(static_cast<std::size_t>(output.width) * output.height);
    for (int y = 0; y < output.height; ++y) {
        for (int x = 0; x < output.width; ++x) {
            const float sx = (x + 0.5f) * step - 0.5f;
            const float sy = (y + 0.5f) * step - 0.5f;
            output.at(x, y) = sampleBilinear(blurred, sx, sy);
        }
    }
    return output;
}

std::array<float, 2> refineHarrisPeak(const std::vector<float>& response,
                                             int width, int height, int x, int y) {
    if (x <= 0 || y <= 0 || x >= width - 1 || y >= height - 1) return {0.0f, 0.0f};
    const auto at = [&](int px, int py) -> double {
        return response[static_cast<std::size_t>(py) * width + px];
    };
    const double center = at(x, y);
    const double gx = 0.5 * (at(x + 1, y) - at(x - 1, y));
    const double gy = 0.5 * (at(x, y + 1) - at(x, y - 1));
    const double hxx = at(x + 1, y) - 2.0 * center + at(x - 1, y);
    const double hyy = at(x, y + 1) - 2.0 * center + at(x, y - 1);
    const double hxy = 0.25 * (at(x + 1, y + 1) - at(x + 1, y - 1)
                             - at(x - 1, y + 1) + at(x - 1, y - 1));
    const double determinant = hxx * hyy - hxy * hxy;
    if (!std::isfinite(determinant) || std::abs(determinant) < 1e-18) return {0.0f, 0.0f};
    const double dx = -(hyy * gx - hxy * gy) / determinant;
    const double dy = -(-hxy * gx + hxx * gy) / determinant;
    if (!std::isfinite(dx) || !std::isfinite(dy) || std::abs(dx) > 0.5 || std::abs(dy) > 0.5)
        return {0.0f, 0.0f};
    return {static_cast<float>(dx), static_cast<float>(dy)};
}

// Computes Harris response at one pyramid level, then applies thresholding, NMS, and subpixel refinement.
// Detect Harris corners at one pyramid level. Compute image gradients, sum the local
// second-moment matrix, evaluate det(M) - k*trace(M)^2, threshold the response, and
// suppress neighbouring peaks. A quadratic fit refines the peak to sub-pixel precision;
// per-cell quotas then keep the result spatially distributed.
std::vector<Keypoint> detectHarrisAtLevel(const GrayImage& gray, int octave,
                                           float scale, int feature_quota,
                                           int max_features_per_cell) {
    const int w = gray.width;
    const int h = gray.height;
    const int border = Config::scale_space_border;
    if (w < 2 * border + 5 || h < 2 * border + 5 || feature_quota <= 0) return {};

    const std::size_t count = static_cast<std::size_t>(w) * h;
    std::vector<float> ix2(count, 0.0f), iy2(count, 0.0f), ixy(count, 0.0f);
    for (int y = 1; y < h - 1; ++y) {
        for (int x = 1; x < w - 1; ++x) {
            const float a = gray.at(x - 1, y - 1), b = gray.at(x, y - 1), c = gray.at(x + 1, y - 1);
            const float d = gray.at(x - 1, y), f = gray.at(x + 1, y);
            const float g = gray.at(x - 1, y + 1), hh = gray.at(x, y + 1), i = gray.at(x + 1, y + 1);
            const float gx = (-a + c - 2.0f * d + 2.0f * f - g + i) * 0.125f;
            const float gy = (-a - 2.0f * b - c + g + 2.0f * hh + i) * 0.125f;
            const std::size_t index = static_cast<std::size_t>(y) * w + x;
            ix2[index] = gx * gx;
            iy2[index] = gy * gy;
            ixy[index] = gx * gy;
        }
    }

    const auto int_xx = makeIntegral(ix2, w, h);
    const auto int_yy = makeIntegral(iy2, w, h);
    const auto int_xy = makeIntegral(ixy, w, h);
    std::vector<float> response(count, 0.0f);
    float max_response = 0.0f;
    constexpr int radius = Config::harris_window_radius;
    for (int y = border; y < h - border; ++y) {
        for (int x = border; x < w - border; ++x) {
            const double xx = boxSum(int_xx, w, x - radius, y - radius,
                                     x + radius + 1, y + radius + 1);
            const double yy = boxSum(int_yy, w, x - radius, y - radius,
                                     x + radius + 1, y + radius + 1);
            const double xy = boxSum(int_xy, w, x - radius, y - radius,
                                     x + radius + 1, y + radius + 1);
            // Harris corner response: R = det(M) - k * trace(M)^2, where
            // M = [[sum(Ix^2), sum(IxIy)], [sum(IxIy), sum(Iy^2)]].
            // Corners have strong gradients in two independent directions; edges do not.
            const double trace = xx + yy;
            const float score = static_cast<float>(xx * yy - xy * xy - Config::harris_k * trace * trace);
            response[static_cast<std::size_t>(y) * w + x] = score;
            max_response = std::max(max_response, score);
        }
    }
    if (!(max_response > 0.0f)) return {};

    const float threshold = max_response * Config::relative_harris_threshold;
    const int cell_width = (w + Config::grid_cols - 1) / Config::grid_cols;
    const int cell_height = (h + Config::grid_rows - 1) / Config::grid_rows;
    std::vector<std::vector<Candidate>> cells(
        static_cast<std::size_t>(Config::grid_cols * Config::grid_rows));

    for (int y = border; y < h - border; ++y) {
        for (int x = border; x < w - border; ++x) {
            const float score = response[static_cast<std::size_t>(y) * w + x];
            if (score < threshold) continue;
            bool is_maximum = true;
            for (int dy = -Config::nms_radius; dy <= Config::nms_radius && is_maximum; ++dy) {
                for (int dx = -Config::nms_radius; dx <= Config::nms_radius; ++dx) {
                    if (dx == 0 && dy == 0) continue;
                    const float other = response[static_cast<std::size_t>(y + dy) * w + (x + dx)];
                    if (other > score || (other == score && (dy < 0 || (dy == 0 && dx < 0)))) {
                        is_maximum = false;
                        break;
                    }
                }
            }
            if (!is_maximum) continue;
            const auto offset = refineHarrisPeak(response, w, h, x, y);
            const int gx = std::min(Config::grid_cols - 1, x / cell_width);
            const int gy = std::min(Config::grid_rows - 1, y / cell_height);
            cells[static_cast<std::size_t>(gy * Config::grid_cols + gx)].push_back(
                {x, y, score / max_response, offset[0], offset[1]});
        }
    }

    for (auto& cell : cells) {
        std::sort(cell.begin(), cell.end(), [](const Candidate& lhs, const Candidate& rhs) {
            if (lhs.response != rhs.response) return lhs.response > rhs.response;
            if (lhs.y != rhs.y) return lhs.y < rhs.y;
            return lhs.x < rhs.x;
        });
    }

    std::vector<Keypoint> selected;
    selected.reserve(static_cast<std::size_t>(feature_quota));
    std::vector<std::size_t> cursors(cells.size(), 0);
    const std::size_t per_cell_cap = static_cast<std::size_t>(std::max(1, max_features_per_cell));
    bool added = true;
    while (selected.size() < static_cast<std::size_t>(feature_quota) && added) {
        added = false;
        for (std::size_t cell_index = 0; cell_index < cells.size() &&
             selected.size() < static_cast<std::size_t>(feature_quota); ++cell_index) {
            auto& cell = cells[cell_index];
            std::size_t& cursor = cursors[cell_index];
            if (cursor >= cell.size() || cursor >= per_cell_cap) continue;
            const Candidate& candidate = cell[cursor++];
            const float x_level = candidate.x + candidate.offset_x;
            const float y_level = candidate.y + candidate.offset_y;
            const float x_original = (x_level + 0.5f) * scale - 0.5f;
            const float y_original = (y_level + 0.5f) * scale - 0.5f;
            Keypoint kp;
            kp.x = x_original;
            kp.y = y_original;
            kp.response = candidate.response;
            kp.scale = scale;
            kp.octave = octave;
            selected.push_back(kp);
            added = true;
        }
    }
    std::sort(selected.begin(), selected.end(), [](const Keypoint& lhs, const Keypoint& rhs) {
        return lhs.response > rhs.response;
    });
    if (selected.size() > static_cast<std::size_t>(feature_quota))
        selected.resize(static_cast<std::size_t>(feature_quota));
    return selected;
}

struct AffineShape {
    double t00 = 1.0;
    double t01 = 0.0;
    double t11 = 1.0;
    double max_stretch = 1.0;
    double condition = 1.0;
};

AffineShape estimateAffineShape(const GrayImage& gray, const Keypoint& kp,
                                bool affine_adapt) {
    AffineShape identity;
    if (!affine_adapt) return identity;

    const double scale = std::clamp(static_cast<double>(kp.scale),
        static_cast<double>(Config::descriptor_scale_min),
        static_cast<double>(Config::descriptor_scale_max));
    constexpr int grid_radius = 6;
    double m00 = 0.0, m01 = 0.0, m11 = 0.0, weight_sum = 0.0;
    const double sigma = 3.5 * scale;
    const double inv_two_sigma2 = 1.0 / (2.0 * sigma * sigma);
    for (int gy = -grid_radius; gy <= grid_radius; ++gy) {
        for (int gx = -grid_radius; gx <= grid_radius; ++gx) {
            const double dx = gx * scale;
            const double dy = gy * scale;
            const double x = kp.x + dx;
            const double y = kp.y + dy;
            if (x < scale + 1.0 || y < scale + 1.0 ||
                x >= gray.width - scale - 1.0 || y >= gray.height - scale - 1.0) continue;
            const double weight = std::exp(-(dx * dx + dy * dy) * inv_two_sigma2);
            const double ix = gradXAt(gray, static_cast<float>(x), static_cast<float>(y),
                                      static_cast<float>(scale));
            const double iy = gradYAt(gray, static_cast<float>(x), static_cast<float>(y),
                                      static_cast<float>(scale));
            m00 += weight * ix * ix;
            m01 += weight * ix * iy;
            m11 += weight * iy * iy;
            weight_sum += weight;
        }
    }
    if (!(weight_sum > 0.0)) return identity;
    m00 /= weight_sum; m01 /= weight_sum; m11 /= weight_sum;

    const double trace = m00 + m11;
    const double discriminant = std::sqrt(std::max(0.0,
        (m00 - m11) * (m00 - m11) + 4.0 * m01 * m01));
    double lambda1 = 0.5 * (trace + discriminant);
    double lambda2 = 0.5 * (trace - discriminant);
    if (!(lambda1 > 1e-10) || !std::isfinite(lambda1) || !std::isfinite(lambda2))
        return identity;
    lambda2 = std::max(lambda2, lambda1 / Config::affine_shape_max_condition);
    const double condition = std::clamp(lambda1 / lambda2, 1.0,
                                        Config::affine_shape_max_condition);

    const double theta = 0.5 * std::atan2(2.0 * m01, m00 - m11);
    const double c = std::cos(theta), s = std::sin(theta);
    const double area_factor = std::pow(lambda1 * lambda2, 0.25);
    const double a = area_factor / std::sqrt(lambda1);
    const double b = area_factor / std::sqrt(lambda2);
    AffineShape shape;
    const double full_t00 = a * c * c + b * s * s;
    const double full_t01 = (a - b) * c * s;
    const double full_t11 = a * s * s + b * c * c;
    const double strength = std::clamp(Config::affine_shape_adaptation_strength, 0.0, 1.0);
    shape.t00 = 1.0 + strength * (full_t00 - 1.0);
    shape.t01 = strength * full_t01;
    shape.t11 = 1.0 + strength * (full_t11 - 1.0);
    const double half_trace = 0.5 * (shape.t00 + shape.t11);
    const double half_diff = std::sqrt(std::max(0.0,
        0.25 * (shape.t00 - shape.t11) * (shape.t00 - shape.t11) + shape.t01 * shape.t01));
    shape.max_stretch = half_trace + half_diff;
    shape.condition = condition;
    if (!std::isfinite(shape.t00) || !std::isfinite(shape.t01) ||
        !std::isfinite(shape.t11) || shape.max_stretch > 2.01) return identity;
    return shape;
}

std::array<float, 2> mapCanonicalToImage(const AffineShape& shape,
                                         float x, float y) {
    return {static_cast<float>(shape.t00 * x + shape.t01 * y),
            static_cast<float>(shape.t01 * x + shape.t11 * y)};
}

std::array<float, 2> mapGradientToCanonical(const AffineShape& shape,
                                            float gx, float gy) {
    return {static_cast<float>(shape.t00 * gx + shape.t01 * gy),
            static_cast<float>(shape.t01 * gx + shape.t11 * gy)};
}

struct OrientationPeak {
    float angle = 0.0f;
    float strength = 0.0f;
};

// Builds a smoothed 36-bin orientation histogram around one keypoint and selects its strongest peak(s).
// Build a weighted local gradient-orientation histogram around one keypoint.
// Strong peaks define the canonical orientation used to rotate descriptor sampling.
// Keeping more than one strong peak can create multiple descriptors for one physical point.
std::vector<OrientationPeak> dominantOrientations(const GrayImage& gray,
                                                    const Keypoint& kp,
                                                    const AffineShape& shape,
                                                    bool multi_orientation) {
    constexpr int bins = 36;
    std::array<float, bins> histogram{};
    const float scale = std::clamp(kp.scale, Config::descriptor_scale_min, Config::descriptor_scale_max);
    const float radius = Config::orientation_support_radius * scale;
    const float sigma = Config::orientation_gaussian_sigma * scale;
    const float inv_two_sigma2 = 1.0f / (2.0f * sigma * sigma);
    const float step = scale;
    const int samples = static_cast<int>(std::ceil(radius / step));

    for (int iy = -samples; iy <= samples; ++iy) {
        for (int ix = -samples; ix <= samples; ++ix) {
            const float dx = ix * step;
            const float dy = iy * step;
            const auto mapped = mapCanonicalToImage(shape, dx, dy);
            const float x = kp.x + mapped[0];
            const float y = kp.y + mapped[1];
            if (x < 1.0f + step || y < 1.0f + step ||
                x >= gray.width - 1.0f - step || y >= gray.height - 1.0f - step) continue;
            const float gx_image = gradXAt(gray, x, y, step);
            const float gy_image = gradYAt(gray, x, y, step);
            const auto canonical_gradient = mapGradientToCanonical(shape, gx_image, gy_image);
            const float gx = canonical_gradient[0];
            const float gy = canonical_gradient[1];
            const float magnitude = std::hypot(gx, gy) *
                std::exp(-(dx * dx + dy * dy) * inv_two_sigma2);
            float angle = std::atan2(gy, gx);
            if (angle < 0.0f) angle += kTwoPi;
            const float bin = angle * (bins / kTwoPi);
            const int b0 = static_cast<int>(std::floor(bin)) % bins;
            const int b1 = (b0 + 1) % bins;
            const float t = bin - std::floor(bin);
            histogram[static_cast<std::size_t>(b0)] += magnitude * (1.0f - t);
            histogram[static_cast<std::size_t>(b1)] += magnitude * t;
        }
    }

    for (int pass = 0; pass < 6; ++pass) {
        const auto old = histogram;
        for (int i = 0; i < bins; ++i) {
            histogram[static_cast<std::size_t>(i)] =
                0.25f * old[static_cast<std::size_t>((i + bins - 1) % bins)] +
                0.50f * old[static_cast<std::size_t>(i)] +
                0.25f * old[static_cast<std::size_t>((i + 1) % bins)];
        }
    }

    const float maximum = *std::max_element(histogram.begin(), histogram.end());
    if (!(maximum > 1e-10f) || !std::isfinite(maximum)) return {};

    std::vector<OrientationPeak> peaks;
    for (int i = 0; i < bins; ++i) {
        const float left = histogram[static_cast<std::size_t>((i + bins - 1) % bins)];
        const float center = histogram[static_cast<std::size_t>(i)];
        const float right = histogram[static_cast<std::size_t>((i + 1) % bins)];
        const bool local_maximum = center >= left && center >= right &&
                                   (center > left || center > right);
        if (!local_maximum || center < Config::orientation_secondary_peak_ratio * maximum)
            continue;
        const float denominator = left - 2.0f * center + right;
        const float offset = std::abs(denominator) > 1e-8f
            ? 0.5f * (left - right) / denominator : 0.0f;
        const float angle = std::fmod(
            (static_cast<float>(i) + std::clamp(offset, -0.5f, 0.5f)) *
                (kTwoPi / bins) + kTwoPi,
            kTwoPi);
        peaks.push_back({angle, center});
    }

    if (peaks.empty()) {
        const int best = static_cast<int>(std::max_element(histogram.begin(), histogram.end()) - histogram.begin());
        peaks.push_back({static_cast<float>(best) * (kTwoPi / bins), maximum});
    }
    std::stable_sort(peaks.begin(), peaks.end(), [](const OrientationPeak& a, const OrientationPeak& b) {
        if (a.strength != b.strength) return a.strength > b.strength;
        return a.angle < b.angle;
    });

    std::vector<OrientationPeak> distinct;
    const float min_separation = 2.0f * (kTwoPi / bins);
    for (const OrientationPeak& peak : peaks) {
        bool duplicate = false;
        for (const OrientationPeak& kept : distinct) {
            float difference = std::abs(peak.angle - kept.angle);
            difference = std::min(difference, kTwoPi - difference);
            if (difference < min_separation) { duplicate = true; break; }
        }
        if (!duplicate) distinct.push_back(peak);
        if (distinct.size() >= static_cast<std::size_t>(
                multi_orientation ? Config::orientation_max_variants_per_keypoint : 1)) break;
    }
    return distinct;
}

// Applies L2 normalization and, when enabled, RootSIFT: L1 normalization followed by elementwise square root.
// Applies L2 normalization and optional RootSIFT L1-square-root normalization to a 128-D descriptor.
// Normalize a 128-D descriptor to reduce sensitivity to overall contrast.
// The ordinary path uses L2 normalization. The RootSIFT-style path uses L1 normalization,
// element-wise square root, then L2 normalization. Near-zero norms are rejected safely.
bool normalizeDescriptor(std::array<float, 128>& descriptor, bool root_sift) {
    if (root_sift) {
        // RootSIFT: v <- sqrt(v / ||v||_1), then L2-normalize. This maps the
        // histogram to a Hellinger-style embedding before Euclidean matching.
        double l1 = 0.0;
        for (float value : descriptor) l1 += std::max(0.0f, value);
        if (!(l1 > 1e-12) || !std::isfinite(l1)) return false;
        double l2_squared = 0.0;
        for (float& value : descriptor) {
            value = std::sqrt(static_cast<float>(std::max(0.0f, value) / l1));
            l2_squared += static_cast<double>(value) * value;
        }
        const double l2 = std::sqrt(l2_squared);
        if (!(l2 > 1e-12) || !std::isfinite(l2)) return false;
        for (float& value : descriptor) value = static_cast<float>(value / l2);
        return true;
    }

    double sum = 0.0;
    for (float value : descriptor) sum += static_cast<double>(value) * value;
    const double norm = std::sqrt(sum);
    if (!(norm > 1e-12) || !std::isfinite(norm)) return false;
    for (float& value : descriptor) value = static_cast<float>(value / norm);
    for (float& value : descriptor) value = std::min(value, 0.2f);
    double clipped_sum = 0.0;
    for (float value : descriptor) clipped_sum += static_cast<double>(value) * value;
    const double clipped_norm = std::sqrt(clipped_sum);
    if (!(clipped_norm > 1e-12) || !std::isfinite(clipped_norm)) return false;
    for (float& value : descriptor) value = static_cast<float>(value / clipped_norm);
    return true;
}

// Accumulates gradient magnitude into a 4x4 spatial grid and 8 orientation bins.
GradientDescriptor buildGradientDescriptor(const GrayImage& gray,
                                           const Keypoint& kp,
                                           const AffineShape& shape,
                                           float angle) {
    constexpr int cells = 4;
    constexpr int bins = 8;
    constexpr int samples = 16;
    constexpr float kSqrt2 = 1.41421356237f;
    const float border = (kSqrt2 * 7.5f + 1.0f) * kp.scale *
                         static_cast<float>(shape.max_stretch) + 1.0f;
    if (kp.x < border || kp.y < border || kp.x >= gray.width - border || kp.y >= gray.height - border)
        return {};

    const float cosine = std::cos(angle);
    const float sine = std::sin(angle);
    const float step = kp.scale;
    const float sigma = Config::descriptor_gaussian_sigma * kp.scale;
    const float inv_two_sigma2 = 1.0f / (2.0f * sigma * sigma);
    GradientDescriptor descriptor;

    for (int sy = 0; sy < samples; ++sy) {
        for (int sx = 0; sx < samples; ++sx) {
            const float px = (static_cast<float>(sx) - 7.5f) * kp.scale;
            const float py = (static_cast<float>(sy) - 7.5f) * kp.scale;
            const float rx = px * cosine - py * sine;
            const float ry = px * sine + py * cosine;
            const auto mapped = mapCanonicalToImage(shape, rx, ry);
            const float x = kp.x + mapped[0];
            const float y = kp.y + mapped[1];
            if (x < step + 1.0f || y < step + 1.0f ||
                x >= gray.width - step - 1.0f || y >= gray.height - step - 1.0f) continue;

            const float gx_image = gradXAt(gray, x, y, step);
            const float gy_image = gradYAt(gray, x, y, step);
            const auto canonical_gradient = mapGradientToCanonical(shape, gx_image, gy_image);
            const float gx = canonical_gradient[0];
            const float gy = canonical_gradient[1];
            const float magnitude = std::hypot(gx, gy) *
                std::exp(-(rx * rx + ry * ry) * inv_two_sigma2);
            float theta = std::atan2(gy, gx) - angle;
            while (theta < 0.0f) theta += kTwoPi;
            while (theta >= kTwoPi) theta -= kTwoPi;
            const float orientation_bin = theta * (bins / kTwoPi);
            const int o0 = static_cast<int>(std::floor(orientation_bin)) % bins;
            const int o1 = (o0 + 1) % bins;
            const float ot = orientation_bin - std::floor(orientation_bin);

            const float cbin = (rx / kp.scale + 8.0f) / 4.0f - 0.5f;
            const float rbin = (ry / kp.scale + 8.0f) / 4.0f - 0.5f;
            const int c0 = static_cast<int>(std::floor(cbin));
            const int r0 = static_cast<int>(std::floor(rbin));
            const float ct = cbin - c0;
            const float rt = rbin - r0;
            for (int dr = 0; dr <= 1; ++dr) {
                for (int dc = 0; dc <= 1; ++dc) {
                    const int rr = r0 + dr;
                    const int cc = c0 + dc;
                    if (rr < 0 || rr >= cells || cc < 0 || cc >= cells) continue;
                    const float spatial_weight = (dr ? rt : 1.0f - rt) *
                                                 (dc ? ct : 1.0f - ct);
                    const std::size_t base = static_cast<std::size_t>((rr * cells + cc) * bins);
                    descriptor.values[base + static_cast<std::size_t>(o0)] +=
                        magnitude * spatial_weight * (1.0f - ot);
                    descriptor.values[base + static_cast<std::size_t>(o1)] +=
                        magnitude * spatial_weight * ot;
                }
            }
        }
    }
    return descriptor;
}

} // End anonymous namespace

// Builds the configured scale pyramid, detects corners per level, and enforces the global spatial feature budget.
// Public detector orchestration: build the configured scale pyramid, detect candidates
// at each level, map locations/scales to the input-image coordinate system, merge duplicates,
// and enforce the global feature budget.
std::vector<Keypoint> detectHarris(const GrayImage& gray) {
    if (gray.width < 64 || gray.height < 64 || gray.pixels.size() !=
        static_cast<std::size_t>(gray.width) * gray.height) return {};

    const RuntimeScaleConfig scale_config = makeRuntimeScaleConfig(gray.width, gray.height);
    std::vector<Keypoint> all_keypoints;
    all_keypoints.reserve(static_cast<std::size_t>(scale_config.max_features_total));
    GrayImage level_image = gray;
    float scale = 1.0f;

    for (int octave = 0; octave < Config::scale_space_levels; ++octave) {
        const int quota = scale_config.octave_feature_quotas[static_cast<std::size_t>(octave)];
        auto level_keypoints = detectHarrisAtLevel(
            level_image, octave, scale, quota, scale_config.max_features_per_cell);
        all_keypoints.insert(all_keypoints.end(), level_keypoints.begin(), level_keypoints.end());
        if (octave + 1 < Config::scale_space_levels) {
            level_image = downsampleSqrt2(level_image);
            scale *= Config::scale_space_step;
            if (level_image.width < 2 * Config::scale_space_border + 5 ||
                level_image.height < 2 * Config::scale_space_border + 5) break;
        }
    }

    std::sort(all_keypoints.begin(), all_keypoints.end(), [](const Keypoint& lhs, const Keypoint& rhs) {
        if (lhs.response != rhs.response) return lhs.response > rhs.response;
        return lhs.scale < rhs.scale;
    });
    std::vector<Keypoint> selected;
    selected.reserve(std::min<std::size_t>(all_keypoints.size(),
                                            static_cast<std::size_t>(scale_config.max_features_total)));
    for (const Keypoint& candidate : all_keypoints) {
        bool duplicate = false;
        for (const Keypoint& kept : selected) {
            const float scale_ratio = std::max(candidate.scale, kept.scale) /
                                      std::max(1e-6f, std::min(candidate.scale, kept.scale));
            if (scale_ratio > 1.55f) continue;
            const float radius = 1.0f * std::min(candidate.scale, kept.scale);
            const float dx = candidate.x - kept.x;
            const float dy = candidate.y - kept.y;
            if (dx * dx + dy * dy < radius * radius) {
                duplicate = true;
                break;
            }
        }
        if (!duplicate) selected.push_back(candidate);
        if (selected.size() >= static_cast<std::size_t>(scale_config.max_features_total)) break;
    }
    return selected;
}

// Rotates/scales a local gradient patch into the keypoint frame and pools it into 4x4x8 histogram bins.
// Public descriptor orchestration: estimate orientation(s), optionally adapt local affine
// shape, sample a rotated 4x4 support grid, accumulate 8-bin histograms, and normalize the
// resulting 128 values. Unusable border/flat patches are skipped.
std::vector<Feature> describeGradient128(const GrayImage& gray,
                                         const std::vector<Keypoint>& keypoints,
                                         bool use_root_sift,
                                         bool multi_orientation,
                                         bool affine_adapt) {
    std::vector<Feature> features;
    features.reserve(keypoints.size() * (multi_orientation ? 2U : 1U));
    for (std::size_t keypoint_index = 0; keypoint_index < keypoints.size(); ++keypoint_index) {
        Keypoint kp = keypoints[keypoint_index];
        kp.scale = std::clamp(kp.scale, Config::descriptor_scale_min, Config::descriptor_scale_max);
        const AffineShape shape = estimateAffineShape(gray, kp, affine_adapt);
        const auto orientations = dominantOrientations(gray, kp, shape, multi_orientation);
        for (std::size_t variant = 0; variant < orientations.size(); ++variant) {
            const float angle = orientations[variant].angle;
            GradientDescriptor descriptor = buildGradientDescriptor(gray, kp, shape, angle);
            if (!normalizeDescriptor(descriptor.values, use_root_sift)) continue;

            Feature feature;
            feature.keypoint = kp;
            feature.keypoint.angle = angle;
            feature.descriptor = descriptor;
            feature.keypoint_id = static_cast<int>(keypoint_index);
            feature.orientation_variant = static_cast<int>(variant);
            features.push_back(feature);
        }
    }
    return features;
}

} // End namespace stitch
