// Seam-risk utilities turn geometric disagreement between overlapping warped images into a
// spatial penalty map. Large local residuals increase the cost of placing the seam nearby and
// can reduce the blend radius, limiting visible double edges around parallax-heavy objects.

#include "stitch/parallax_seam.hpp"

#include <algorithm>
#include <cmath>
#include <limits>


// MODULE OVERVIEW: Seam-risk module: converts local parallax evidence into a spatial risk map and uses that risk to adapt seam/blend behavior.
namespace stitch {

// Spreads correspondence residuals over the panorama canvas and converts them to a seam penalty map.
ParallaxRiskMap buildParallaxRiskMap(int width, int height,
                                     const std::vector<ParallaxRiskSample>& samples,
                                     double soft_threshold_px,
                                     double hard_threshold_px,
                                     double gaussian_sigma_px) {
    ParallaxRiskMap out;
    if (width <= 0 || height <= 0) return out;
    out.width = width;
    out.height = height;
    const std::size_t count = static_cast<std::size_t>(width) * height;
    out.values.assign(count, 0.0f);

    soft_threshold_px = std::max(0.0, soft_threshold_px);
    hard_threshold_px = std::max(soft_threshold_px + 1e-6, hard_threshold_px);
    gaussian_sigma_px = std::clamp(gaussian_sigma_px, 2.0, 128.0);

    std::vector<double> finite_errors;
    finite_errors.reserve(samples.size());
    for (const auto& sample : samples) {
        if (std::isfinite(sample.residual_px) && sample.residual_px >= 0.0 &&
            std::isfinite(sample.x) && std::isfinite(sample.y))
            finite_errors.push_back(sample.residual_px);
    }
    out.sample_count = finite_errors.size();
    if (!finite_errors.empty()) {
        std::sort(finite_errors.begin(), finite_errors.end());
        out.residual_median_px = finite_errors[finite_errors.size() / 2];
        out.residual_p90_px = finite_errors[std::min(finite_errors.size() - 1,
            static_cast<std::size_t>(std::floor(0.90 * (finite_errors.size() - 1))))];
    }

    const double two_sigma = 2.5 * gaussian_sigma_px;
    const double inv_two_sigma_sq = 1.0 / (2.0 * gaussian_sigma_px * gaussian_sigma_px);
    for (const auto& sample : samples) {
        if (!std::isfinite(sample.residual_px) || sample.residual_px < soft_threshold_px ||
            !std::isfinite(sample.x) || !std::isfinite(sample.y))
            continue;
        const double strength = std::clamp(
            (sample.residual_px - soft_threshold_px) / (hard_threshold_px - soft_threshold_px),
            0.0, 1.0);
        if (strength <= 0.0) continue;

        const int x0 = std::max(0, static_cast<int>(std::floor(sample.x - two_sigma)));
        const int x1 = std::min(width - 1, static_cast<int>(std::ceil(sample.x + two_sigma)));
        const int y0 = std::max(0, static_cast<int>(std::floor(sample.y - two_sigma)));
        const int y1 = std::min(height - 1, static_cast<int>(std::ceil(sample.y + two_sigma)));
        for (int y = y0; y <= y1; ++y) {
            for (int x = x0; x <= x1; ++x) {
                const double dx = x - sample.x;
                const double dy = y - sample.y;
                const double kernel = std::exp(-(dx * dx + dy * dy) * inv_two_sigma_sq);
                const float risk = static_cast<float>(strength * kernel);
                const std::size_t index = static_cast<std::size_t>(y) * width + x;
                out.values[index] = std::max(out.values[index], risk);
            }
        }
    }
    return out;
}

int adaptiveBlendRadius(int base_radius_px, float local_risk,
                        double reduction_fraction, int minimum_radius_px) {
    const int base = std::max(1, base_radius_px);
    const double risk = std::clamp(static_cast<double>(local_risk), 0.0, 1.0);
    const double reduction = std::clamp(reduction_fraction, 0.0, 0.90);
    const int minimum = std::clamp(minimum_radius_px, 1, base);
    const int radius = static_cast<int>(std::lround(base * (1.0 - reduction * risk)));
    return std::clamp(radius, minimum, base);
}

} // End namespace stitch
