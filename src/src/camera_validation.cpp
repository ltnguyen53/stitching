// Camera validation contains small policy gates shared by the spherical-camera optimizer.
// Keeping the convergence decision here makes it testable independently from image warping.

#include "stitch/camera_validation.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <numeric>


// MODULE OVERVIEW: Camera-model acceptance policy: separates numerical optimizer convergence from geometric validation. This module intentionally keeps the final gate small and testable.
namespace stitch {

// Applies the convergence requirement before a spherical-camera fit can be accepted.
bool cameraLmPassesCandidateGate(bool lm_converged, bool require_convergence) {
    return !require_convergence || lm_converged;
}

// Separates camera-fit samples from an independent validation subset using image-space coverage.
CameraCorrespondenceSplit splitCameraCorrespondences(
    const std::vector<PointCorrespondence>& points,
    int width_a, int height_a, int width_b, int height_b,
    double validation_fraction,
    std::size_t minimum_validation_points,
    std::size_t minimum_fit_points) {
    CameraCorrespondenceSplit result;
    if (points.empty()) return result;

    validation_fraction = std::clamp(validation_fraction, 0.05, 0.40);
    const std::size_t desired = static_cast<std::size_t>(
        std::lround(points.size() * validation_fraction));
    if (points.size() < minimum_fit_points + minimum_validation_points || desired == 0) {
        result.fit = points;
        return result;
    }

    constexpr int columns = 8;
    constexpr int rows = 6;
    constexpr int cell_count = columns * rows;
    std::array<std::vector<std::size_t>, cell_count> cells;
    const double wa = std::max(1, width_a - 1);
    const double ha = std::max(1, height_a - 1);
    const double wb = std::max(1, width_b - 1);
    const double hb = std::max(1, height_b - 1);

    for (std::size_t i = 0; i < points.size(); ++i) {
        const auto& p = points[i];
        const double nx = 0.5 * (p.ax / wa + p.bx / wb);
        const double ny = 0.5 * (p.ay / ha + p.by / hb);
        const int gx = std::clamp(static_cast<int>(std::floor(nx * columns)), 0, columns - 1);
        const int gy = std::clamp(static_cast<int>(std::floor(ny * rows)), 0, rows - 1);
        cells[static_cast<std::size_t>(gy * columns + gx)].push_back(i);
    }

    std::vector<std::uint8_t> held_out(points.size(), 0);
    const std::size_t stride = std::max<std::size_t>(2,
        static_cast<std::size_t>(std::lround(1.0 / validation_fraction)));

    for (std::size_t cell = 0; cell < cells.size(); ++cell) {
        auto& indices = cells[cell];
        if (indices.size() < 4) continue; // Retain cells with few points so those points can still participate in model fitting.
        std::sort(indices.begin(), indices.end(), [&](std::size_t lhs, std::size_t rhs) {
            const auto& a = points[lhs];
            const auto& b = points[rhs];
            const double ay = 0.5 * (a.ay / ha + a.by / hb);
            const double by = 0.5 * (b.ay / ha + b.by / hb);
            if (ay != by) return ay < by;
            const double ax = 0.5 * (a.ax / wa + a.bx / wb);
            const double bx = 0.5 * (b.ax / wa + b.bx / wb);
            if (ax != bx) return ax < bx;
            return lhs < rhs;
        });
        const std::size_t phase = cell % stride;
        for (std::size_t rank = 0; rank < indices.size(); ++rank) {
            if ((rank + phase) % stride == 0 && indices.size() - 1 >= 3)
                held_out[indices[rank]] = 1;
        }
    }

    auto count_validation = [&]() {
        return static_cast<std::size_t>(std::count(held_out.begin(), held_out.end(), 1));
    };

    if (count_validation() < minimum_validation_points) {
        std::vector<std::size_t> remaining;
        remaining.reserve(points.size());
        for (std::size_t i = 0; i < points.size(); ++i)
            if (!held_out[i]) remaining.push_back(i);
        std::sort(remaining.begin(), remaining.end(), [&](std::size_t lhs, std::size_t rhs) {
            const auto& a = points[lhs];
            const auto& b = points[rhs];
            const double ay = 0.5 * (a.ay / ha + a.by / hb);
            const double by = 0.5 * (b.ay / ha + b.by / hb);
            if (ay != by) return ay < by;
            const double ax = 0.5 * (a.ax / wa + a.bx / wb);
            const double bx = 0.5 * (b.ax / wa + b.bx / wb);
            if (ax != bx) return ax < bx;
            return lhs < rhs;
        });
        const std::size_t need = minimum_validation_points - count_validation();
        const std::size_t available = points.size() > minimum_fit_points
            ? points.size() - minimum_fit_points : 0;
        const std::size_t add_count = std::min(need, available);
        for (std::size_t k = 0; k < add_count && !remaining.empty(); ++k) {
            const std::size_t position = std::min(remaining.size() - 1,
                ((2 * k + 1) * remaining.size()) / (2 * add_count));
            held_out[remaining[position]] = 1;
        }
    }

    const std::size_t validation_count = count_validation();
    if (validation_count < minimum_validation_points ||
        points.size() - validation_count < minimum_fit_points) {
        result.fit = points;
        return result;
    }

    result.fit.reserve(points.size() - validation_count);
    result.validation.reserve(validation_count);
    for (std::size_t i = 0; i < points.size(); ++i) {
        (held_out[i] ? result.validation : result.fit).push_back(points[i]);
    }
    return result;
}

} // End namespace stitch
