// Local parallax correction is represented as a smooth displacement field sampled on a grid.
// The field is fitted from one subset of spherical correspondences and checked on a separate
// hold-out subset. It is accepted only when its independent validation errors improve enough;
// otherwise the uncorrected global spherical model is retained.

#include "stitch/local_warp.hpp"
#include "stitch/config.hpp"

#include <algorithm>
#include <cmath>
#include <limits>


// MODULE OVERVIEW: Local parallax correction module: fits a smooth displacement field from validated residual samples and exposes interpolation for the warp stage. It is deliberately downstream of global geometry.
namespace stitch {
namespace {
// Converts a two-dimensional displacement-grid index into its row-major storage offset.
inline std::size_t indexOf(int x, int y, int columns) {
    return static_cast<std::size_t>(y) * columns + x;
}

void sampleGrid(const LocalWarpField& field, double x, double y,
                double& dx, double& dy) {
    dx = 0.0;
    dy = 0.0;
    if (field.empty()) return;
    const double gx = std::clamp(x / field.spacing, 0.0,
                                 static_cast<double>(field.columns - 1));
    const double gy = std::clamp(y / field.spacing, 0.0,
                                 static_cast<double>(field.rows - 1));
    const int x0 = static_cast<int>(std::floor(gx));
    const int y0 = static_cast<int>(std::floor(gy));
    const int x1 = std::min(x0 + 1, field.columns - 1);
    const int y1 = std::min(y0 + 1, field.rows - 1);
    const double ax = gx - x0;
    const double ay = gy - y0;
    auto interpolate = [&](const std::vector<float>& values) {
        const double p00 = values[indexOf(x0, y0, field.columns)];
        const double p10 = values[indexOf(x1, y0, field.columns)];
        const double p01 = values[indexOf(x0, y1, field.columns)];
        const double p11 = values[indexOf(x1, y1, field.columns)];
        return (1.0 - ay) * ((1.0 - ax) * p00 + ax * p10) +
               ay * ((1.0 - ax) * p01 + ax * p11);
    };
    dx = interpolate(field.dx);
    dy = interpolate(field.dy);
}

bool hasSpatialSupport(const std::vector<LocalWarpSample>& samples,
                       int width, int height) {
    constexpr int cols = 4;
    constexpr int rows = 3;
    bool cells[rows][cols]{};
    bool used_cols[cols]{};
    bool used_rows[rows]{};
    for (const auto& s : samples) {
        const int x = std::clamp(static_cast<int>(s.x * cols / std::max(1, width)), 0, cols - 1);
        const int y = std::clamp(static_cast<int>(s.y * rows / std::max(1, height)), 0, rows - 1);
        cells[y][x] = true;
        used_cols[x] = true;
        used_rows[y] = true;
    }
    int occupied = 0, nc = 0, nr = 0;
    for (int y = 0; y < rows; ++y)
        for (int x = 0; x < cols; ++x)
            if (cells[y][x]) ++occupied;
    for (bool v : used_cols) if (v) ++nc;
    for (bool v : used_rows) if (v) ++nr;
    return occupied >= 4 && nc >= 2 && nr >= 2;
}
} // End anonymous namespace

void sampleLocalWarp(const LocalWarpField& field, double x, double y,
                     double& dx, double& dy) {
    sampleGrid(field, x, y, dx, dy);
}

// Fits a regularized grid displacement field on training samples and accepts it only after hold-out checks.
// Fits a regularized local displacement field and rejects it unless independent validation improves.
// Estimate a smooth displacement field only when it demonstrates independent benefit.
// Fit from training samples, evaluate on a separate validation subset, and enforce limits
// on displacement and deformation. A rejected candidate carries a reason and is not applied.
LocalWarpFitResult fitValidatedLocalWarp(
    int canvas_width, int canvas_height,
    const std::vector<LocalWarpSample>& training,
    const std::vector<LocalWarpSample>& validation,
    double max_input_dimension, double working_dimension) {
    LocalWarpFitResult result;
    result.train_samples = training.size();
    result.validation_samples = validation.size();
    LocalWarpField& field = result.field;
    field.canvas_width = canvas_width;
    field.canvas_height = canvas_height;
    const double dimension = std::max(1.0, max_input_dimension);
    field.required_minimum_gain_px = localWarpMinimumGainThresholdPx(
        dimension, working_dimension);

    if (canvas_width < 32 || canvas_height < 32 || training.size() < 24 || validation.size() < 12) {
        field.rejection_reason = "Not enough correspondences to validate the local warp.";
        return result;
    }
    if (!hasSpatialSupport(training, canvas_width, canvas_height)) {
        field.rejection_reason = "Local-warp training correspondences do not cover enough of the image area.";
        return result;
    }

    field.spacing = std::clamp(std::round(dimension * 0.02), 24.0, 96.0);
    field.columns = std::max(2, static_cast<int>(std::ceil((canvas_width - 1.0) / field.spacing)) + 1);
    field.rows = std::max(2, static_cast<int>(std::ceil((canvas_height - 1.0) / field.spacing)) + 1);
    const std::size_t grid_count = static_cast<std::size_t>(field.columns) * field.rows;
    field.dx.assign(grid_count, 0.0f);
    field.dy.assign(grid_count, 0.0f);

    const double sigma = std::clamp(dimension * 0.12, field.spacing * 2.0, 640.0);
    const double support_radius = 2.5 * sigma;
    const double inv_two_sigma_sq = 1.0 / (2.0 * sigma * sigma);
    const double regularization = 1.25;
    const double max_displacement = dimension * 0.006; // Limit displacement to 0.6% of the input image maximum dimension.

    for (int gy = 0; gy < field.rows; ++gy) {
        const double y = std::min(canvas_height - 1.0, gy * field.spacing);
        for (int gx = 0; gx < field.columns; ++gx) {
            const double x = std::min(canvas_width - 1.0, gx * field.spacing);
            double sum_w = 0.0, sum_dx = 0.0, sum_dy = 0.0;
            for (const auto& sample : training) {
                const double ddx = x - sample.x;
                const double ddy = y - sample.y;
                const double d2 = ddx * ddx + ddy * ddy;
                if (d2 > support_radius * support_radius) continue;
                const double w = std::exp(-d2 * inv_two_sigma_sq);
                sum_w += w;
                sum_dx += w * sample.dx;
                sum_dy += w * sample.dy;
            }
            const double denominator = sum_w + regularization;
            double dx = sum_dx / denominator;
            double dy = sum_dy / denominator;
            const double magnitude = std::hypot(dx, dy);
            if (magnitude > max_displacement && magnitude > 1e-9) {
                const double scale = max_displacement / magnitude;
                dx *= scale;
                dy *= scale;
            }
            const std::size_t index = indexOf(gx, gy, field.columns);
            field.dx[index] = static_cast<float>(dx);
            field.dy[index] = static_cast<float>(dy);
        }
    }

    const std::vector<float> raw_dx = field.dx;
    const std::vector<float> raw_dy = field.dy;
    for (int y = 0; y < field.rows; ++y) {
        for (int x = 0; x < field.columns; ++x) {
            double sx = 0.0, sy = 0.0, sw = 0.0;
            for (int oy = -1; oy <= 1; ++oy) {
                for (int ox = -1; ox <= 1; ++ox) {
                    const int xx = x + ox, yy = y + oy;
                    if (xx < 0 || yy < 0 || xx >= field.columns || yy >= field.rows) continue;
                    const double w = (ox == 0 ? 2.0 : 1.0) * (oy == 0 ? 2.0 : 1.0);
                    const std::size_t index = indexOf(xx, yy, field.columns);
                    sx += w * raw_dx[index];
                    sy += w * raw_dy[index];
                    sw += w;
                }
            }
            const std::size_t index = indexOf(x, y, field.columns);
            field.dx[index] = static_cast<float>(sx / std::max(1.0, sw));
            field.dy[index] = static_cast<float>(sy / std::max(1.0, sw));
        }
    }

    field.max_gradient = 0.0;
    field.max_displacement_px = 0.0;
    for (int y = 0; y < field.rows; ++y) {
        for (int x = 0; x < field.columns; ++x) {
            const std::size_t i = indexOf(x, y, field.columns);
            field.max_displacement_px = std::max(field.max_displacement_px,
                std::hypot(static_cast<double>(field.dx[i]), static_cast<double>(field.dy[i])));
            if (x + 1 < field.columns) {
                const std::size_t j = indexOf(x + 1, y, field.columns);
                field.max_gradient = std::max(field.max_gradient,
                    std::hypot(field.dx[j] - field.dx[i], field.dy[j] - field.dy[i]) / field.spacing);
            }
            if (y + 1 < field.rows) {
                const std::size_t j = indexOf(x, y + 1, field.columns);
                field.max_gradient = std::max(field.max_gradient,
                    std::hypot(field.dx[j] - field.dx[i], field.dy[j] - field.dy[i]) / field.spacing);
            }
        }
    }
    if (field.max_gradient > 0.35) {
        field.rejection_reason = "The local residual displacement field varies too strongly and may fold image geometry.";
        return result;
    }

    double before_sum = 0.0, after_sum = 0.0;
    std::vector<double> before_errors, after_errors;
    before_errors.reserve(validation.size());
    after_errors.reserve(validation.size());
    for (const auto& sample : validation) {
        if (!std::isfinite(sample.x) || !std::isfinite(sample.y) ||
            !std::isfinite(sample.dx) || !std::isfinite(sample.dy)) continue;
        double predicted_dx = 0.0, predicted_dy = 0.0;
        sampleGrid(field, sample.x, sample.y, predicted_dx, predicted_dy);
        const double before_error = std::hypot(sample.dx, sample.dy);
        const double residual_dx = sample.dx - predicted_dx;
        const double residual_dy = sample.dy - predicted_dy;
        const double after_error = std::hypot(residual_dx, residual_dy);
        before_sum += before_error * before_error;
        after_sum += after_error * after_error;
        before_errors.push_back(before_error);
        after_errors.push_back(after_error);
    }
    const std::size_t valid = before_errors.size();
    if (valid < 12) {
        field.rejection_reason = "Too few finite validation samples are available for the local warp.";
        return result;
    }
    field.validation_rmse_before_px = std::sqrt(before_sum / valid);
    field.validation_rmse_after_px = std::sqrt(after_sum / valid);
    std::sort(before_errors.begin(), before_errors.end());
    std::sort(after_errors.begin(), after_errors.end());
    const auto median_index = valid / 2;
    const auto p90_index = std::min(valid - 1,
        static_cast<std::size_t>(std::floor(0.90 * (valid - 1))));
    field.validation_median_before_px = before_errors[median_index];
    field.validation_median_after_px = after_errors[median_index];
    field.validation_p90_before_px = before_errors[p90_index];
    field.validation_p90_after_px = after_errors[p90_index];

    const bool meaningful_rmse_gain = field.validation_rmse_after_px <=
        std::min(field.validation_rmse_before_px * 0.90,
                 field.validation_rmse_before_px - field.required_minimum_gain_px);
    constexpr double tail_regression_tolerance_px = 0.10;
    const bool tail_is_stable =
        field.validation_p90_after_px <= field.validation_p90_before_px + tail_regression_tolerance_px &&
        field.validation_median_after_px <= field.validation_median_before_px + tail_regression_tolerance_px;
    if (!meaningful_rmse_gain || !tail_is_stable) {
        if (!meaningful_rmse_gain) {
            field.rejection_reason = "The local residual displacement field does not reduce independent validation RMSE by at least 10% and " +
                std::to_string(field.required_minimum_gain_px) + " pixels in original-image coordinates (equivalent to 0.35 pixels at the reference working dimension)";
        } else {
            field.rejection_reason = "The local residual field reduces mean RMSE but increases the independent-validation median/P90 by more than 0.10 px.";
        }
        return result;
    }
    field.accepted = true;
    field.rejection_reason.clear();
    return result;
}

} // End namespace stitch
