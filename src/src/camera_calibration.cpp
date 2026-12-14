#include "camera_calibration.hpp"

#include <algorithm>
#include <cmath>
#include <limits>

namespace stitch::detail {
namespace {

Mat3 multiply(const Mat3& a, const Mat3& b) {
    Mat3 result;
    result.v.fill(0.0);
    for (int row = 0; row < 3; ++row)
        for (int inner = 0; inner < 3; ++inner)
            for (int column = 0; column < 3; ++column)
                result(row, column) += a(row, inner) * b(inner, column);
    return result;
}

double determinant(const Mat3& matrix) {
    return matrix(0,0)*(matrix(1,1)*matrix(2,2)-matrix(1,2)*matrix(2,1))
         - matrix(0,1)*(matrix(1,0)*matrix(2,2)-matrix(1,2)*matrix(2,0))
         + matrix(0,2)*(matrix(1,0)*matrix(2,1)-matrix(1,1)*matrix(2,0));
}

Mat3 intrinsicMatrix(double focal, int width, int height) {
    Mat3 matrix;
    matrix.v = {focal, 0.0, (width - 1) * 0.5,
                0.0, focal, (height - 1) * 0.5,
                0.0, 0.0, 1.0};
    return matrix;
}

Mat3 inverseIntrinsicMatrix(double focal, int width, int height) {
    Mat3 matrix;
    const double cx = (width - 1) * 0.5;
    const double cy = (height - 1) * 0.5;
    matrix.v = {1.0 / focal, 0.0, -cx / focal,
                0.0, 1.0 / focal, -cy / focal,
                0.0, 0.0, 1.0};
    return matrix;
}

double rotationConstraintError(const Mat3& homography_b_to_a, double focal,
                               int width_a, int height_a,
                               int width_b, int height_b,
                               Mat3* normalized_camera_rotation = nullptr) {
    const Mat3 inverse_a = inverseIntrinsicMatrix(focal, width_a, height_a);
    const Mat3 intrinsic_b = intrinsicMatrix(focal, width_b, height_b);
    Mat3 normalized = multiply(multiply(inverse_a, homography_b_to_a), intrinsic_b);
    const double first_norm = std::sqrt(normalized(0,0)*normalized(0,0) +
        normalized(1,0)*normalized(1,0) + normalized(2,0)*normalized(2,0));
    const double second_norm = std::sqrt(normalized(0,1)*normalized(0,1) +
        normalized(1,1)*normalized(1,1) + normalized(2,1)*normalized(2,1));
    if (!std::isfinite(first_norm) || !std::isfinite(second_norm) ||
        first_norm < 1e-10 || second_norm < 1e-10)
        return std::numeric_limits<double>::infinity();

    const double scale = 2.0 / (first_norm + second_norm);
    for (double& value : normalized.v) value *= scale;

    Mat3 gram;
    gram.v.fill(0.0);
    for (int row = 0; row < 3; ++row)
        for (int column = 0; column < 3; ++column)
            for (int inner = 0; inner < 3; ++inner)
                gram(row, column) += normalized(inner, row) * normalized(inner, column);

    double squared_error = 0.0;
    for (int row = 0; row < 3; ++row) {
        for (int column = 0; column < 3; ++column) {
            const double difference = gram(row, column) - (row == column ? 1.0 : 0.0);
            squared_error += difference * difference;
        }
    }
    if (determinant(normalized) <= 0.0)
        return std::numeric_limits<double>::infinity();
    if (normalized_camera_rotation) *normalized_camera_rotation = normalized;
    return std::sqrt(squared_error);
}

} // namespace

double homographyRotationConstraintError(const Mat3& homography_b_to_a, double focal_px,
                                        int width_a, int height_a,
                                        int width_b, int height_b,
                                        Mat3* normalized_camera_rotation) {
    return rotationConstraintError(homography_b_to_a, focal_px,
        width_a, height_a, width_b, height_b, normalized_camera_rotation);
}

HomographyFocalPrior estimateHomographyFocalPrior(const Mat3& homography_b_to_a,
                                                   int width_a, int height_a,
                                                   int width_b, int height_b) {
    HomographyFocalPrior prior;
    const double scale = static_cast<double>(std::max({width_a, height_a, width_b, height_b}));
    if (!(scale > 0.0)) return prior;

    const double lower_log_focal = std::log(0.35 * scale);
    const double upper_log_focal = std::log(12.0 * scale);
    constexpr int sample_count = 180;
    int best_index = -1;
    double best_error = std::numeric_limits<double>::infinity();
    for (int index = 0; index <= sample_count; ++index) {
        const double log_focal = lower_log_focal +
            (upper_log_focal - lower_log_focal) * index / sample_count;
        const double error = rotationConstraintError(homography_b_to_a, std::exp(log_focal),
            width_a, height_a, width_b, height_b, nullptr);
        if (std::isfinite(error) && error < best_error) {
            best_error = error;
            best_index = index;
        }
    }
    if (best_index < 0) return prior;

    const double step = (upper_log_focal - lower_log_focal) / sample_count;
    double left = std::max(lower_log_focal, lower_log_focal + (best_index - 1) * step);
    double right = std::min(upper_log_focal, lower_log_focal + (best_index + 1) * step);
    constexpr double golden_ratio = 0.6180339887498948482;
    double x1 = right - golden_ratio * (right - left);
    double x2 = left + golden_ratio * (right - left);
    auto objective = [&](double log_focal) {
        return rotationConstraintError(homography_b_to_a, std::exp(log_focal),
            width_a, height_a, width_b, height_b, nullptr);
    };
    double f1 = objective(x1);
    double f2 = objective(x2);
    for (int iteration = 0; iteration < 64; ++iteration) {
        if (f1 > f2) {
            left = x1;
            x1 = x2;
            f1 = f2;
            x2 = left + golden_ratio * (right - left);
            f2 = objective(x2);
        } else {
            right = x2;
            x2 = x1;
            f2 = f1;
            x1 = right - golden_ratio * (right - left);
            f1 = objective(x1);
        }
    }

    const double log_focal = 0.5 * (left + right);
    prior.focal_px = std::exp(log_focal);
    prior.constraint_error = objective(log_focal);
    prior.valid = std::isfinite(prior.focal_px) && prior.focal_px > 0.0 &&
                  std::isfinite(prior.constraint_error);
    if (prior.valid) {
        const double validation_error = rotationConstraintError(homography_b_to_a,
            prior.focal_px, width_a, height_a, width_b, height_b,
            &prior.approximate_rotation);
        prior.valid = std::isfinite(validation_error) && validation_error < 2.0;
        prior.constraint_error = validation_error;
    }
    return prior;
}

} // namespace stitch::detail
