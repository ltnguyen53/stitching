
#include "stitch/local_warp.hpp"

#include <cmath>
#include <cstdlib>
#include <iostream>
#include <vector>

namespace {
void require(bool condition, const char* message) {
    if (!condition) {
        std::cerr << "TEST FAILURE: " << message << '\n';
        std::exit(1);
    }
}
}

int main() {
    using namespace stitch;
    constexpr int width = 1000;
    constexpr int height = 600;
    auto make_dx = [](double x, double y) {
        return 4.0 * std::sin(x / 150.0) * std::cos(y / 200.0);
    };
    auto make_dy = [](double x, double y) {
        return 3.0 * std::cos(x / 180.0) * std::sin(y / 170.0);
    };

    std::vector<LocalWarpSample> train;
    std::vector<LocalWarpSample> validation;
    for (int y = 35; y < height - 35; y += 35) {
        for (int x = 35; x < width - 35; x += 35) {
            LocalWarpSample s{static_cast<double>(x), static_cast<double>(y),
                              make_dx(x, y), make_dy(x, y)};
            if (((x / 35) + (y / 35)) % 5 == 0) validation.push_back(s);
            else train.push_back(s);
        }
    }

    const LocalWarpFitResult fit = fitValidatedLocalWarp(
        width, height, train, validation, 1000.0);
    require(fit.field.accepted, "A smooth synthetic residual field must pass independent validation.");
    require(fit.field.validation_rmse_after_px < fit.field.validation_rmse_before_px,
            "The local displacement field must reduce error on the independent validation set.");
    require(fit.field.max_gradient < 0.35,
            "An accepted local correction field must satisfy the safe gradient limit and must not fold the image.");
    require(std::abs(fit.field.required_minimum_gain_px - (0.35 * 1000.0 / 1920.0)) < 1e-12,
            "The local-warp improvement threshold must be normalized by the working dimension.");

    double dx = 0.0, dy = 0.0;
    sampleLocalWarp(fit.field, 500.0, 300.0, dx, dy);
    require(std::isfinite(dx) && std::isfinite(dy),
            "The sampled displacement must be finite.");

    std::vector<LocalWarpSample> bad_validation = validation;
    for (auto& s : bad_validation) { s.dx += 8.0; s.dy -= 6.0; }
    const LocalWarpFitResult rejected = fitValidatedLocalWarp(
        width, height, train, bad_validation, 1000.0);
    require(!rejected.field.accepted,
            "Reject the displacement field when the validation set is inconsistent with the training set.");

    std::vector<LocalWarpSample> tail_regression_validation = validation;
    for (std::size_t i = 0; i < tail_regression_validation.size(); i += 5) {
        auto& s = tail_regression_validation[i];
        s.dx = -make_dx(s.x, s.y);
        s.dy = -make_dy(s.x, s.y);
    }
    const LocalWarpFitResult tail_rejected = fitValidatedLocalWarp(
        width, height, train, tail_regression_validation, 1000.0);
    require(!tail_rejected.field.accepted,
            "Reject a local correction field that increases tail error on the independent validation set.");
    require(tail_rejected.field.rejection_reason.find("median/P90") != std::string::npos,
            "The tail-error rejection message must state the median/P90 condition on the independent validation set.");

    std::cout << "PASS: local parallax correction is controlled by independent validation, tail-error limits, and fold prevention\n";
    return 0;
}
