
#include "stitch/homography.hpp"

#include <cmath>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

using namespace stitch;

static void require(bool condition, const std::string& message) {
    if (!condition) throw std::runtime_error(message);
}

static PointCorrespondence makePoint(double bx, double by, bool outlier = false) {
    const double z = 0.00012 * bx - 0.00008 * by + 1.0;
    double ax = (1.02 * bx + 0.03 * by + 31.0) / z;
    double ay = (-0.02 * bx + 0.98 * by + 17.0) / z;
    if (outlier) { ax += 90.0; ay -= 65.0; }
    return {ax, ay, bx, by};
}

int main() {
    try {
        Mat3 h;
        h.v = {1.02, 0.03, 31.0,
               -0.02, 0.98, 17.0,
               0.00012, -0.00008, 1.0};
        std::vector<PointCorrespondence> points;
        for (int y = 0; y < 4; ++y)
            for (int x = 0; x < 5; ++x)
                points.push_back(makePoint(100.0 + 350.0 * x, 80.0 + 280.0 * y, x == 4 && y >= 2));

        const auto summary = evaluateHomographyHoldout(h, points, 4.0);
        require(summary.input_points == 20, "The input-point count must include every supplied validation point.");
        require(summary.valid_points == 20, "Every finite test point must be projected successfully.");
        require(summary.consistent_points == 18, "The two synthetic outliers must be rejected.");
        require(std::abs(summary.consistency_ratio - 0.90) < 1e-12,
                "The consistency-ratio denominator must include the complete unfiltered validation set.");
        require(summary.rmse_px < 1e-8 && summary.p90_px < 1e-8,
                "The symmetric transfer error of consistent pairs must be close to zero.");
        require(summary.raw_p90_px > 4.0, "The raw P90 must reflect the error tail caused by outliers.");

        const auto empty = evaluateHomographyHoldout(h, {}, 4.0);
        require(empty.input_points == 0 && empty.valid_points == 0 && empty.consistency_ratio == 0.0,
                "An empty validation set must return empty statistics.");
        const auto invalid_threshold = evaluateHomographyHoldout(h, points, 0.0);
        require(invalid_threshold.valid_points == 0,
                "A non-positive threshold must not produce inconsistent metrics.");

        std::cout << "PASS: symmetric Homography validation over the full independent validation set\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "TEST FAILURE: " << error.what() << '\n';
        return 1;
    }
}
