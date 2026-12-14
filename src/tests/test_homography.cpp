
#include "stitch/homography.hpp"

#include <algorithm>
#include <cmath>
#include <iostream>
#include <vector>

namespace {
bool project(const stitch::Mat3& h, double x, double y, double& ox, double& oy) {
    const double z = h(2,0)*x + h(2,1)*y + h(2,2);
    if (std::abs(z) < 1e-12) return false;
    ox = (h(0,0)*x + h(0,1)*y + h(0,2)) / z;
    oy = (h(1,0)*x + h(1,1)*y + h(1,2)) / z;
    return true;
}
}

int main() {
    const stitch::Mat3 expected{{1.03, 0.015, 37.0,
                                 -0.01, 0.98, 21.0,
                                 0.00008, -0.00004, 1.0}};
    std::vector<stitch::Feature> a(24), b(24);
    std::vector<stitch::Match> matches;

    for (int i = 0; i < 24; ++i) {
        const double x = 80.0 + (i % 6) * 170.0;
        const double y = 60.0 + (i / 6) * 130.0;
        double u = 0.0, v = 0.0;
        if (!project(expected, x, y, u, v)) return 1;
        b[static_cast<std::size_t>(i)].keypoint.x = static_cast<float>(x);
        b[static_cast<std::size_t>(i)].keypoint.y = static_cast<float>(y);
        a[static_cast<std::size_t>(i)].keypoint.x = static_cast<float>(u);
        a[static_cast<std::size_t>(i)].keypoint.y = static_cast<float>(v);
        if (i >= 20) {
            a[static_cast<std::size_t>(i)].keypoint.x += 180.0f + 7.0f * i;
            a[static_cast<std::size_t>(i)].keypoint.y -= 110.0f;
        }
        matches.push_back({i, i, 10});
    }

    stitch::HomographyResult result;
    if (!stitch::estimateHomographyRansac(a, b, matches, result)) {
        std::cerr << "RANSAC did not recover the Homography from the synthetic data\n";
        return 2;
    }
    if (result.inlier_match_indices.size() < 19 || result.rmse > 1e-3) {
        std::cerr << "The inlier count or RMSE differs from the expected value: "
                  << result.inlier_match_indices.size() << " / " << result.rmse << "\n";
        return 3;
    }

    double max_ground_truth_projection_error = 0.0;
    for (const auto& p : std::vector<std::pair<double,double>>{{100,100},{500,200},{700,400}}) {
        double u0, v0, u1, v1;
        project(expected, p.first, p.second, u0, v0);
        project(result.b_to_a, p.first, p.second, u1, v1);
        const double error = std::hypot(u0-u1, v0-v1);
        max_ground_truth_projection_error = std::max(max_ground_truth_projection_error, error);
        if (error > 0.05) {
            std::cerr << "The estimated transform differs from the known transform: " << error << " px\n";
            return 4;
        }
    }

    std::vector<stitch::Feature> scaled_a = a;
    std::vector<stitch::Feature> scaled_b = b;
    for (auto& feature : scaled_a) {
        feature.keypoint.x *= 2.0f;
        feature.keypoint.y *= 2.0f;
    }
    for (auto& feature : scaled_b) {
        feature.keypoint.x *= 2.0f;
        feature.keypoint.y *= 2.0f;
    }
    stitch::HomographyResult scaled_result;
    if (!stitch::estimateHomographyRansac(scaled_a, scaled_b, matches, scaled_result, 8.0)) {
        std::cerr << "Size-normalized RANSAC failed on synthetic geometry at 2x scale\n";
        return 5;
    }
    if (scaled_result.inlier_match_indices.size() != result.inlier_match_indices.size() ||
        scaled_result.rmse > 1e-3) {
        std::cerr << "Size-normalized RANSAC changed the inlier decision at 2x scale\n";
        return 6;
    }

    std::cout << "PASS: recovered the synthetic Homography at 1x and 2x scales; inlier count="
              << result.inlier_match_indices.size()
              << ", inlier RMSE=" << result.rmse
              << " px, maximum reprojection error on independent validation points against ground truth="
              << max_ground_truth_projection_error << " px\n";
    return 0;
}
