#include "stitch_cuda/v1/stage5_homography_policy.hpp"

#include "stitch/config.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <numeric>
#include <random>
#include <vector>

namespace {

bool project(const double h[9], double x, double y, double& output_x, double& output_y) {
    const double z = h[6] * x + h[7] * y + h[8];
    if (std::abs(z) < 1.0e-12) return false;
    output_x = (h[0] * x + h[1] * y + h[2]) / z;
    output_y = (h[3] * x + h[4] * y + h[5]) / z;
    return std::isfinite(output_x) && std::isfinite(output_y);
}

bool check(bool condition, const char* message) {
    if (!condition) std::cerr << "FAIL: " << message << '\n';
    return condition;
}

} // namespace

int main() {
    const double expected_h[9] = {
        1.03, 0.015, 37.0,
        -0.01, 0.98, 21.0,
        0.00008, -0.00004, 1.0
    };

    constexpr int kCount = 24;
    std::vector<stitch::Feature> features_a(kCount);
    std::vector<stitch::Feature> features_b(kCount);
    std::vector<stitch::Match> matches;
    matches.reserve(kCount);

    for (int index = 0; index < kCount; ++index) {
        const double x = 80.0 + (index % 6) * 170.0;
        const double y = 60.0 + (index / 6) * 130.0;
        double u = 0.0;
        double v = 0.0;
        if (!project(expected_h, x, y, u, v)) return 1;

        features_b[static_cast<std::size_t>(index)].keypoint.x = static_cast<float>(x);
        features_b[static_cast<std::size_t>(index)].keypoint.y = static_cast<float>(y);
        features_a[static_cast<std::size_t>(index)].keypoint.x = static_cast<float>(u);
        features_a[static_cast<std::size_t>(index)].keypoint.y = static_cast<float>(v);
        if (index >= 20) {
            features_a[static_cast<std::size_t>(index)].keypoint.x += 180.0f + 7.0f * index;
            features_a[static_cast<std::size_t>(index)].keypoint.y -= 110.0f;
        }
        matches.push_back({index, index, 0.01f * index, 0.1f + 0.001f * index});
    }

    const auto prepared = stitch_cuda::v1::prepareHomographyDataV1(
        features_a, features_b, matches);
    if (!check(prepared.source_b.size() == kCount, "all valid training matches are prepared")) return 2;
    if (!check(prepared.ordered_match_indices.front() == 0 &&
               prepared.ordered_match_indices.back() == kCount - 1,
               "match ordering remains ratio/distance/original-index stable")) return 3;

    // Verify that the host refit helper recovers the known transform from the
    // 20 geometrically consistent correspondences (the final four are outliers).
    std::vector<int> inlier_indices(20);
    std::iota(inlier_indices.begin(), inlier_indices.end(), 0);
    double fitted_h[9]{};
    if (!check(stitch_cuda::v1::fitHomographyNormalizedHostV1(
                   prepared.source_b, prepared.destination_a, inlier_indices, fitted_h),
               "normalized DLT host refit succeeds")) return 4;

    for (const auto& point : std::vector<std::pair<double, double>>{
             {100.0, 100.0}, {500.0, 200.0}, {700.0, 400.0}}) {
        double expected_x = 0.0, expected_y = 0.0;
        double fitted_x = 0.0, fitted_y = 0.0;
        project(expected_h, point.first, point.second, expected_x, expected_y);
        project(fitted_h, point.first, point.second, fitted_x, fitted_y);
        const double error = std::hypot(expected_x - fitted_x, expected_y - fitted_y);
        if (!check(error < 0.05, "normalized DLT projection agrees with ground truth")) return 5;
    }

    // Two schedulers with the V0 seed must generate the same PROSAC-like sample
    // sequence, with four unique indices per iteration.
    std::mt19937 rng_a(stitch::Config::ransac_seed);
    std::mt19937 rng_b(stitch::Config::ransac_seed);
    std::mt19937 v0_reference_rng(stitch::Config::ransac_seed);
    const int growth_iterations = std::max(1, static_cast<int>(std::lround(
        stitch::Config::ransac_max_iterations * stitch::Config::prosac_growth_fraction)));
    for (int iteration = 0; iteration < 32; ++iteration) {
        const auto sample_a = stitch_cuda::v1::makeRansacSampleV1(
            iteration, kCount, prepared.source_b, prepared.destination_a, rng_a);
        const auto sample_b = stitch_cuda::v1::makeRansacSampleV1(
            iteration, kCount, prepared.source_b, prepared.destination_a, rng_b);

        const double growth = std::min(1.0, static_cast<double>(iteration + 1) /
                                                static_cast<double>(growth_iterations));
        const int reference_pool = std::min(kCount, std::max(4, 4 + static_cast<int>(
            std::floor((kCount - 4) * growth))));
        std::uniform_int_distribution<int> reference_pick(0, reference_pool - 1);
        int reference_indices[4]{};
        int selected = 0;
        while (selected < 4) {
            const int candidate = reference_pick(v0_reference_rng);
            bool duplicate = false;
            for (int previous = 0; previous < selected; ++previous)
                duplicate = duplicate || reference_indices[previous] == candidate;
            if (!duplicate) reference_indices[selected++] = candidate;
        }

        if (!check(sample_a.valid == sample_b.valid &&
                   sample_a.pool_size == sample_b.pool_size &&
                   sample_a.pool_size == reference_pool,
                   "sample scheduler matches the V0 PROSAC pool")) return 6;
        for (int slot = 0; slot < 4; ++slot) {
            if (!check(sample_a.indices[slot] == sample_b.indices[slot] &&
                       sample_a.indices[slot] == reference_indices[slot],
                       "sample sequence matches V0's seeded mt19937 draws")) return 7;
            for (int previous = 0; previous < slot; ++previous) {
                if (!check(sample_a.indices[slot] != sample_a.indices[previous],
                           "four-point sample contains unique correspondence indices")) return 8;
            }
        }
    }

    // Finalization consumes the packed inlier mask produced by the CUDA scorer.
    // Mark only the known 20-inlier consensus and verify V0-compatible two-pass
    // refitting and index remapping.
    std::vector<std::uint32_t> mask((kCount + 31U) / 32U, 0U);
    for (int index = 0; index < 20; ++index)
        mask[static_cast<std::size_t>(index / 32)] |= (std::uint32_t{1} << (index % 32));

    stitch::HomographyResult result;
    if (!check(stitch_cuda::v1::finalizeHomographyHostV1(
                   prepared, fitted_h, mask, 4.0, result),
               "two-pass host finalization succeeds")) return 9;
    if (!check(result.inlier_match_indices.size() >= 20,
               "final inlier count preserves the synthetic inlier set")) return 10;
    if (!check(result.rmse < 1.0e-3,
               "final symmetric-transfer RMSE is small")) return 11;

    std::cout << "PASS: Stage 5 host policy prepared " << prepared.source_b.size()
              << " correspondences, generated deterministic samples, refit H(B->A),"
              << " and retained " << result.inlier_match_indices.size()
              << " inliers with RMSE=" << result.rmse << " px.\n";
    return 0;
}
