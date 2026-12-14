
#include "stitch/resample.hpp"
#include "stitch/homography.hpp"
#include "stitch/config.hpp"

#include <algorithm>
#include <cmath>
#include <iostream>
#include <vector>

namespace {
void require(bool condition, const char* message) {
    if (!condition) {
        std::cerr << "TEST FAILURE: " << message << '\n';
        std::exit(1);
    }
}

bool project(const stitch::Mat3& h, double x, double y, double& ox, double& oy) {
    const double z = h(2,0)*x + h(2,1)*y + h(2,2);
    if (std::abs(z) < 1e-12) return false;
    ox = (h(0,0)*x + h(0,1)*y + h(0,2)) / z;
    oy = (h(1,0)*x + h(1,1)*y + h(1,2)) / z;
    return std::isfinite(ox) && std::isfinite(oy);
}

stitch::Mat3 scaleHomography(const stitch::Mat3& h, double scale) {
    stitch::Mat3 out = h;
    out(0,0) = h(0,0); out(0,1) = h(0,1); out(0,2) = h(0,2) * scale;
    out(1,0) = h(1,0); out(1,1) = h(1,1); out(1,2) = h(1,2) * scale;
    out(2,0) = h(2,0) / scale; out(2,1) = h(2,1) / scale; out(2,2) = h(2,2);
    return out;
}
}

int main() {
    using namespace stitch;

    for (const auto dims : std::vector<std::pair<int,int>>{{1280,720},{1920,1080},{3840,2160}}) {
        const int native_w = dims.first;
        const int native_h = dims.second;
        for (const int working_dim : {1280,1920,2560}) {
            const double scale = static_cast<double>(working_dim) / native_w;
            const int working_w = std::max(1, static_cast<int>(std::lround(native_w * scale)));
            const int working_h = std::max(1, static_cast<int>(std::lround(native_h * scale)));
            for (double x : {-0.5, 0.0, 0.5, native_w * 0.25, native_w * 0.7, native_w - 1.0}) {
                const double w = mapNativeToWorkingCoordinate(x, native_w, working_w);
                const double round_trip = mapWorkingToNativeCoordinate(w, native_w, working_w);
                require(std::abs(round_trip - x) < 0.01,
                        "The mapping between original-image and working-image coordinates must round-trip with error below 0.01 px");
            }
            for (double y : {-0.5, 0.0, 0.5, native_h * 0.25, native_h * 0.7, native_h - 1.0}) {
                const double w = mapNativeToWorkingCoordinate(y, native_h, working_h);
                const double round_trip = mapWorkingToNativeCoordinate(w, native_h, working_h);
                require(std::abs(round_trip - y) < 0.01,
                        "vertical coordinate transform must round-trip below 0.01 px");
            }
        }
    }

    Image block;
    block.width = 2; block.height = 2;
    block.pixels = {0,0,0, 100,100,100, 200,200,200, 255,255,255};
    const Image half = resizeToWorkingDimension(block, 1);
    require(half.width == 1 && half.height == 1 && half.pixels[0] == 139,
            "2:1 bilinear downsample should equal the 2x2 box average");

    Image checker;
    checker.width = 12; checker.height = 12;
    checker.pixels.resize(12 * 12 * 3);
    for (int y = 0; y < 12; ++y) for (int x = 0; x < 12; ++x) {
        const std::uint8_t v = ((x + y) % 2) ? 255 : 0;
        auto* p = checker.pixel(x,y);
        p[0] = p[1] = p[2] = v;
    }
    const Image filtered = resizeToWorkingDimension(checker, 4);
    require(filtered.width == 4 && filtered.height == 4,
            "3:1 resize should return the requested geometry");
    for (std::uint8_t v : filtered.pixels)
        require(v >= 110 && v <= 145,
                "area downsampling should attenuate checkerboard aliasing");

    const Mat3 h1280{{1.012, 0.003, 21.0,
                      -0.002, 0.991, 13.0,
                      1.2e-5, -8.0e-6, 1.0}};
    for (const int native_max : {1280,1920,3840}) {
        const int width = native_max;
        const int height = native_max * 9 / 16;
        const double scale = static_cast<double>(native_max) / 1280.0;
        const Mat3 expected = scaleHomography(h1280, scale);
        std::vector<Feature> a(36), b(36);
        std::vector<Match> matches;
        int index = 0;
        for (int gy = 0; gy < 6; ++gy) {
            for (int gx = 0; gx < 6; ++gx) {
                const double xb = (70.0 + gx * 205.0) * scale;
                const double yb = (45.0 + gy * 95.0) * scale;
                double xa = 0.0, ya = 0.0;
                require(project(expected, xb, yb, xa, ya), "The known Homography must project the synthetic point");
                b[static_cast<std::size_t>(index)].keypoint.x = static_cast<float>(xb);
                b[static_cast<std::size_t>(index)].keypoint.y = static_cast<float>(yb);
                a[static_cast<std::size_t>(index)].keypoint.x = static_cast<float>(xa);
                a[static_cast<std::size_t>(index)].keypoint.y = static_cast<float>(ya);
                matches.push_back({index,index,0.1f});
                ++index;
            }
        }
        for (const int working_dimension : {1280,1920,2560}) {
            HomographyResult estimate;
            const double threshold = scaleReferencePixelThreshold(
                Config::ransac_reprojection_threshold_reference_px,
                native_max, working_dimension);
            require(estimateHomographyRansac(a,b,matches,estimate,threshold),
                    "synthetic known homography should estimate for every D_w/native-scale combination");
            require(estimate.inlier_match_indices.size() == matches.size(),
                    "All exact synthetic coordinate pairs must remain inliers at every scale.");
            for (const auto& point : std::vector<std::pair<double,double>>{
                     {90.0*scale,80.0*scale},{500.0*scale,260.0*scale},{1000.0*scale,600.0*scale}}) {
                double ex=0,ey=0,ax=0,ay=0;
                require(project(expected,point.first,point.second,ex,ey), "Expected test projection to be valid");
                require(project(estimate.b_to_a,point.first,point.second,ax,ay), "The estimated projection must be valid");
                const double normalized_error = std::hypot(ex-ax,ey-ay) / native_max;
                require(normalized_error < 1e-7,
                        "Normalized Homography error must remain invariant to original-image size and working dimension.");
            }
            require(estimate.rmse / native_max < 1e-6,
                    "normalized RANSAC RMSE should remain small across D_w/native scale");
            const double gain = localWarpMinimumGainThresholdPx(native_max, working_dimension);
            require(std::abs(gain / native_max - 0.35 / working_dimension) < 1e-12,
                    "The local-warp improvement threshold must be normalized by the working dimension.");
        }
    }

    std::cout << "PASS: coordinate round trips, 2:1/3:1 resizing, and Homography scale invariance at 1280/1920/3840 image sizes with 1280/1920/2560 working dimensions\n";
    return 0;
}
