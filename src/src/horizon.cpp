// Horizon evidence module: detect stable horizontal-line orientation across image bands.
#include "horizon.hpp"
#include "stitch/config.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <vector>

namespace stitch::detail {
namespace {

// -----------------------------------------------------------------------------
// 4) Horizon / line-orientation evidence
// This optional correction is accepted only with sufficient edge support/confidence.
// -----------------------------------------------------------------------------
struct LineBandEstimate {
    bool valid = false;
    double angle_deg = 0.0;
    double confidence = 0.0;
    int edge_count = 0;
};

LineBandEstimate estimateHorizontalLineBand(const std::vector<float>& gray,
                                              int width, int height,
                                              double y_begin, double y_end) {
    LineBandEstimate result;
    const int y0 = std::clamp(static_cast<int>(std::floor(y_begin * height)), 1, height - 2);
    const int y1 = std::clamp(static_cast<int>(std::ceil(y_end * height)), y0 + 1, height - 1);
    std::vector<float> magnitudes;
    magnitudes.reserve(static_cast<std::size_t>(width) * (y1 - y0));
    struct EdgePoint { int x; int y; float weight; };
    std::vector<EdgePoint> candidates;
    candidates.reserve(magnitudes.capacity());

    auto at = [&](int x, int y) -> float {
        return gray[static_cast<std::size_t>(y) * width + x];
    };
    for (int y = y0; y < y1; ++y) {
        for (int x = 1; x < width - 1; ++x) {
            const float gx = -at(x-1,y-1) + at(x+1,y-1)
                           - 2.0f*at(x-1,y) + 2.0f*at(x+1,y)
                           - at(x-1,y+1) + at(x+1,y+1);
            const float gy = -at(x-1,y-1) - 2.0f*at(x,y-1) - at(x+1,y-1)
                           + at(x-1,y+1) + 2.0f*at(x,y+1) + at(x+1,y+1);
            const float mag = std::sqrt(gx*gx + gy*gy);
            if (mag > Config::line_orientation_min_gradient) {
                magnitudes.push_back(mag);
                candidates.push_back({x,y,mag});
            }
        }
    }
    if (magnitudes.size() < Config::line_orientation_min_gradient_samples) return result;
    const std::size_t quantile_index = std::min(magnitudes.size()-1,
        static_cast<std::size_t>(Config::line_orientation_gradient_quantile * static_cast<double>(magnitudes.size())));
    std::nth_element(magnitudes.begin(), magnitudes.begin()+quantile_index, magnitudes.end());
    const float threshold = std::max(Config::line_hough_gradient_floor, magnitudes[quantile_index]);
    candidates.erase(std::remove_if(candidates.begin(), candidates.end(),
        [&](const EdgePoint& p) {
            const float mag = p.weight;
            return mag < threshold;
        }), candidates.end());
    result.edge_count = static_cast<int>(candidates.size());
    if (candidates.size() < Config::line_orientation_min_edge_points) return result;

    constexpr int angle_count = Config::line_hough_angle_count;
    constexpr double angle_min = Config::line_hough_angle_min_deg;
    constexpr double angle_step = Config::line_hough_angle_step_deg;
    const int diagonal = static_cast<int>(std::ceil(std::hypot(width,height))) + 2;
    const int rho_count = 2 * diagonal + 1;
    std::vector<float> accumulator(static_cast<std::size_t>(angle_count) * rho_count, 0.0f);
    std::array<double,angle_count> cosines{}, sines{};
    for (int ti = 0; ti < angle_count; ++ti) {
        const double angle = (angle_min + ti*angle_step) * 3.14159265358979323846 / 180.0;
        cosines[static_cast<std::size_t>(ti)] = std::cos(angle);
        sines[static_cast<std::size_t>(ti)] = std::sin(angle);
    }
    for (const auto& point : candidates) {
        for (int ti = 0; ti < angle_count; ++ti) {
            const int rho = static_cast<int>(std::lround(
                -point.x*sines[static_cast<std::size_t>(ti)] +
                 point.y*cosines[static_cast<std::size_t>(ti)])) + diagonal;
            if (rho < 0 || rho >= rho_count) continue;
            accumulator[static_cast<std::size_t>(ti)*rho_count + rho] += std::min(point.weight,400.0f);
        }
    }

    std::array<double,angle_count> scores{};
    for (int ti = 0; ti < angle_count; ++ti) {
        const std::size_t offset = static_cast<std::size_t>(ti) * rho_count;
        std::vector<float> row(accumulator.begin()+offset, accumulator.begin()+offset+rho_count);
        double score = 0.0;
        for (int peak = 0; peak < Config::line_hough_max_peaks; ++peak) {
            const auto it = std::max_element(row.begin(), row.end());
            if (it == row.end() || *it < Config::line_hough_min_peak_vote) break;
            const int rho = static_cast<int>(it-row.begin());
            score += *it;
            const int left = std::max(0,rho-Config::line_hough_rho_suppression_radius);
            const int right = std::min(rho_count,rho+Config::line_hough_rho_suppression_radius+1);
            std::fill(row.begin()+left,row.begin()+right,0.0f);
        }
        scores[static_cast<std::size_t>(ti)] = score;
    }
    std::array<double,angle_count> sorted_scores = scores;
    std::sort(sorted_scores.begin(), sorted_scores.end());
    const double median_score = sorted_scores[angle_count/2];
    const int best_index = static_cast<int>(std::max_element(scores.begin(),scores.end())-scores.begin());
    const double best_score = scores[static_cast<std::size_t>(best_index)];
    if (median_score <= 1.0 || best_score <= 1.0) return result;
    result.confidence = best_score / median_score;
    if (result.confidence < Config::line_orientation_min_confidence) return result;

    double weighted_angle = 0.0, total_weight = 0.0;
    for (int k = std::max(0,best_index-3); k <= std::min(angle_count-1,best_index+3); ++k) {
        const double w = scores[static_cast<std::size_t>(k)];
        weighted_angle += (angle_min + k*angle_step) * w;
        total_weight += w;
    }
    if (total_weight <= 0.0) return result;
    result.angle_deg = weighted_angle / total_weight;
    result.valid = std::isfinite(result.angle_deg);
    return result;
}

} // namespace

// Estimates dominant horizontal-line roll from gradient/Hough evidence in several vertical image bands.
LineOrientationEstimate estimateHorizontalLineOrientation(const Image& image) {
    LineOrientationEstimate result;
    if (image.empty()) return result;
    const double scale = std::min(1.0,
        static_cast<double>(Config::line_orientation_max_dimension) /
        std::max(image.width,image.height));
    const int width = std::max(64,static_cast<int>(std::lround(image.width*scale)));
    const int height = std::max(64,static_cast<int>(std::lround(image.height*scale)));
    std::vector<float> gray(static_cast<std::size_t>(width)*height,0.0f);
    for (int y = 0; y < height; ++y) {
        const int sy0 = y*image.height/height;
        const int sy1 = std::max(sy0+1,(y+1)*image.height/height);
        for (int x = 0; x < width; ++x) {
            const int sx0 = x*image.width/width;
            const int sx1 = std::max(sx0+1,(x+1)*image.width/width);
            double sum = 0.0;
            std::size_t count = 0;
            for (int sy = sy0; sy < std::min(image.height,sy1); ++sy) {
                for (int sx = sx0; sx < std::min(image.width,sx1); ++sx) {
                    const auto* p = image.pixel(sx,sy);
                    sum += 0.299*p[0] + 0.587*p[1] + 0.114*p[2];
                    ++count;
                }
            }
            gray[static_cast<std::size_t>(y)*width+x] =
                static_cast<float>(sum/std::max<std::size_t>(1,count));
        }
    }

    std::vector<LineBandEstimate> estimates;
    for (const auto& band : Config::line_orientation_bands) {
        const auto estimate = estimateHorizontalLineBand(gray,width,height,band[0],band[1]);
        if (estimate.valid) estimates.push_back(estimate);
    }
    if (estimates.size() < 2) return result;
    std::vector<double> angles, confidences;
    for (const auto& estimate : estimates) {
        angles.push_back(estimate.angle_deg);
        confidences.push_back(estimate.confidence);
        result.edge_count += estimate.edge_count;
    }
    std::sort(angles.begin(),angles.end());
    std::sort(confidences.begin(),confidences.end());
    result.angle_deg = angles[angles.size()/2];
    result.band_spread_deg = angles.back()-angles.front();
    result.confidence = confidences[confidences.size()/2];
    result.reliable = result.band_spread_deg <= Config::line_orientation_max_band_spread_deg &&
                      result.confidence >= Config::line_orientation_min_confidence;
    return result;
}


} // namespace stitch::detail
