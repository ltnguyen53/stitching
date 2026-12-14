// Warp/blend stage overview (this is intentionally the largest implementation unit):
// - validate and compare the planar Homography and spherical-camera candidates;
// - project source pixels into a common canvas and maintain a validity mask per image;
// - optionally apply a separately validated local residual displacement field;
// - estimate overlap exposure gain, build a parallax-risk map, and find a low-cost seam;
// - use multi-band blending in a seam-local patch, then crop to the valid-content bounds.
// Validity masks are essential: black pixels outside a warped image are not image content.

#include "stitch/warp_blend.hpp"
#include "stitch/model_selection.hpp"
#include "stitch/config.hpp"
#include "stitch/camera_validation.hpp"
#include "stitch/parallax_seam.hpp"
#include "stitch/local_warp.hpp"
#include "blending.hpp"
#include "horizon.hpp"
#include "camera_calibration.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <vector>


namespace stitch {
namespace {

// Multiplies two 3x3 matrices used by camera calibration and rotation composition.
Mat3 multiply(const Mat3& a, const Mat3& b) {
    Mat3 c;
    c.v.fill(0.0);
    for (int r = 0; r < 3; ++r)
        for (int k = 0; k < 3; ++k)
            for (int col = 0; col < 3; ++col)
                c(r, col) += a(r, k) * b(k, col);
    return c;
}

// Computes a guarded 3x3 inverse and rejects near-singular determinants.
bool invert3x3(const Mat3& m, Mat3& inv) {
    const double a=m(0,0), b=m(0,1), c=m(0,2);
    const double d=m(1,0), e=m(1,1), f=m(1,2);
    const double g=m(2,0), h=m(2,1), i=m(2,2);
    const double det=a*(e*i-f*h)-b*(d*i-f*g)+c*(d*h-e*g);
    if (!std::isfinite(det) || std::abs(det) < 1e-12) return false;
    const double s=1.0/det;
    inv.v={(e*i-f*h)*s,(c*h-b*i)*s,(b*f-c*e)*s,
           (f*g-d*i)*s,(a*i-c*g)*s,(c*d-a*f)*s,
           (d*h-e*g)*s,(b*g-a*h)*s,(a*e-b*d)*s};
    return true;
}

// Applies homogeneous projection and returns false for points at infinity or non-finite coordinates.
bool transform(const Mat3& h, double x, double y, double& sx, double& sy) {
    const double z = h(2,0)*x + h(2,1)*y + h(2,2);
    if (!std::isfinite(z) || std::abs(z) < 1e-12) return false;
    sx = (h(0,0)*x + h(0,1)*y + h(0,2)) / z;
    sy = (h(1,0)*x + h(1,1)*y + h(1,2)) / z;
    return std::isfinite(sx) && std::isfinite(sy);
}

// Samples RGB at a fractional source coordinate using bilinear interpolation.
std::array<double, 3> bilinearRgb(const Image& image, double x, double y) {
    const int x0 = std::clamp(static_cast<int>(std::floor(x)), 0, image.width - 1);
    const int y0 = std::clamp(static_cast<int>(std::floor(y)), 0, image.height - 1);
    const int x1 = std::min(x0 + 1, image.width - 1);
    const int y1 = std::min(y0 + 1, image.height - 1);
    const double ax = x - x0;
    const double ay = y - y0;
    std::array<double, 3> out{};
    for (int c = 0; c < 3; ++c) {
        const double p00 = image.pixel(x0,y0)[c];
        const double p10 = image.pixel(x1,y0)[c];
        const double p01 = image.pixel(x0,y1)[c];
        const double p11 = image.pixel(x1,y1)[c];
        out[c] = (1-ay)*((1-ax)*p00 + ax*p10) + ay*((1-ax)*p01 + ax*p11);
    }
    return out;
}



// -----------------------------------------------------------------------------
// 1) Float buffers, coordinate transforms, and sampling primitives
// These helpers keep intermediate image math independent of JPEG byte storage.
// -----------------------------------------------------------------------------
// Estimate brightness correction from pixels valid in both warped layers. Sparse overlap
// samples are used; very dark/bright pixels and strong colour disagreements are excluded
// because they are unreliable exposure comparisons. A robust central statistic limits
// the influence of moving objects and local outliers.
float robustLumaGain(const Image& a, const Image& b,
                     const std::vector<std::uint8_t>& valid_a,
                     const std::vector<std::uint8_t>& valid_b,
                     int width, int height) {
    std::vector<float> ratios;
    ratios.reserve(static_cast<std::size_t>(width) * height / 64);
    for (int y = 2; y < height; y += 6) {
        for (int x = 2; x < width; x += 6) {
            const std::size_t i = static_cast<std::size_t>(y) * width + x;
            if (!valid_a[i] || !valid_b[i]) continue;
            const auto* pa = a.pixel(x, y);
            const auto* pb = b.pixel(x, y);
            const float la = 0.299f*pa[0] + 0.587f*pa[1] + 0.114f*pa[2];
            const float lb = 0.299f*pb[0] + 0.587f*pb[1] + 0.114f*pb[2];
            if (la < 25.0f || la > 230.0f || lb < 25.0f || lb > 230.0f) continue;
            const float colour_distance = (std::abs(int(pa[0])-int(pb[0])) +
                                           std::abs(int(pa[1])-int(pb[1])) +
                                           std::abs(int(pa[2])-int(pb[2]))) / 3.0f;
            if (colour_distance > 32.0f) continue;
            ratios.push_back(la / std::max(lb, 1.0f));
        }
    }
    if (ratios.size() < 64) return 1.0f;
    const auto middle = ratios.begin() + static_cast<std::ptrdiff_t>(ratios.size()/2);
    std::nth_element(ratios.begin(), middle, ratios.end());
    return std::clamp(*middle, 0.97f, 1.03f);
}

// Applies a bounded luminance gain only to pixels marked valid by the corresponding warp mask.
void applyLumaGain(Image& image, const std::vector<std::uint8_t>& mask, float gain) {
    if (std::abs(gain - 1.0f) < 1e-4f) return;
    for (std::size_t i = 0; i < mask.size(); ++i) {
        if (!mask[i]) continue;
        for (int c = 0; c < 3; ++c) {
            const std::size_t j = i * 3 + static_cast<std::size_t>(c);
            image.pixels[j] = static_cast<std::uint8_t>(std::clamp(
                std::lround(image.pixels[j] * gain), 0L, 255L));
        }
    }
}

// Computes grayscale intensity and spatial gradients used by seam-cost and parallax analysis.
void gradientsGray(const Image& image, std::vector<float>& gray,
                   std::vector<float>& gx, std::vector<float>& gy) {
    const int w = image.width, h = image.height;
    const std::size_t n = static_cast<std::size_t>(w) * h;
    gray.resize(n); gx.assign(n, 0.0f); gy.assign(n, 0.0f);
    for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
            const auto* p = image.pixel(x,y);
            gray[static_cast<std::size_t>(y)*w+x] =
                0.299f*p[0] + 0.587f*p[1] + 0.114f*p[2];
        }
    }
    for (int y = 1; y < h-1; ++y) {
        for (int x = 1; x < w-1; ++x) {
            const std::size_t i = static_cast<std::size_t>(y)*w+x;
            gx[i] = 0.5f * (gray[i+1] - gray[i-1]);
            gy[i] = 0.5f * (gray[i+w] - gray[i-w]);
        }
    }
}

// -----------------------------------------------------------------------------
// 2) Exposure estimation and seam search
// Seam costs combine appearance, gradients, valid overlap, and parallax risk.
// -----------------------------------------------------------------------------
struct SeamPathDiagnostics {
    std::size_t valid_overlap_rows = 0;
    std::size_t invalid_rows = 0;
    double mean_color_difference = 0.0;
};

// Dynamic-programming seam: per-pixel color/gradient/validity/parallax costs are accumulated
// row by row, then backtracked to obtain one seam x-coordinate for each canvas row.
// Find a top-to-bottom low-cost seam through the overlap using dynamic programming.
// Per-pixel cost combines image disagreement/gradient and parallax risk. Each row stores
// the cheapest predecessor from the previous row; backtracking from the cheapest final
// position reconstructs one seam x-coordinate per row.
std::vector<int> findVerticalSeam(const Image& a, const Image& b,
                                  const std::vector<std::uint8_t>& valid_a,
                                  const std::vector<std::uint8_t>& valid_b,
                                  int width, int height,
                                  const std::vector<float>& parallax_risk,
                                  SeamPathDiagnostics* seam_diagnostics = nullptr) {
    int min_x = width, max_x = -1, min_y = height, max_y = -1;
    std::vector<int> row_min(static_cast<std::size_t>(height), width);
    std::vector<int> row_max(static_cast<std::size_t>(height), -1);
    for (int y = 0; y < height; ++y) {
        for (int x = 0; x < width; ++x) {
            const std::size_t i = static_cast<std::size_t>(y)*width+x;
            if (valid_a[i] && valid_b[i]) {
                row_min[static_cast<std::size_t>(y)] = std::min(row_min[static_cast<std::size_t>(y)], x);
                row_max[static_cast<std::size_t>(y)] = std::max(row_max[static_cast<std::size_t>(y)], x);
                min_x = std::min(min_x,x); max_x = std::max(max_x,x);
                min_y = std::min(min_y,y); max_y = std::max(max_y,y);
            }
        }
    }
    std::vector<int> seam(static_cast<std::size_t>(height), width/2);
    if (max_x < min_x || max_y - min_y < 8) return seam;

    std::vector<float> ga, gxa, gya, gb, gxb, gyb;
    gradientsGray(a, ga, gxa, gya);
    gradientsGray(b, gb, gxb, gyb);

    const int roi_w = max_x - min_x + 1;
    const int roi_h = max_y - min_y + 1;
    const double inf = std::numeric_limits<double>::infinity();
    std::vector<double> previous(static_cast<std::size_t>(roi_w), inf);
    std::vector<double> current(static_cast<std::size_t>(roi_w), inf);
    std::vector<std::int8_t> back(static_cast<std::size_t>(roi_w) * roi_h, 0);

    auto energyAt = [&](int x, int y) {
        const std::size_t i = static_cast<std::size_t>(y)*width+x;
        if (!valid_a[i] || !valid_b[i]) return Config::seam_invalid_overlap_penalty;
        const auto* pa = a.pixel(x,y);
        const auto* pb = b.pixel(x,y);
        const double colour = (std::abs(static_cast<int>(pa[0])-static_cast<int>(pb[0])) +
                               std::abs(static_cast<int>(pa[1])-static_cast<int>(pb[1])) +
                               std::abs(static_cast<int>(pa[2])-static_cast<int>(pb[2]))) / 3.0;
        const double grad_diff = std::abs(gxa[i]-gxb[i]) + std::abs(gya[i]-gyb[i]);
        const double edge = std::abs(gxa[i]) + std::abs(gya[i]) +
                            std::abs(gxb[i]) + std::abs(gyb[i]);
        const int distance_to_edge = std::min(x-row_min[static_cast<std::size_t>(y)],
                                               row_max[static_cast<std::size_t>(y)]-x);
        const double boundary_penalty = 8.0 / (distance_to_edge + 4.0);
        const double parallax_penalty =
            (parallax_risk.size() == static_cast<std::size_t>(width) * height)
                ? Config::seam_parallax_energy_weight *
                    std::clamp(static_cast<double>(parallax_risk[i]), 0.0, 1.0)
                : 0.0;
        return colour + 0.22*grad_diff + 0.018*edge + boundary_penalty +
               parallax_penalty;
    };

    for (int ry = 0; ry < roi_h; ++ry) {
        const int y = min_y + ry;
        std::fill(current.begin(), current.end(), inf);
        const int row_l = row_min[static_cast<std::size_t>(y)];
        const int row_r = row_max[static_cast<std::size_t>(y)];
        if (row_r < row_l) {
            current = previous;
            if (ry > 0) {
                for (int rx = 0; rx < roi_w; ++rx)
                    back[static_cast<std::size_t>(ry)*roi_w+rx] = 0;
            }
            previous.swap(current);
            continue;
        }

        for (int x = row_l; x <= row_r; ++x) {
            const int rx = x - min_x;
            const std::size_t pixel_index = static_cast<std::size_t>(y) * width + x;
            if (!valid_a[pixel_index] || !valid_b[pixel_index]) continue;
            const double energy = energyAt(x,y);
            if (ry == 0) {
                current[static_cast<std::size_t>(rx)] = energy;
                continue;
            }
            double best_cost = inf;
            int best_dx = 0;
            constexpr int max_step = 2;
            for (int dx = -max_step; dx <= max_step; ++dx) {
                const int px = rx + dx;
                if (px < 0 || px >= roi_w) continue;
                const double step_cost = 0.20 * std::abs(dx);
                const double candidate = previous[static_cast<std::size_t>(px)] + step_cost;
                if (candidate < best_cost) { best_cost = candidate; best_dx = dx; }
            }
            if (std::isfinite(best_cost)) {
                current[static_cast<std::size_t>(rx)] = energy + best_cost;
                back[static_cast<std::size_t>(ry)*roi_w+rx] = static_cast<std::int8_t>(best_dx);
            }
        }
        previous.swap(current);
    }

    int end_rx = 0;
    for (int rx = 1; rx < roi_w; ++rx)
        if (previous[static_cast<std::size_t>(rx)] < previous[static_cast<std::size_t>(end_rx)]) end_rx = rx;
    if (!std::isfinite(previous[static_cast<std::size_t>(end_rx)])) return seam;

    int rx = end_rx;
    for (int ry = roi_h - 1; ry >= 0; --ry) {
        const int y = min_y + ry;
        seam[static_cast<std::size_t>(y)] = min_x + rx;
        if (ry > 0) {
            const int dx = back[static_cast<std::size_t>(ry)*roi_w+rx];
            rx = std::clamp(rx + dx, 0, roi_w - 1);
        }
    }
    for (int y = 0; y < min_y; ++y) seam[static_cast<std::size_t>(y)] = seam[static_cast<std::size_t>(min_y)];
    for (int y = max_y+1; y < height; ++y) seam[static_cast<std::size_t>(y)] = seam[static_cast<std::size_t>(max_y)];

    std::vector<int> smoothed = seam;
    for (int y = min_y+2; y <= max_y-2; ++y) {
        std::array<int,5> values{};
        for (int k = -2; k <= 2; ++k) values[static_cast<std::size_t>(k+2)] = seam[static_cast<std::size_t>(y+k)];
        std::sort(values.begin(), values.end());
        smoothed[static_cast<std::size_t>(y)] = values[2];
    }
    if (seam_diagnostics) {
        double colour_sum = 0.0;
        std::size_t measured = 0;
        for (int y = min_y; y <= max_y; ++y) {
            const int x = std::clamp(smoothed[static_cast<std::size_t>(y)], 0, width - 1);
            const std::size_t i = static_cast<std::size_t>(y) * width + x;
            if (!valid_a[i] || !valid_b[i]) {
                ++seam_diagnostics->invalid_rows;
                continue;
            }
            ++seam_diagnostics->valid_overlap_rows;
            const auto* pa = a.pixel(x, y);
            const auto* pb = b.pixel(x, y);
            colour_sum += (std::abs(static_cast<int>(pa[0]) - static_cast<int>(pb[0])) +
                           std::abs(static_cast<int>(pa[1]) - static_cast<int>(pb[1])) +
                           std::abs(static_cast<int>(pa[2]) - static_cast<int>(pb[2]))) / 3.0;
            ++measured;
        }
        if (measured > 0) {
            seam_diagnostics->mean_color_difference = colour_sum / measured;
        }
    }
    return smoothed;
}

// Finds the smallest axis-aligned rectangle containing valid pixels and optionally counts them.
Rect validContentBounds(const std::vector<std::uint8_t>& mask, int width, int height,
                        std::size_t* valid_pixel_count = nullptr) {
    int min_x = width;
    int min_y = height;
    int max_x = -1;
    int max_y = -1;
    std::size_t count = 0;

    for (int y = 0; y < height; ++y) {
        const std::size_t row = static_cast<std::size_t>(y) * width;
        for (int x = 0; x < width; ++x) {
            if (mask[row + static_cast<std::size_t>(x)] == 0) continue;
            ++count;
            min_x = std::min(min_x, x);
            min_y = std::min(min_y, y);
            max_x = std::max(max_x, x);
            max_y = std::max(max_y, y);
        }
    }
    if (valid_pixel_count) *valid_pixel_count = count;

    if (max_x < min_x || max_y < min_y) return {0, 0, width, height};

    return {min_x, min_y, max_x - min_x + 1, max_y - min_y + 1};
}

// Blends a narrow patch around the seam with Gaussian/Laplacian pyramids. Restricting the
// patch avoids paying full-canvas pyramid cost when only the overlap boundary needs blending.
struct SphericalModel {
    double focal = 0.0;
    Mat3 camera_a;
    Mat3 camera_b;
    double theta_min = 0.0;
    double theta_max = 0.0;
    double phi_min = 0.0;
    double phi_max = 0.0;
    int width = 0;
    int height = 0;
};

Mat3 transpose3x3(const Mat3& matrix) {
    Mat3 transposed;
    for (int row = 0; row < 3; ++row)
        for (int column = 0; column < 3; ++column)
            transposed(row, column) = matrix(column, row);
    return transposed;
}

double determinant3x3(const Mat3& matrix) {
    return matrix(0,0)*(matrix(1,1)*matrix(2,2)-matrix(1,2)*matrix(2,1))
         - matrix(0,1)*(matrix(1,0)*matrix(2,2)-matrix(1,2)*matrix(2,0))
         + matrix(0,2)*(matrix(1,0)*matrix(2,1)-matrix(1,1)*matrix(2,0));
}

double frobeniusNorm(const Mat3& matrix) {
    double sum = 0.0;
    for (double value : matrix.v) sum += value * value;
    return std::sqrt(sum);
}

// Projects a near-rotation matrix onto SO(3) so camera orientation remains physically valid.
bool projectToNearestRotation(const Mat3& input, Mat3& rotation);

// Converts roll/pitch/yaw Euler angles into a composed 3D rotation matrix.
Mat3 rotationFromEuler(double rx, double ry, double rz) {
    const double sx=std::sin(rx), cx=std::cos(rx);
    const double sy=std::sin(ry), cy=std::cos(ry);
    const double sz=std::sin(rz), cz=std::cos(rz);
    Mat3 rxm, rym, rzm;
    rxm.v={1,0,0, 0,cx,-sx, 0,sx,cx};
    rym.v={cy,0,sy, 0,1,0, -sy,0,cy};
    rzm.v={cz,-sz,0, sz,cz,0, 0,0,1};
    return multiply(rzm,multiply(rym,rxm));
}

// Extracts Euler angles from a rotation matrix with clamping near numerical limits.
std::array<double,3> eulerFromRotation(const Mat3& r) {
    const double ry=std::asin(std::clamp(-r(2,0),-1.0,1.0));
    const double cy=std::cos(ry);
    double rx=0.0, rz=0.0;
    if (std::abs(cy)>1e-8) { rx=std::atan2(r(2,1),r(2,2)); rz=std::atan2(r(1,0),r(0,0)); }
    else rx=std::atan2(-r(1,2),r(1,1));
    return {rx,ry,rz};
}

// Solves a 4x4 linear system with pivoting; returns false when the system is singular.
bool solve4x4(double a[4][4], double b[4], double x[4]) {
    double m[4][5]{};
    for (int r=0;r<4;++r) { for(int c=0;c<4;++c)m[r][c]=a[r][c]; m[r][4]=b[r]; }
    for (int c=0;c<4;++c) {
        int pivot=c;
        for(int r=c+1;r<4;++r) if(std::abs(m[r][c])>std::abs(m[pivot][c]))pivot=r;
        if(std::abs(m[pivot][c])<1e-12)return false;
        if(pivot!=c)for(int k=c;k<5;++k)std::swap(m[c][k],m[pivot][k]);
        const double div=m[c][c]; for(int k=c;k<5;++k)m[c][k]/=div;
        for(int r=0;r<4;++r)if(r!=c){const double f=m[r][c];for(int k=c;k<5;++k)m[r][k]-=f*m[c][k];}
    }
    for(int i=0;i<4;++i)x[i]=m[i][4];
    return true;
}

struct CameraFitResult {
    Mat3 rotation;
    double focal=0.0;
    double trimmed_rmse=std::numeric_limits<double>::infinity();
    double median_error=std::numeric_limits<double>::infinity();
    double objective=std::numeric_limits<double>::infinity();
    double initial_rmse=std::numeric_limits<double>::infinity();
    double homography_focal_prior=0.0;
    double homography_focal_constraint=std::numeric_limits<double>::infinity();
    double validation_rmse=std::numeric_limits<double>::infinity();
    double validation_median=std::numeric_limits<double>::infinity();
    double selection_objective=std::numeric_limits<double>::infinity();
    std::size_t validation_points=0;
    std::size_t valid_points=0;
    int iterations=0;
    bool lm_converged=false;
    bool focal_at_search_bound=false;
    double focal_search_min_px=0.0;
    double focal_search_max_px=0.0;
    std::string focal_search_bound_side="none";
    double lm_final_gradient_inf_norm=0.0;
    double lm_final_step_norm=0.0;
    double lm_final_lambda=0.0;
    double lm_final_relative_improvement=0.0;
    std::string lm_termination_reason="not_run";
    bool valid=false;
    std::string reason="The spherical-camera fit has not been initialized.";
};

// Maps a normalized camera ray through the spherical projection and rejects points behind the camera.
bool projectCameraPointNormalized(const std::array<double,4>& p,
                                  int width_a,int height_a,int width_b,int height_b,
                                  double coordinate_scale,
                                  const PointCorrespondence& pair,
                                  double& x_normalized,double& y_normalized) {
    const double focal_normalized=std::exp(p[3]);
    if(!std::isfinite(focal_normalized)||focal_normalized<0.05||focal_normalized>30.0||
       !std::isfinite(coordinate_scale)||coordinate_scale<=0.0)return false;
    const Mat3 r=rotationFromEuler(p[0],p[1],p[2]);
    const double cxb=(width_b-1)*0.5/coordinate_scale;
    const double cyb=(height_b-1)*0.5/coordinate_scale;
    const double cxa=(width_a-1)*0.5/coordinate_scale;
    const double cya=(height_a-1)*0.5/coordinate_scale;
    const double vx=(pair.bx/coordinate_scale-cxb)/focal_normalized;
    const double vy=(pair.by/coordinate_scale-cyb)/focal_normalized;
    const double X=r(0,0)*vx+r(0,1)*vy+r(0,2);
    const double Y=r(1,0)*vx+r(1,1)*vy+r(1,2);
    const double Z=r(2,0)*vx+r(2,1)*vy+r(2,2);
    if(!std::isfinite(Z)||Z<1e-5)return false;
    x_normalized=focal_normalized*X/Z+cxa;
    y_normalized=focal_normalized*Y/Z+cya;
    return std::isfinite(x_normalized)&&std::isfinite(y_normalized);
}

struct CameraObjectiveResult {
    double cost=std::numeric_limits<double>::infinity();
    std::size_t valid_points=0;
    std::vector<double> errors_px;
};

CameraObjectiveResult robustCameraObjective(const std::array<double,4>& p,
                                             int wa,int ha,int wb,int hb,
                                             double coordinate_scale, int working_dimension,
                                             const std::vector<PointCorrespondence>& points,
                                             bool collect_errors=false) {
    CameraObjectiveResult result;
    if(points.empty()||coordinate_scale<=0.0)return result;
    const double huber = cameraHuberDeltaNormalized(working_dimension);
    const double invalid_penalty=8.0*huber;
    double cost=0.0;
    if(collect_errors)result.errors_px.reserve(points.size());
    for(const auto& pair:points){
        double x=0.0,y=0.0;
        if(!projectCameraPointNormalized(p,wa,ha,wb,hb,coordinate_scale,pair,x,y)){
            cost+=invalid_penalty;
            if(collect_errors)result.errors_px.push_back(std::numeric_limits<double>::infinity());
            continue;
        }
        const double dx=x-pair.ax/coordinate_scale;
        const double dy=y-pair.ay/coordinate_scale;
        const double e=std::hypot(dx,dy);
        if(!std::isfinite(e)){
            cost+=invalid_penalty;
            if(collect_errors)result.errors_px.push_back(std::numeric_limits<double>::infinity());
            continue;
        }
        ++result.valid_points;
        cost+=(e<=huber?0.5*e*e:huber*(e-0.5*huber));
        if(collect_errors)result.errors_px.push_back(e*coordinate_scale);
    }
    result.cost=cost/static_cast<double>(points.size());
    return result;
}


// Solves a 3x3 linear system with pivoting for small camera-geometry subproblems.
bool solve3x3(double a[3][3], double b[3], double x[3]) {
    double m[3][4]{};
    for (int r=0;r<3;++r) {
        for (int c=0;c<3;++c) m[r][c]=a[r][c];
        m[r][3]=b[r];
    }
    for (int c=0;c<3;++c) {
        int pivot=c;
        for (int r=c+1;r<3;++r)
            if (std::abs(m[r][c])>std::abs(m[pivot][c])) pivot=r;
        if (std::abs(m[pivot][c])<1e-12) return false;
        if (pivot!=c) for (int k=c;k<4;++k) std::swap(m[c][k],m[pivot][k]);
        const double divisor=m[c][c];
        for (int k=c;k<4;++k) m[c][k]/=divisor;
        for (int r=0;r<3;++r) if (r!=c) {
            const double factor=m[r][c];
            for (int k=c;k<4;++k) m[r][k]-=factor*m[c][k];
        }
    }
    for (int i=0;i<3;++i) x[i]=m[i][3];
    return true;
}

// Refines camera parameters while holding roll fixed; robust residual weighting limits outlier influence.
bool refineCameraWithFixedRoll(std::array<double,4>& parameters,
                               int wa,int ha,int wb,int hb,double scale,
                               int working_dimension, double focal_min_ratio, double focal_max_ratio,
                               const std::vector<PointCorrespondence>& points,
                               int& iterations) {
    constexpr std::array<int,3> active{{0,1,3}};
    double lambda=1e-3;
    CameraObjectiveResult current=robustCameraObjective(
        parameters,wa,ha,wb,hb,scale,working_dimension,points,false);
    if (!std::isfinite(current.cost)) return false;
    iterations=0;
    for (int iteration=0;iteration<80;++iteration) {
        iterations=iteration+1;
        double normal[3][3]{},gradient[3]{};
        std::size_t valid=0;
        const double huber = cameraHuberDeltaNormalized(working_dimension);
        for (const auto& pair:points) {
            double px=0.0,py=0.0;
            if (!projectCameraPointNormalized(parameters,wa,ha,wb,hb,scale,pair,px,py)) continue;
            const double rx=px-pair.ax/scale, ry=py-pair.ay/scale;
            const double error=std::hypot(rx,ry);
            const double weight=(error<=huber || error<1e-15)?1.0:huber/error;
            double jx[3]{},jy[3]{};
            for (int j=0;j<3;++j) {
                auto perturbed=parameters;
                const int k=active[static_cast<std::size_t>(j)];
                const double step=(k==3)?1e-5:1e-6;
                perturbed[static_cast<std::size_t>(k)]+=step;
                double qx=0.0,qy=0.0;
                if (projectCameraPointNormalized(perturbed,wa,ha,wb,hb,scale,pair,qx,qy)) {
                    jx[j]=(qx-px)/step;
                    jy[j]=(qy-py)/step;
                }
            }
            ++valid;
            for (int r=0;r<3;++r) {
                gradient[r]+=weight*(jx[r]*rx+jy[r]*ry);
                for (int c=0;c<3;++c)
                    normal[r][c]+=weight*(jx[r]*jx[c]+jy[r]*jy[c]);
            }
        }
        if (valid<Config::camera_min_fit_points) return false;
        for (int i=0;i<3;++i) normal[i][i]+=lambda*(normal[i][i]+1.0);
        double rhs[3]{},delta[3]{};
        for (int i=0;i<3;++i) rhs[i]=-gradient[i];
        if (!solve3x3(normal,rhs,delta)) return false;
        auto candidate=parameters;
        double delta_norm=0.0;
        for (int j=0;j<3;++j) {
            const int k=active[static_cast<std::size_t>(j)];
            candidate[static_cast<std::size_t>(k)]+=delta[j];
            delta_norm+=delta[j]*delta[j];
        }
        candidate[3]=std::clamp(candidate[3],std::log(focal_min_ratio),std::log(focal_max_ratio));
        candidate[0]=std::clamp(candidate[0],-1.3,1.3);
        candidate[1]=std::clamp(candidate[1],-1.3,1.3);
        const CameraObjectiveResult next=robustCameraObjective(
            candidate,wa,ha,wb,hb,scale,working_dimension,points,false);
        const double valid_fraction=static_cast<double>(next.valid_points)/points.size();
        if (next.cost<current.cost &&
            valid_fraction>=Config::camera_min_valid_projection_fraction) {
            const double improvement=current.cost-next.cost;
            parameters=candidate;
            current=next;
            lambda=std::max(1e-9,lambda*0.3);
            if (delta_norm<1e-14 || improvement<1e-12) break;
        } else {
            lambda=std::min(1e10,lambda*10.0);
            if (lambda>=1e9) break;
        }
    }
    return std::isfinite(current.cost);
}

// Optimizes camera rotations and focal length against robust reprojection residuals. The
// focal parameter is represented in log-space so the optimizer cannot propose f <= 0.
// Optimize spherical-camera parameters against selected correspondences. The robust
// reprojection objective limits the influence of mismatches. Damped least-squares
// (Levenberg-Marquardt) proposes parameter updates; steps are accepted only when the
// objective decreases and camera constraints remain valid. Independent gates decide later
// whether the fitted candidate is safe to use for rendering.
CameraFitResult optimizeCameraRotation(const Mat3& h,int wa,int ha,int wb,int hb,
                                       const std::vector<PointCorrespondence>& points,
                                       const std::vector<PointCorrespondence>& validation_points,
                                       int working_dimension) {
    CameraFitResult best;
    if(points.size()<Config::camera_min_fit_points){
        best.reason="Not enough correspondences for spherical-camera fitting; at least " +
                    std::to_string(Config::camera_min_fit_points) + ")";
        return best;
    }
    const double scale=static_cast<double>(std::max({wa,ha,wb,hb}));
    const detail::HomographyFocalPrior focal_prior =
        detail::estimateHomographyFocalPrior(h, wa, ha, wb, hb);
    const double prior_ratio = focal_prior.valid ? focal_prior.focal_px/scale : 1.6;
    const double focal_min_ratio = Config::use_homography_focal_prior
        ? std::max(0.35, prior_ratio*Config::camera_focal_prior_min_ratio) : 0.35;
    const double focal_max_ratio = Config::use_homography_focal_prior
        ? std::min(12.0, prior_ratio*Config::camera_focal_prior_max_ratio) : 12.0;
    const double bounded_minlog=std::log(focal_min_ratio);
    const double bounded_maxlog=std::log(focal_max_ratio);
    const std::array<double,5> focal_seed_multipliers{{0.82,0.92,1.0,1.10,1.22}};
    bool had_valid_seed=false;
    std::string last_reason="All initial focal-length values are degenerate.";

    for(double focal_multiplier:focal_seed_multipliers){
        const double focal_ratio=std::clamp(prior_ratio*focal_multiplier,
                                            focal_min_ratio,focal_max_ratio);
        const double f0=focal_ratio*scale;
        Mat3 approx;
        const double constraint = detail::homographyRotationConstraintError(
            h, f0, wa, ha, wb, hb, &approx);
        if(!std::isfinite(constraint)){
            last_reason="Homography cannot initialize a valid rotation at focal length="+
                        std::to_string(f0);
            continue;
        }
        Mat3 r0;
        if(!projectToNearestRotation(approx,r0)){
            last_reason="Polar projection during spherical-camera initialization failed.";
            continue;
        }
        const auto angles=eulerFromRotation(r0);
        std::array<double,4> p{angles[0],angles[1],angles[2],std::log(focal_ratio)};
        p[3]=std::clamp(p[3],bounded_minlog,bounded_maxlog);
        double lambda=1e-3;
        CameraObjectiveResult initial=robustCameraObjective(
            p,wa,ha,wb,hb,scale,working_dimension,points,true);
        if(!std::isfinite(initial.cost)){
            last_reason="The initial spherical-camera objective value is not finite.";
            continue;
        }
        if(static_cast<double>(initial.valid_points)/points.size()<
           Config::camera_min_valid_projection_fraction){
            last_reason="Too many selected points project behind the camera during initialization.";
            continue;
        }
        had_valid_seed=true;
        double objective=initial.cost;
        int used_iterations=0;
        bool lm_converged=false;
        std::string lm_termination_reason="max_iterations";
        double final_gradient_inf_norm=std::numeric_limits<double>::infinity();
        double final_step_norm=std::numeric_limits<double>::infinity();
        double final_lambda=lambda;
        double final_relative_improvement=0.0;

        for(int iteration=0;iteration<100;++iteration){
            used_iterations=iteration+1;
            double normal[4][4]{},gradient[4]{};
            std::size_t jacobian_points=0;
            for(const auto& pair:points){
                double px=0.0,py=0.0;
                if(!projectCameraPointNormalized(p,wa,ha,wb,hb,scale,pair,px,py))continue;
                const double rx=px-pair.ax/scale,ry=py-pair.ay/scale;
                const double e=std::hypot(rx,ry);
                const double huber = cameraHuberDeltaNormalized(working_dimension);
                const double weight=(e<=huber||e<1e-15)?1.0:huber/e;
                double jx[4]{},jy[4]{};
                for(int k=0;k<4;++k){
                    auto pp=p;
                    const double step=(k==3)?1e-5:1e-6;
                    pp[static_cast<std::size_t>(k)]+=step;
                    double qx=0.0,qy=0.0;
                    if(projectCameraPointNormalized(pp,wa,ha,wb,hb,scale,pair,qx,qy)){
                        jx[k]=(qx-px)/step;
                        jy[k]=(qy-py)/step;
                    }
                }
                ++jacobian_points;
                for(int r=0;r<4;++r){
                    gradient[r]+=weight*(jx[r]*rx+jy[r]*ry);
                    for(int c=0;c<4;++c)
                        normal[r][c]+=weight*(jx[r]*jx[c]+jy[r]*jy[c]);
                }
            }
            if(jacobian_points<Config::camera_min_fit_points){
                last_reason="Too few valid projections are available to form the Levenberg–Marquardt normal equations.";
                lm_termination_reason="insufficient_valid_projections";
                break;
            }
            double gradient_inf_norm=0.0;
            for (double value : gradient)
                gradient_inf_norm=std::max(gradient_inf_norm,std::abs(value));
            final_gradient_inf_norm=gradient_inf_norm;
            for(int i=0;i<4;++i)normal[i][i]+=lambda*(normal[i][i]+1.0);
            double rhs[4]{},delta[4]{};
            for(int i=0;i<4;++i)rhs[i]=-gradient[i];
            if(!solve4x4(normal,rhs,delta)){
                last_reason="The Levenberg–Marquardt normal-equation matrix is singular.";
                lm_termination_reason="singular_normal_equations";
                break;
            }
            auto candidate=p;
            double delta_norm=0.0;
            for(int i=0;i<4;++i){
                candidate[static_cast<std::size_t>(i)]+=delta[i];
                delta_norm+=delta[i]*delta[i];
            }
            final_step_norm=std::sqrt(delta_norm);
            final_lambda=lambda;
            candidate[3]=std::clamp(candidate[3],bounded_minlog,bounded_maxlog);
            candidate[0]=std::clamp(candidate[0],-1.3,1.3);
            candidate[1]=std::clamp(candidate[1],-1.3,1.3);
            candidate[2]=std::clamp(candidate[2],-0.7,0.7);
            const CameraObjectiveResult next=robustCameraObjective(
                candidate,wa,ha,wb,hb,scale,working_dimension,points,false);
            const double valid_fraction=static_cast<double>(next.valid_points)/points.size();
            if(next.cost<objective && valid_fraction>=Config::camera_min_valid_projection_fraction){
                const double improvement=objective-next.cost;
                const double relative_improvement=improvement/std::max(1e-15,std::abs(objective));
                final_relative_improvement=relative_improvement;
                p=candidate;
                objective=next.cost;
                lambda=std::max(1e-9,lambda*0.3);
                if(delta_norm<1e-12){
                    lm_converged=true;
                    lm_termination_reason="step_tolerance";
                    break;
                }
                if(relative_improvement<1e-9){
                    lm_converged=true;
                    lm_termination_reason="relative_objective_tolerance";
                    break;
                }
            }else{
                lambda=std::min(1e10,lambda*10.0);
                final_lambda=lambda;
                final_relative_improvement=0.0;
                if(lambda>=1e9){
                    if (gradient_inf_norm < 1e-7) {
                        lm_converged=true;
                        lm_termination_reason="gradient_tolerance";
                    } else {
                        lm_termination_reason="damping_limit";
                    }
                    break;
                }
            }
        }

        CameraObjectiveResult final=robustCameraObjective(
            p,wa,ha,wb,hb,scale,working_dimension,points,true);
        const double valid_fraction=static_cast<double>(final.valid_points)/points.size();
        if(valid_fraction<Config::camera_min_valid_projection_fraction){
            last_reason="Fewer than 85% of spherical-camera fitting points have valid forward projections.";
            continue;
        }
        CameraObjectiveResult validation;
        if (!validation_points.empty()) {
            validation = robustCameraObjective(
                p,wa,ha,wb,hb,scale,working_dimension,validation_points,true);
            const double validation_fraction = static_cast<double>(validation.valid_points) /
                                               validation_points.size();
            if (validation_fraction < Config::camera_min_valid_projection_fraction) {
                last_reason="The spherical-camera candidate failed validation on independent correspondences.";
                continue;
            }
        }
        std::vector<double> errors;
        errors.reserve(final.errors_px.size());
        for(double e:final.errors_px)if(std::isfinite(e))errors.push_back(e);
        if(errors.size()<Config::camera_min_fit_points){
            last_reason="Too few finite residuals remain after spherical-camera optimization.";
            continue;
        }
        std::sort(errors.begin(),errors.end());
        const std::size_t keep=std::max<std::size_t>(12,
            static_cast<std::size_t>(std::floor(errors.size()*0.85)));
        double sum2=0.0;
        for(std::size_t i=0;i<keep;++i)sum2+=errors[i]*errors[i];
        CameraFitResult candidate;
        candidate.trimmed_rmse=std::sqrt(sum2/keep);
        candidate.median_error=errors[errors.size()/2];
        candidate.objective=final.cost;
        candidate.initial_rmse=std::numeric_limits<double>::infinity();
        {
            std::vector<double> initial_errors;
            for(double e:initial.errors_px)if(std::isfinite(e))initial_errors.push_back(e);
            if(!initial_errors.empty()){
                std::sort(initial_errors.begin(),initial_errors.end());
                const std::size_t initial_keep=std::max<std::size_t>(12,
                    static_cast<std::size_t>(std::floor(initial_errors.size()*0.85)));
                double initial_sum2=0.0;
                for(std::size_t i=0;i<initial_keep;++i)initial_sum2+=initial_errors[i]*initial_errors[i];
                candidate.initial_rmse=std::sqrt(initial_sum2/initial_keep);
            }
        }
        candidate.focal=std::exp(p[3])*scale;
        candidate.homography_focal_prior=focal_prior.valid?focal_prior.focal_px:0.0;
        candidate.homography_focal_constraint=focal_prior.valid?focal_prior.constraint_error:
            std::numeric_limits<double>::infinity();
        candidate.rotation=rotationFromEuler(p[0],p[1],p[2]);
        candidate.valid_points=final.valid_points;
        candidate.iterations=used_iterations;
        candidate.lm_converged=lm_converged;
        candidate.lm_termination_reason=lm_termination_reason;
        candidate.focal_at_search_bound =
            std::abs(p[3]-bounded_minlog) <= 0.002 ||
            std::abs(p[3]-bounded_maxlog) <= 0.002;
        candidate.focal_search_min_px=focal_min_ratio*scale;
        candidate.focal_search_max_px=focal_max_ratio*scale;
        candidate.focal_search_bound_side =
            std::abs(p[3]-bounded_minlog) <= 0.002 ? "lower" :
            (std::abs(p[3]-bounded_maxlog) <= 0.002 ? "upper" : "none");
        candidate.lm_final_gradient_inf_norm=final_gradient_inf_norm;
        candidate.lm_final_step_norm=final_step_norm;
        candidate.lm_final_lambda=final_lambda;
        candidate.lm_final_relative_improvement=final_relative_improvement;
        candidate.validation_points=validation.valid_points;
        if (!validation_points.empty()) {
            std::vector<double> validation_errors;
            validation_errors.reserve(validation.errors_px.size());
            for (double error : validation.errors_px)
                if (std::isfinite(error)) validation_errors.push_back(error);
            if (validation_errors.size() < Config::camera_min_holdout_points) {
                last_reason="Too few finite residuals are available in the spherical-camera independent validation set.";
                continue;
            }
            std::sort(validation_errors.begin(), validation_errors.end());
            const double validation_sum = std::inner_product(
                validation_errors.begin(), validation_errors.end(),
                validation_errors.begin(), 0.0);
            candidate.validation_rmse = std::sqrt(validation_sum / validation_errors.size());
            candidate.validation_median = validation_errors[validation_errors.size()/2];
        }
        candidate.selection_objective = validation_points.empty()
            ? final.cost : 0.5 * (final.cost + validation.cost);
        candidate.objective = candidate.selection_objective;
        candidate.valid=std::isfinite(candidate.trimmed_rmse)&&
                        std::isfinite(candidate.focal)&&candidate.focal>0.0 &&
                        (validation_points.empty() || std::isfinite(candidate.validation_rmse));
        candidate.reason=candidate.valid?"accepted":"The spherical-camera solution contains non-finite values.";
        const bool candidate_solver_reliable = candidate.lm_converged &&
                                               !candidate.focal_at_search_bound;
        const bool best_solver_reliable = best.lm_converged &&
                                          !best.focal_at_search_bound;
        const bool prefer_candidate = candidate.valid &&
            (!best.valid ||
             (candidate_solver_reliable && !best_solver_reliable) ||
             (candidate_solver_reliable == best_solver_reliable &&
              candidate.lm_converged && !best.lm_converged) ||
             (candidate_solver_reliable == best_solver_reliable &&
              candidate.lm_converged == best.lm_converged &&
              candidate.selection_objective < best.selection_objective));
        if (prefer_candidate) best=candidate;
    }

    if(!best.valid){
        best.reason=had_valid_seed?last_reason:
            "no focal initialization produced enough valid forward projections: "+last_reason;
    }
    return best;
}

struct GridCoverage {
    int occupied=0;
    int columns=0;
    int rows=0;
};

GridCoverage correspondenceCoverage(const std::vector<PointCorrespondence>& points,
                                     bool use_a,int width,int height) {
    constexpr int cols=4,rows=3;
    bool occupied[rows][cols]{};
    bool used_cols[cols]{},used_rows[rows]{};
    for(const auto& p:points){
        const double x=use_a?p.ax:p.bx;
        const double y=use_a?p.ay:p.by;
        const int gx=std::clamp(static_cast<int>(x*cols/std::max(1,width)),0,cols-1);
        const int gy=std::clamp(static_cast<int>(y*rows/std::max(1,height)),0,rows-1);
        occupied[gy][gx]=true;used_cols[gx]=true;used_rows[gy]=true;
    }
    GridCoverage out;
    for(int y=0;y<rows;++y)for(int x=0;x<cols;++x)if(occupied[y][x])++out.occupied;
    for(bool v:used_cols)if(v)++out.columns;
    for(bool v:used_rows)if(v)++out.rows;
    return out;
}

std::vector<PointCorrespondence> selectCameraCorrespondences(
    const std::vector<PointCorrespondence>& correspondences,
    int wa,int ha,int wb,int hb,CameraFitDiagnostics& diagnostics) {
    diagnostics.total_inliers=correspondences.size();
    const std::array<double,5> cutoffs{{
        Config::camera_initial_mean_y_cutoff,0.94,0.97,0.99,1.01
    }};
    std::vector<PointCorrespondence> best;
    int best_cutoff=0,best_coverage_a=0,best_coverage_b=0;
    for(double cutoff:cutoffs){
        std::vector<PointCorrespondence> selected;
        for(const auto& p:correspondences){
            const double ya=p.ay/std::max(1,ha);
            const double yb=p.by/std::max(1,hb);
            if(0.5 * (ya + yb) < cutoff)selected.push_back(p);
        }
        const GridCoverage ca=correspondenceCoverage(selected,true,wa,ha);
        const GridCoverage cb=correspondenceCoverage(selected,false,wb,hb);
        if(!diagnostics.y_selection_summary.empty())diagnostics.y_selection_summary += ", ";
        diagnostics.y_selection_summary += (cutoff > 1.0 ? std::string("all:") :
            std::to_string(static_cast<int>(std::lround(cutoff*100.0))) + "%:") +
            std::to_string(selected.size()) + " points/" +
            std::to_string(ca.occupied) + "+" + std::to_string(cb.occupied) + " cells/" +
            std::to_string(ca.columns) + "+" + std::to_string(cb.columns) + " cols/" +
            std::to_string(ca.rows) + "+" + std::to_string(cb.rows) + " rows";
        if(cutoff==cutoffs.front())diagnostics.initial_y_candidates=selected.size();
        const bool enough=selected.size()>=Config::camera_min_fit_points;
        const bool distributed=ca.occupied>=4&&cb.occupied>=4&&
                               ca.columns>=2&&cb.columns>=2&&
                               ca.rows>=2&&cb.rows>=2;
        if(enough&&distributed){
            best=std::move(selected);
            best_cutoff=static_cast<int>(std::lround(cutoff*100.0));
            best_coverage_a=ca.occupied;best_coverage_b=cb.occupied;
            break;
        }
        const int coverage=ca.occupied+cb.occupied;
        const int best_coverage=best_coverage_a+best_coverage_b;
        if(selected.size()>best.size() ||
           (selected.size()==best.size()&&coverage>best_coverage)){
            best=std::move(selected);
            best_cutoff=static_cast<int>(std::lround(cutoff*100.0));
            best_coverage_a=ca.occupied;best_coverage_b=cb.occupied;
        }
    }
    if(best.empty())best=correspondences;
    diagnostics.selected_points=best.size();
    diagnostics.selected_mean_y_cutoff_percent=best_cutoff;
    diagnostics.occupied_cells_a=best_coverage_a;
    diagnostics.occupied_cells_b=best_coverage_b;
    return best;
}

// Projects a noisy 3x3 matrix onto the nearest proper rotation before camera-model use.
bool projectToNearestRotation(const Mat3& input, Mat3& rotation) {
    rotation = input;
    for (int iteration = 0; iteration < 20; ++iteration) {
        Mat3 inv;
        if (!invert3x3(transpose3x3(rotation), inv)) return false;
        Mat3 next;
        for (std::size_t i = 0; i < 9; ++i)
            next.v[i] = 0.5 * (rotation.v[i] + inv.v[i]);
        double delta = 0.0;
        for (std::size_t i = 0; i < 9; ++i) {
            const double d = next.v[i] - rotation.v[i];
            delta += d*d;
        }
        rotation = next;
        if (delta < 1e-20) break;
    }
    return determinant3x3(rotation) > 0.0 && std::isfinite(frobeniusNorm(rotation));
}

// Applies a 3x3 rotation/calibration matrix to a 3D ray or direction vector.
std::array<double,3> multiplyVector(const Mat3& m, const std::array<double,3>& v) {
    return {m(0,0)*v[0]+m(0,1)*v[1]+m(0,2)*v[2],
            m(1,0)*v[0]+m(1,1)*v[1]+m(1,2)*v[2],
            m(2,0)*v[0]+m(2,1)*v[1]+m(2,2)*v[2]};
}

std::array<double,3> cross3(const std::array<double,3>& a,
                            const std::array<double,3>& b) {
    return {a[1]*b[2]-a[2]*b[1], a[2]*b[0]-a[0]*b[2], a[0]*b[1]-a[1]*b[0]};
}

// Computes the scalar product of two 3D vectors.
double dot3(const std::array<double,3>& a, const std::array<double,3>& b) {
    return a[0]*b[0]+a[1]*b[1]+a[2]*b[2];
}

// Returns a unit-length 3D vector, or the zero vector when its norm is degenerate.
std::array<double,3> normalize3(const std::array<double,3>& v) {
    const double n = std::sqrt(dot3(v,v));
    if (n < 1e-12) return {0.0,0.0,0.0};
    return {v[0]/n,v[1]/n,v[2]/n};
}

// Applies a leveling correction that aligns the estimated camera-up direction with the world-up axis.
Mat3 waveCorrection(const Mat3& relative_rotation) {
    const std::array<double,3> up{0.0,-1.0,0.0};
    const auto up_b = multiplyVector(relative_rotation, up);
    const auto average = normalize3({up[0]+up_b[0], up[1]+up_b[1], up[2]+up_b[2]});
    const std::array<double,3> target{0.0,-1.0,0.0};
    const auto axis_raw = cross3(average,target);
    const double sine = std::sqrt(dot3(axis_raw,axis_raw));
    const double cosine = std::clamp(dot3(average,target),-1.0,1.0);
    Mat3 w;
    w.v = {1,0,0,0,1,0,0,0,1};
    if (sine < 1e-10) return w;

    const double x=axis_raw[0], y=axis_raw[1], z=axis_raw[2];
    Mat3 k;
    k.v = {0,-z,y, z,0,-x, -y,x,0};
    const Mat3 k2 = multiply(k,k);
    for (std::size_t i = 0; i < 9; ++i)
        w.v[i] += k.v[i] + k2.v[i]*((1.0-cosine)/(sine*sine));
    return w;
}


// Adds or subtracts full turns so an angle is closest to a reference angle.
double unwrapAngle(double angle, double reference) {
    constexpr double two_pi = 6.28318530717958647692;
    while (angle-reference > 3.14159265358979323846) angle -= two_pi;
    while (angle-reference < -3.14159265358979323846) angle += two_pi;
    return angle;
}

// Converts an image pixel to spherical longitude/latitude using the estimated camera rotation.
// Converts an image pixel through camera rotation into spherical longitude/latitude coordinates.
// Convert a source pixel to a camera ray, rotate it into the panorama frame, then obtain
// spherical longitude/latitude. Intrinsics normalize pixel coordinates before rotation.
// Invalid rays or non-finite angles cause failure rather than propagating invalid geometry.
bool sphericalPointAngles(const Image& image, const Mat3& camera_rotation,
                          double focal, double x, double y,
                          double& theta, double& phi) {
    if (!(focal > 0.0) || !std::isfinite(focal)) return false;
    const double cx = (image.width - 1) * 0.5;
    const double cy = (image.height - 1) * 0.5;
    // Pinhole inverse projection: pixel -> camera ray K^-1[x,y,1]^T, then
    // rotate the ray into the panorama/world frame. Longitude/latitude follow below.
    const auto ray = multiplyVector(camera_rotation,
        {(x-cx)/focal, (y-cy)/focal, 1.0});
    const double norm = std::sqrt(dot3(ray,ray));
    if (!std::isfinite(norm) || norm < 1e-12 || ray[2] <= 1e-8) return false;
    // Spherical coordinates: longitude theta = atan2(X,Z), latitude phi = atan2(Y,sqrt(X^2+Z^2)).
    theta = std::atan2(ray[0], ray[2]);
    phi = std::atan2(ray[1], std::hypot(ray[0],ray[2]));
    return std::isfinite(theta) && std::isfinite(phi);
}

// Projects an input pixel into the spherical panorama canvas coordinate system.
// Convert spherical angles into canvas coordinates. The canvas origin/offset is supplied
// by the caller so negative longitudes and the union of both images can occupy a non-negative
// image buffer. This is a forward geometric mapping; image sampling uses the corresponding
// inverse mapping in the layer builder.
bool projectPointToSphericalCanvas(const Image& image, const Mat3& rotation,
                                   const SphericalModel& model,
                                   double x, double y, double& canvas_x,
                                   double& canvas_y, double& theta, double& phi) {
    constexpr double margin = 2.0;
    if (!sphericalPointAngles(image, rotation, model.focal, x, y, theta, phi)) return false;
    const double center_theta = 0.5 * (model.theta_min + model.theta_max);
    while (theta - center_theta > 3.14159265358979323846) theta -= 6.28318530717958647692;
    while (theta - center_theta < -3.14159265358979323846) theta += 6.28318530717958647692;
    canvas_x = (theta - model.theta_min) * model.focal + margin;
    canvas_y = (phi - model.phi_min) * model.focal + margin;
    return std::isfinite(canvas_x) && std::isfinite(canvas_y);
}

// -----------------------------------------------------------------------------
// 3) Local parallax field estimation and spherical projection
// The local field is a conservative residual correction, not a replacement for
// global camera geometry; its own validation split must pass before use.
// -----------------------------------------------------------------------------
LocalWarpField estimateValidatedLocalParallaxWarp(
    const Image& image_a, const Image& image_b, const SphericalModel& model,
    const std::vector<PointCorrespondence>& correspondences,
    CameraFitDiagnostics& diagnostics, int working_dimension) {
    LocalWarpField empty;
    const CameraCorrespondenceSplit split = splitCameraCorrespondences(
        correspondences, image_a.width, image_a.height, image_b.width, image_b.height,
        Config::camera_holdout_fraction, Config::camera_min_holdout_points,
        Config::camera_min_fit_points);
    if (split.fit.size() < 24 || split.validation.size() < Config::camera_min_holdout_points) {
        diagnostics.local_parallax_warp_decision = "skipped_insufficient_holdout";
        diagnostics.local_parallax_warp_rejection_reason =
            "Too few spatially split correspondences are available for independent local-warp validation.";
        return empty;
    }

    auto convert = [&](const std::vector<PointCorrespondence>& points) {
        std::vector<LocalWarpSample> samples;
        samples.reserve(points.size());
        constexpr double two_pi = 6.28318530717958647692;
        for (const auto& p : points) {
            double ax = 0.0, ay = 0.0, bx = 0.0, by = 0.0;
            double theta_a = 0.0, phi_a = 0.0, theta_b = 0.0, phi_b = 0.0;
            if (!projectPointToSphericalCanvas(image_a, model.camera_a, model,
                    p.ax, p.ay, ax, ay, theta_a, phi_a) ||
                !projectPointToSphericalCanvas(image_b, model.camera_b, model,
                    p.bx, p.by, bx, by, theta_b, phi_b))
                continue;
            const double dtheta = std::remainder(theta_a - theta_b, two_pi);
            const double dx = model.focal * dtheta;
            const double dy = model.focal * (phi_a - phi_b);
            if (!std::isfinite(dx) || !std::isfinite(dy)) continue;
            samples.push_back({bx, by, dx, dy});
        }
        return samples;
    };

    const std::vector<LocalWarpSample> training = convert(split.fit);
    const std::vector<LocalWarpSample> validation = convert(split.validation);
    diagnostics.local_parallax_train_points = training.size();
    diagnostics.local_parallax_validation_points = validation.size();
    const double dimension = static_cast<double>(std::max({
        image_a.width, image_a.height, image_b.width, image_b.height}));
    LocalWarpFitResult fit = fitValidatedLocalWarp(
        model.width, model.height, training, validation, dimension,
        static_cast<double>(working_dimension));
    diagnostics.local_parallax_validation_rmse_before_px = fit.field.validation_rmse_before_px;
    diagnostics.local_parallax_validation_rmse_after_px = fit.field.validation_rmse_after_px;
    diagnostics.local_parallax_validation_median_before_px = fit.field.validation_median_before_px;
    diagnostics.local_parallax_validation_median_after_px = fit.field.validation_median_after_px;
    diagnostics.local_parallax_validation_p90_before_px = fit.field.validation_p90_before_px;
    diagnostics.local_parallax_validation_p90_after_px = fit.field.validation_p90_after_px;
    diagnostics.local_parallax_max_displacement_px = fit.field.max_displacement_px;
    diagnostics.local_parallax_max_gradient = fit.field.max_gradient;
    diagnostics.local_parallax_min_gain_threshold_px = fit.field.required_minimum_gain_px;
    diagnostics.local_parallax_warp_applied = fit.field.accepted;
    diagnostics.local_parallax_warp_decision = fit.field.accepted
        ? "accepted_by_independent_holdout" : "rejected_by_independent_holdout";
    diagnostics.local_parallax_warp_rejection_reason = fit.field.rejection_reason;
    if (fit.field.accepted) {
        diagnostics.global_camera_post_warp_validation_rmse_px =
            diagnostics.post_warp_validation_rmse_px;
        diagnostics.global_camera_post_warp_validation_p90_px =
            diagnostics.post_warp_validation_p90_error_px;
        diagnostics.post_warp_validation_points = fit.validation_samples;
        diagnostics.post_warp_validation_rmse_px = fit.field.validation_rmse_after_px;
        diagnostics.post_warp_validation_median_error_px = fit.field.validation_median_after_px;
        diagnostics.post_warp_validation_p90_error_px = fit.field.validation_p90_after_px;
    } else {
        diagnostics.global_camera_post_warp_validation_rmse_px =
            diagnostics.post_warp_validation_rmse_px;
        diagnostics.global_camera_post_warp_validation_p90_px =
            diagnostics.post_warp_validation_p90_error_px;
    }
    return fit.field;
}

ParallaxRiskMap makeSphericalParallaxRiskMap(
    const Image& image_a, const Image& image_b, const SphericalModel& model,
    const std::vector<PointCorrespondence>& correspondences,
    const LocalWarpField* local_warp,
    CameraFitDiagnostics& diagnostics, int working_dimension) {
    constexpr double two_pi = 6.28318530717958647692;
    std::vector<ParallaxRiskSample> samples;
    samples.reserve(correspondences.size());
    for (const auto& point : correspondences) {
        double theta_a = 0.0, phi_a = 0.0, theta_b = 0.0, phi_b = 0.0;
        if (!sphericalPointAngles(image_a, model.camera_a, model.focal,
                                  point.ax, point.ay, theta_a, phi_a) ||
            !sphericalPointAngles(image_b, model.camera_b, model.focal,
                                  point.bx, point.by, theta_b, phi_b))
            continue;
        const double dtheta = std::remainder(theta_a - theta_b, two_pi);
        const double dphi = phi_a - phi_b;
        const double residual = model.focal * std::hypot(dtheta, dphi);
        if (!std::isfinite(residual)) continue;

        double ua = 0.0, va = 0.0, ub = 0.0, vb = 0.0;
        double ta = theta_a, pa = phi_a, tb = theta_b, pb = phi_b;
        if (!projectPointToSphericalCanvas(image_a, model.camera_a, model,
                point.ax, point.ay, ua, va, ta, pa) ||
            !projectPointToSphericalCanvas(image_b, model.camera_b, model,
                point.bx, point.by, ub, vb, tb, pb))
            continue;
        double local_dx = 0.0, local_dy = 0.0;
        if (local_warp && !local_warp->empty())
            sampleLocalWarp(*local_warp, ub, vb, local_dx, local_dy);
        const double corrected_ub = ub + local_dx;
        const double corrected_vb = vb + local_dy;
        const double corrected_error = std::hypot(ua - corrected_ub, va - corrected_vb);
        const double umid = 0.5 * (ua + corrected_ub);
        const double vmid = 0.5 * (va + corrected_vb);
        if (umid < -8.0 || vmid < -8.0 || umid > model.width + 8.0 || vmid > model.height + 8.0)
            continue;
        samples.push_back({umid, vmid, corrected_error});
    }

    const double dimension = static_cast<double>(std::max({
        image_a.width, image_a.height, image_b.width, image_b.height}));
    const SeamParallaxThresholds seam_thresholds =
        makeSeamParallaxThresholds(dimension, working_dimension);
    ParallaxRiskMap risk = buildParallaxRiskMap(
        model.width, model.height, samples, seam_thresholds.soft_px,
        seam_thresholds.hard_px, seam_thresholds.sigma_px);
    diagnostics.parallax_risk_samples = risk.sample_count;
    diagnostics.parallax_residual_median_px = risk.residual_median_px;
    diagnostics.parallax_residual_p90_px = risk.residual_p90_px;
    return risk;
}

double meanRiskAlongSeam(const std::vector<int>& seam,
                         const std::vector<float>& risk,
                         int width, int height,
                         double* maximum) {
    if (maximum) *maximum = 0.0;
    if (risk.size() != static_cast<std::size_t>(width) * height || seam.empty()) return 0.0;
    double sum = 0.0;
    std::size_t count = 0;
    double max_value = 0.0;
    for (int y = 0; y < std::min(height, static_cast<int>(seam.size())); ++y) {
        const int x = std::clamp(seam[static_cast<std::size_t>(y)], 0, width - 1);
        const double value = std::clamp(static_cast<double>(
            risk[static_cast<std::size_t>(y) * width + x]), 0.0, 1.0);
        sum += value;
        max_value = std::max(max_value, value);
        ++count;
    }
    if (maximum) *maximum = max_value;
    return count ? sum / count : 0.0;
}

// Re-evaluates correspondence residuals after camera projection for geometry/seam diagnostics.
void evaluatePostWarpCorrespondences(const Image& image_a, const Image& image_b,
                                     const Mat3& camera_a, const Mat3& camera_b,
                                     double focal,
                                     const std::vector<PointCorrespondence>& points,
                                     CameraFitDiagnostics& diagnostics) {
    std::vector<double> errors;
    errors.reserve(points.size());
    constexpr double two_pi = 6.28318530717958647692;
    for (const auto& point : points) {
        double theta_a=0.0, phi_a=0.0, theta_b=0.0, phi_b=0.0;
        if (!sphericalPointAngles(image_a,camera_a,focal,point.ax,point.ay,theta_a,phi_a) ||
            !sphericalPointAngles(image_b,camera_b,focal,point.bx,point.by,theta_b,phi_b))
            continue;
        const double dtheta = std::remainder(theta_a-theta_b,two_pi);
        const double error = focal * std::hypot(dtheta,phi_a-phi_b);
        if (std::isfinite(error)) errors.push_back(error);
    }
    diagnostics.post_warp_points = errors.size();
    if (errors.empty()) return;
    std::sort(errors.begin(),errors.end());
    diagnostics.post_warp_median_error_px = errors[errors.size()/2];
    diagnostics.post_warp_p90_error_px = errors[
        std::min(errors.size()-1, static_cast<std::size_t>(std::floor(0.90*(errors.size()-1))))];
    const std::size_t keep = std::max<std::size_t>(1,
        static_cast<std::size_t>(std::floor(errors.size()*0.85)));
    double sum_squared = 0.0;
    for (std::size_t i=0;i<keep;++i) sum_squared += errors[i]*errors[i];
    diagnostics.post_warp_rmse_px = std::sqrt(sum_squared/keep);
}

// Samples image boundaries to determine the spherical canvas bounds while rejecting rays behind the camera.
bool sphericalBoundsForImage(const Image& image, const Mat3& camera_rotation,
                             double focal, double& theta_min, double& theta_max,
                             double& phi_min, double& phi_max) {
    const double cx=(image.width-1)*0.5, cy=(image.height-1)*0.5;
    const auto optical_axis = multiplyVector(camera_rotation,{0.0,0.0,1.0});
    const double reference = std::atan2(optical_axis[0],optical_axis[2]);
    const int step = std::max(1,std::min(image.width,image.height)/250);
    auto add = [&](double x,double y) {
        const auto world = multiplyVector(camera_rotation,{(x-cx)/focal,(y-cy)/focal,1.0});
        if (!std::isfinite(world[2]) || world[2] <= 1e-6) return false;
        const double theta=unwrapAngle(std::atan2(world[0],world[2]),reference);
        const double phi=std::atan2(world[1],std::sqrt(world[0]*world[0]+world[2]*world[2]));
        theta_min=std::min(theta_min,theta); theta_max=std::max(theta_max,theta);
        phi_min=std::min(phi_min,phi); phi_max=std::max(phi_max,phi);
        return true;
    };
    for (int x=0; x<image.width; x+=step) {
        if (!add(x,0.0) || !add(x,image.height-1.0)) return false;
    }
    for (int y=0; y<image.height; y+=step) {
        if (!add(0.0,y) || !add(image.width-1.0,y)) return false;
    }
    if (!add(image.width-1.0,0.0) || !add(0.0,image.height-1.0)) return false;
    return true;
}

// Fits and validates the spherical-camera candidate; returns false when geometry or optimization is unstable.
// -----------------------------------------------------------------------------
// 4) Spherical model candidate fitting and geometric validation
// -----------------------------------------------------------------------------
bool estimateSphericalModel(const Image& image_a,const Image& image_b,
                            const Mat3& h_b_to_a,
                            const std::vector<PointCorrespondence>& correspondences,
                            SphericalModel& model,double& fit_rmse_px,
                            CameraFitDiagnostics& diagnostics,
                            int working_dimension) {
    const std::vector<PointCorrespondence> selected_points=selectCameraCorrespondences(
        correspondences,image_a.width,image_a.height,image_b.width,image_b.height,diagnostics);
    if(selected_points.size()<Config::camera_min_fit_points){
        diagnostics.status="rejected";
        diagnostics.rejection_reason="Too few correspondences remain for the spherical camera after normalized-y selection.";
        return false;
    }

    const CameraCorrespondenceSplit split = splitCameraCorrespondences(
        selected_points,image_a.width,image_a.height,image_b.width,image_b.height,
        Config::camera_holdout_fraction,Config::camera_min_holdout_points,
        Config::camera_min_fit_points);
    const std::vector<PointCorrespondence>& camera_points = split.fit;
    const std::vector<PointCorrespondence>& validation_points = split.validation;
    diagnostics.camera_fit_train_points = camera_points.size();
    diagnostics.camera_fit_holdout_points = validation_points.size();
    diagnostics.selected_points = selected_points.size();
    if(camera_points.size()<Config::camera_min_fit_points){
        diagnostics.status="rejected";
        diagnostics.rejection_reason="Too few training correspondences remain after the spherical-camera independent validation split.";
        return false;
    }

    const GridCoverage train_coverage_a = correspondenceCoverage(
        camera_points,true,image_a.width,image_a.height);
    const GridCoverage train_coverage_b = correspondenceCoverage(
        camera_points,false,image_b.width,image_b.height);
    diagnostics.occupied_cells_a = train_coverage_a.occupied;
    diagnostics.occupied_cells_b = train_coverage_b.occupied;
    if(train_coverage_a.occupied<1 || train_coverage_b.occupied<1 ||
       train_coverage_a.columns<1 || train_coverage_b.columns<1){
        diagnostics.status="rejected";
        diagnostics.rejection_reason="The spherical-camera training set does not cover enough of the image area.";
        return false;
    }

    const CameraFitResult fit=optimizeCameraRotation(
        h_b_to_a,image_a.width,image_a.height,image_b.width,image_b.height,
        camera_points,validation_points,working_dimension);
    diagnostics.valid_projected_points=fit.valid_points;
    diagnostics.lm_iterations=fit.iterations;
    diagnostics.lm_converged=fit.lm_converged;
    diagnostics.lm_termination_reason=fit.lm_termination_reason;
    diagnostics.focal_at_search_bound=fit.focal_at_search_bound;
    diagnostics.focal_search_min_px=fit.focal_search_min_px;
    diagnostics.focal_search_max_px=fit.focal_search_max_px;
    diagnostics.focal_search_bound_side=fit.focal_search_bound_side;
    diagnostics.lm_final_gradient_inf_norm=fit.lm_final_gradient_inf_norm;
    diagnostics.lm_final_step_norm=fit.lm_final_step_norm;
    diagnostics.lm_final_lambda=fit.lm_final_lambda;
    diagnostics.lm_final_relative_improvement=fit.lm_final_relative_improvement;
    diagnostics.candidate_focal_px=fit.focal;
    diagnostics.homography_focal_prior_px=fit.homography_focal_prior;
    diagnostics.homography_focal_constraint_error=fit.homography_focal_constraint;
    const double coordinate_scale=static_cast<double>(std::max({image_a.width,image_a.height,
                                                                 image_b.width,image_b.height}));
    if(fit.focal>0.0 && std::isfinite(fit.focal))
        diagnostics.normalized_focal=fit.focal/coordinate_scale;
    if(fit.homography_focal_prior>0.0 && std::isfinite(fit.homography_focal_prior)){
        diagnostics.normalized_focal_prior=fit.homography_focal_prior/coordinate_scale;
        diagnostics.focal_prior_delta_percent=100.0*(fit.focal/fit.homography_focal_prior-1.0);
        const double lower=fit.homography_focal_prior*Config::camera_focal_prior_min_ratio;
        const double upper=fit.homography_focal_prior*Config::camera_focal_prior_max_ratio;
        diagnostics.focal_at_search_bound = diagnostics.focal_at_search_bound ||
            std::abs(fit.focal-lower) <= 0.002*fit.homography_focal_prior ||
            std::abs(fit.focal-upper) <= 0.002*fit.homography_focal_prior;
    }
    diagnostics.initial_rmse_px=std::isfinite(fit.initial_rmse)?fit.initial_rmse:0.0;
    diagnostics.final_rmse_px=std::isfinite(fit.trimmed_rmse)?fit.trimmed_rmse:0.0;
    diagnostics.median_error_px=std::isfinite(fit.median_error)?fit.median_error:0.0;
    if(!fit.valid){
        diagnostics.status="rejected";
        diagnostics.rejection_reason=fit.reason;
        return false;
    }
    if (!cameraLmPassesCandidateGate(
            fit.lm_converged, Config::camera_require_lm_convergence)) {
        diagnostics.status = "rejected";
        diagnostics.rejection_reason = "The spherical-camera Levenberg–Marquardt step did not converge (" +
            fit.lm_termination_reason + "); the spherical-camera candidate was rejected.";
        return false;
    }
    if (Config::camera_reject_focal_search_bound && fit.focal_at_search_bound) {
        diagnostics.status = "rejected";
        diagnostics.rejection_reason = "The spherical-camera focal-length solution reached the " +
            fit.focal_search_bound_side + " boundary of the search interval; the spherical-camera candidate was rejected.";
        return false;
    }

    Mat3 effective_rotation = fit.rotation;
    double effective_focal = fit.focal;
    double effective_rmse = fit.trimmed_rmse;
    double effective_median = fit.median_error;
    const auto line_a = detail::estimateHorizontalLineOrientation(image_a);
    const auto line_b = detail::estimateHorizontalLineOrientation(image_b);
    diagnostics.horizontal_line_angle_a_deg = line_a.angle_deg;
    diagnostics.horizontal_line_angle_b_deg = line_b.angle_deg;
    diagnostics.line_confidence_a = line_a.confidence;
    diagnostics.line_confidence_b = line_b.confidence;
    diagnostics.line_band_spread_a_deg = line_a.band_spread_deg;
    diagnostics.line_band_spread_b_deg = line_b.band_spread_deg;
    diagnostics.line_edge_count_a = line_a.edge_count;
    diagnostics.line_edge_count_b = line_b.edge_count;

    diagnostics.line_roll_decision = "diagnostic_only";
    diagnostics.line_roll_rejection_reason = "Line orientation is estimated globally within each image; it does not identify corresponding lines across the two images.";
    if (line_a.reliable && line_b.reliable) {
        const double proposed = line_a.angle_deg - line_b.angle_deg;
        diagnostics.proposed_line_roll_deg = proposed;
        if (std::abs(proposed) >= Config::line_roll_min_correction_deg &&
            std::abs(proposed) <= Config::line_roll_max_correction_deg) {
            const double scale = coordinate_scale;
            const auto base_angles = eulerFromRotation(fit.rotation);
            const std::array<double,4> base_parameters{
                base_angles[0],base_angles[1],base_angles[2],std::log(fit.focal/scale)
            };
            const CameraObjectiveResult base_objective = robustCameraObjective(
                base_parameters,image_a.width,image_a.height,image_b.width,image_b.height,
                scale,working_dimension,camera_points,false);
            const CameraObjectiveResult base_validation = validation_points.empty()
                ? CameraObjectiveResult{} : robustCameraObjective(
                    base_parameters,image_a.width,image_a.height,image_b.width,image_b.height,
                    scale,working_dimension,validation_points,false);
            diagnostics.line_roll_decision = "rejected_by_geometry_gate";
            diagnostics.line_roll_rejection_reason = "None of the tested roll-correction ratios improved feature geometry.";
            const std::array<double,4> fractions{{1.0,0.75,0.50,0.25}};
            for (double fraction : fractions) {
                const double applied = proposed * fraction;
                const double radians = applied * 3.14159265358979323846 / 180.0;
                Mat3 z_roll;
                z_roll.v={std::cos(radians),-std::sin(radians),0.0,
                          std::sin(radians), std::cos(radians),0.0,
                          0.0,0.0,1.0};
                const Mat3 candidate_rotation = multiply(z_roll,fit.rotation);
                const auto candidate_angles = eulerFromRotation(candidate_rotation);
                std::array<double,4> candidate_parameters{
                    candidate_angles[0],candidate_angles[1],candidate_angles[2],std::log(fit.focal/scale)
                };
                int line_refinement_iterations = 0;
                if (!refineCameraWithFixedRoll(candidate_parameters,image_a.width,image_a.height,
                        image_b.width,image_b.height,scale,working_dimension,
                        std::max(0.35,((fit.homography_focal_prior>0.0?fit.homography_focal_prior:fit.focal)/scale)*Config::camera_focal_prior_min_ratio),
                        std::min(12.0,((fit.homography_focal_prior>0.0?fit.homography_focal_prior:fit.focal)/scale)*Config::camera_focal_prior_max_ratio),
                        camera_points,line_refinement_iterations)) {
                    continue;
                }
                const CameraObjectiveResult candidate_eval = robustCameraObjective(
                    candidate_parameters,image_a.width,image_a.height,image_b.width,image_b.height,
                    scale,working_dimension,camera_points,true);
                const double ratio = candidate_eval.cost / std::max(1e-15,base_objective.cost);
                diagnostics.feature_cost_ratio_after_line = ratio;
                double validation_ratio = 1.0;
                CameraObjectiveResult candidate_validation;
                if (!validation_points.empty()) {
                    candidate_validation = robustCameraObjective(
                        candidate_parameters,image_a.width,image_a.height,image_b.width,image_b.height,
                        scale,working_dimension,validation_points,true);
                    validation_ratio = candidate_validation.cost /
                        std::max(1e-15,base_validation.cost);
                }
                diagnostics.validation_cost_ratio_after_line = validation_ratio;
                if (candidate_eval.valid_points < Config::camera_min_fit_points ||
                    (!validation_points.empty() &&
                     candidate_validation.valid_points < Config::camera_min_holdout_points)) continue;
                std::vector<double> candidate_errors;
                for (double error : candidate_eval.errors_px)
                    if (std::isfinite(error)) candidate_errors.push_back(error);
                if (candidate_errors.size() < Config::camera_min_fit_points) continue;
                std::sort(candidate_errors.begin(),candidate_errors.end());
                const std::size_t keep = std::max<std::size_t>(12,
                    static_cast<std::size_t>(std::floor(candidate_errors.size()*0.85)));
                double sum_squared = 0.0;
                for (std::size_t i=0;i<keep;++i) sum_squared += candidate_errors[i]*candidate_errors[i];
                const double candidate_rmse = std::sqrt(sum_squared/keep);
                const double candidate_median = candidate_errors[candidate_errors.size()/2];
                const double maximum_camera_error = Config::camera_fit_max_error_fraction * scale;
                const bool train_ok = std::isfinite(ratio) &&
                    ratio <= Config::line_roll_max_feature_cost_ratio &&
                    candidate_rmse <= maximum_camera_error && candidate_median <= maximum_camera_error;
                const bool validation_ok = validation_points.empty() ||
                    (std::isfinite(validation_ratio) &&
                     validation_ratio <= Config::camera_line_holdout_cost_ratio);
                if (train_ok && validation_ok) {
                    effective_rmse = candidate_rmse;
                    effective_median = candidate_median;
                    effective_rotation = rotationFromEuler(candidate_parameters[0],
                        candidate_parameters[1],candidate_parameters[2]);
                    effective_focal = std::exp(candidate_parameters[3])*scale;
                    diagnostics.candidate_focal_px = effective_focal;
                    diagnostics.applied_line_roll_deg = applied;
                    diagnostics.line_roll_correction_applied = true;
                    diagnostics.line_roll_decision = "accepted_by_train_and_holdout";
                    diagnostics.line_roll_rejection_reason.clear();
                    break;
                }
                if (!train_ok)
                    diagnostics.line_roll_rejection_reason = "The objective or residual error on feature-training points increased.";
                else if (!validation_ok)
                    diagnostics.line_roll_rejection_reason = "Errors on spherical-camera correspondences in the independent validation set increased.";
            }
        } else {
            diagnostics.line_roll_decision = "rejected_by_angle_range";
            diagnostics.line_roll_rejection_reason = "The proposed correction is outside the configured range.";
        }
    } else {
        diagnostics.line_roll_decision = "unreliable_line_estimate";
        diagnostics.line_roll_rejection_reason = "There is insufficient evidence from near-horizontal lines with consistent orientation.";
    }

    diagnostics.final_rmse_px = effective_rmse;
    diagnostics.median_error_px = effective_median;
    fit_rmse_px = effective_rmse;

    const auto angles = eulerFromRotation(effective_rotation);
    const std::array<double,4> fitted_parameters{
        angles[0],angles[1],angles[2],std::log(effective_focal/coordinate_scale)
    };

    if (!validation_points.empty()) {
        const CameraObjectiveResult validation = robustCameraObjective(
            fitted_parameters,image_a.width,image_a.height,image_b.width,image_b.height,
            coordinate_scale,working_dimension,validation_points,true);
        std::vector<double> validation_errors;
        for (double error : validation.errors_px)
            if (std::isfinite(error)) validation_errors.push_back(error);
        diagnostics.validation_points = validation_errors.size();
        if (!validation_errors.empty()) {
            std::sort(validation_errors.begin(),validation_errors.end());
            const double sum_squared = std::inner_product(
                validation_errors.begin(),validation_errors.end(),validation_errors.begin(),0.0);
            diagnostics.validation_rmse_px = std::sqrt(sum_squared/validation_errors.size());
            diagnostics.validation_median_error_px = validation_errors[validation_errors.size()/2];
            diagnostics.validation_p90_error_px = validation_errors[
                std::min(validation_errors.size()-1,
                    static_cast<std::size_t>(std::floor(0.90*(validation_errors.size()-1))))];
            diagnostics.validation_objective_ratio = validation.cost /
                std::max(1e-15,robustCameraObjective(
                    fitted_parameters,image_a.width,image_a.height,image_b.width,image_b.height,
                    coordinate_scale,working_dimension,camera_points,false).cost);
        }
    }

    {
        CameraObjectiveResult all_eval=robustCameraObjective(
            fitted_parameters,image_a.width,image_a.height,image_b.width,image_b.height,
            coordinate_scale,working_dimension,correspondences,true);
        std::vector<double> all_errors;
        for(double e:all_eval.errors_px)if(std::isfinite(e))all_errors.push_back(e);
        if(!all_errors.empty()){
            std::sort(all_errors.begin(),all_errors.end());
            const std::size_t keep=std::max<std::size_t>(12,
                static_cast<std::size_t>(std::floor(all_errors.size()*0.85)));
            double sum2=0.0;
            for(std::size_t i=0;i<std::min(keep,all_errors.size());++i)
                sum2+=all_errors[i]*all_errors[i];
            diagnostics.all_inlier_rmse_px=
                std::sqrt(sum2/std::min(keep,all_errors.size()));
        }
    }

    const double max_error_px=Config::camera_fit_max_error_fraction * coordinate_scale;
    if(effective_rmse>max_error_px||effective_median>max_error_px){
        diagnostics.status="rejected";
        diagnostics.rejection_reason="Spherical-camera training reprojection error exceeds the size-normalized acceptance threshold.";
        return false;
    }
    if (!validation_points.empty()) {
        const double holdout_limit = Config::camera_holdout_max_error_fraction * coordinate_scale;
        if (diagnostics.validation_points < Config::camera_min_holdout_points ||
            diagnostics.validation_rmse_px > holdout_limit ||
            diagnostics.validation_median_error_px > holdout_limit ||
            diagnostics.validation_p90_error_px > 1.5 * holdout_limit) {
            diagnostics.status="rejected";
            diagnostics.rejection_reason="The spherical-camera fit failed validation on correspondences held out by spatial distribution.";
            return false;
        }
    }

    const double angle=std::acos(std::clamp((effective_rotation(0,0)+effective_rotation(1,1)+effective_rotation(2,2)-1.0)*0.5,-1.0,1.0));
    if(angle<0.008726646259971648||angle>1.2217304763960306){
        diagnostics.status="rejected";
        diagnostics.rejection_reason="The estimated camera rotation is outside the supported range of 0.5 to 70 degrees.";
        return false;
    }

    const Mat3 wave=waveCorrection(effective_rotation);
    model.focal=effective_focal;model.camera_a=wave;model.camera_b=multiply(wave,effective_rotation);
    if (!validation_points.empty()) {
        CameraFitDiagnostics validation_projection;
        evaluatePostWarpCorrespondences(image_a,image_b,model.camera_a,model.camera_b,
                                        effective_focal,validation_points,validation_projection);
        diagnostics.post_warp_validation_points = validation_projection.post_warp_points;
        diagnostics.post_warp_validation_rmse_px = validation_projection.post_warp_rmse_px;
        diagnostics.post_warp_validation_median_error_px = validation_projection.post_warp_median_error_px;
        diagnostics.post_warp_validation_p90_error_px = validation_projection.post_warp_p90_error_px;
    }
    evaluatePostWarpCorrespondences(image_a,image_b,model.camera_a,model.camera_b,
                                    effective_focal,correspondences,diagnostics);
    model.theta_min=std::numeric_limits<double>::infinity();model.theta_max=-std::numeric_limits<double>::infinity();
    model.phi_min=std::numeric_limits<double>::infinity();model.phi_max=-std::numeric_limits<double>::infinity();
    const double post_warp_limit = Config::camera_fit_max_error_fraction * coordinate_scale;
    if (diagnostics.post_warp_points < Config::camera_min_fit_points ||
        diagnostics.post_warp_rmse_px > post_warp_limit ||
        diagnostics.post_warp_median_error_px > post_warp_limit) {
        diagnostics.status = "rejected";
        diagnostics.rejection_reason = "The full set of spherical-camera inlier correspondences failed validation.";
        return false;
    }
    if (!validation_points.empty()) {
        const double holdout_limit = Config::camera_holdout_max_error_fraction * coordinate_scale;
        if (diagnostics.post_warp_validation_points < Config::camera_min_holdout_points ||
            diagnostics.post_warp_validation_rmse_px > holdout_limit ||
            diagnostics.post_warp_validation_median_error_px > holdout_limit) {
            diagnostics.status = "rejected";
            diagnostics.rejection_reason = "Post-warp validation failed on independent correspondences.";
            return false;
        }
    }
    if(!sphericalBoundsForImage(image_a,model.camera_a,effective_focal,model.theta_min,model.theta_max,model.phi_min,model.phi_max)||
       !sphericalBoundsForImage(image_b,model.camera_b,effective_focal,model.theta_min,model.theta_max,model.phi_min,model.phi_max)){
        diagnostics.status="rejected";
        diagnostics.rejection_reason="The spherical-camera projection crosses the camera horizon or produces invalid bounds.";
        return false;
    }
    constexpr int margin=2;
    model.width=static_cast<int>(std::ceil(effective_focal*(model.theta_max-model.theta_min)))+1+2*margin;
    model.height=static_cast<int>(std::ceil(effective_focal*(model.phi_max-model.phi_min)))+1+2*margin;
    if(model.width<=0||model.height<=0||model.width>Config::max_canvas_dimension||model.height>Config::max_canvas_dimension||
       static_cast<std::uint64_t>(model.width)*model.height>Config::max_canvas_pixels){
        diagnostics.status="rejected";
        diagnostics.rejection_reason="The spherical-camera panorama canvas exceeds the configured safety limit.";
        return false;
    }
    diagnostics.status="accepted";
    diagnostics.rejection_reason.clear();
    fit_rmse_px=effective_rmse;
    return true;
}

// Inverse-samples one source image into the spherical panorama canvas and records valid pixels.
// Inverse-projects the spherical canvas into one source image and marks only valid samples.
// -----------------------------------------------------------------------------
// 5) Canvas bounds and warped layer construction
// -----------------------------------------------------------------------------
void buildSphericalLayer(const Image& source, const Mat3& camera_rotation,
                         const SphericalModel& model, Image& warped,
                         std::vector<std::uint8_t>& valid,
                         const LocalWarpField* local_warp = nullptr) {
    const Mat3 world_to_camera=transpose3x3(camera_rotation);
    const double cx=(source.width-1)*0.5, cy=(source.height-1)*0.5;
    const std::size_t count=static_cast<std::size_t>(model.width)*model.height;
    warped.width=model.width; warped.height=model.height;
    warped.pixels.assign(count*3,0);
    valid.assign(count,0);
    constexpr int margin=2;
    for (int y=0;y<model.height;++y) {
        for (int x=0;x<model.width;++x) {
            double base_x = static_cast<double>(x);
            double base_y = static_cast<double>(y);
            if (local_warp && !local_warp->empty()) {
                for (int iteration = 0; iteration < 4; ++iteration) {
                    double dx = 0.0, dy = 0.0;
                    sampleLocalWarp(*local_warp, base_x, base_y, dx, dy);
                    base_x = static_cast<double>(x) - dx;
                    base_y = static_cast<double>(y) - dy;
                }
            }
            const double phi=model.phi_min+(base_y-margin)/model.focal;
            const double theta=model.theta_min+(base_x-margin)/model.focal;
            const double cphi=std::cos(phi), sphi=std::sin(phi);
            const std::array<double,3> world{std::sin(theta)*cphi,sphi,std::cos(theta)*cphi};
            const auto camera=multiplyVector(world_to_camera,world);
            if (!std::isfinite(camera[2]) || camera[2]<=1e-8) continue;
            const double sx=model.focal*camera[0]/camera[2]+cx;
            const double sy=model.focal*camera[1]/camera[2]+cy;
            if (sx<0.0 || sy<0.0 || sx>source.width-1.0 || sy>source.height-1.0) continue;
            const auto rgb=bilinearRgb(source,sx,sy);
            const std::size_t idx=static_cast<std::size_t>(y)*model.width+x;
            auto* dst=warped.pixel(x,y);
            for (int c=0;c<3;++c)
                dst[c]=static_cast<std::uint8_t>(std::clamp(std::lround(rgb[c]),0L,255L));
            valid[idx]=1;
        }
    }
}

// Builds reference/moving image layers under a global projective transform.
// Computes the projective canvas bounds from the transformed image corners, then inverse-warps
// each source image into that common canvas while maintaining independent validity masks.
void buildProjectiveLayers(const Image& image_a, const Image& image_b,
                           const Mat3& b_to_a, int& canvas_w, int& canvas_h,
                           Image& warped_a, Image& warped_b,
                           std::vector<std::uint8_t>& valid_a,
                           std::vector<std::uint8_t>& valid_b) {
    const std::array<std::array<double,2>,4> corners_b{{
        {0,0}, {static_cast<double>(image_b.width-1),0},
        {static_cast<double>(image_b.width-1),static_cast<double>(image_b.height-1)},
        {0,static_cast<double>(image_b.height-1)}}};
    double min_x=0.0,min_y=0.0,max_x=image_a.width-1.0,max_y=image_a.height-1.0;
    for (const auto& p:corners_b) {
        double x,y;
        if (!transform(b_to_a,p[0],p[1],x,y))
            throw std::runtime_error("The projective transform is invalid when computing panorama bounds.");
        min_x=std::min(min_x,x); min_y=std::min(min_y,y);
        max_x=std::max(max_x,x); max_y=std::max(max_y,y);
    }
    const int margin=Config::canvas_margin;
    canvas_w=static_cast<int>(std::ceil(max_x)-std::floor(min_x))+1+2*margin;
    canvas_h=static_cast<int>(std::ceil(max_y)-std::floor(min_y))+1+2*margin;
    if (canvas_w<=0 || canvas_h<=0 || canvas_w>Config::max_canvas_dimension ||
        canvas_h>Config::max_canvas_dimension ||
        static_cast<std::uint64_t>(canvas_w)*canvas_h>Config::max_canvas_pixels)
        throw std::runtime_error("The panorama canvas exceeds the permitted limit; the unstable Homography is rejected.");
    const double tx=-std::floor(min_x)+margin, ty=-std::floor(min_y)+margin;
    Mat3 a_to_canvas; a_to_canvas.v={1,0,tx,0,1,ty,0,0,1};
    const Mat3 b_to_canvas=multiply(a_to_canvas,b_to_a);
    Mat3 canvas_to_a,canvas_to_b;
    if (!invert3x3(a_to_canvas,canvas_to_a) || !invert3x3(b_to_canvas,canvas_to_b))
        throw std::runtime_error("Cannot invert the transform from the image to the output canvas.");
    const std::size_t count=static_cast<std::size_t>(canvas_w)*canvas_h;
    warped_a.width=warped_b.width=canvas_w; warped_a.height=warped_b.height=canvas_h;
    warped_a.pixels.assign(count*3,0); warped_b.pixels.assign(count*3,0);
    valid_a.assign(count,0); valid_b.assign(count,0);
    for (int y=0;y<canvas_h;++y) for (int x=0;x<canvas_w;++x) {
        double ax,ay,bx,by;
        const bool inside_a=transform(canvas_to_a,x,y,ax,ay) && ax>=0 && ay>=0 &&
            ax<=image_a.width-1.0 && ay<=image_a.height-1.0;
        const bool inside_b=transform(canvas_to_b,x,y,bx,by) && bx>=0 && by>=0 &&
            bx<=image_b.width-1.0 && by<=image_b.height-1.0;
        const std::size_t idx=static_cast<std::size_t>(y)*canvas_w+x;
        if (inside_a) {
            const auto rgb=bilinearRgb(image_a,ax,ay); auto* dst=warped_a.pixel(x,y);
            for (int c=0;c<3;++c) dst[c]=static_cast<std::uint8_t>(std::clamp(std::lround(rgb[c]),0L,255L));
            valid_a[idx]=1;
        }
        if (inside_b) {
            const auto rgb=bilinearRgb(image_b,bx,by); auto* dst=warped_b.pixel(x,y);
            for (int c=0;c<3;++c) dst[c]=static_cast<std::uint8_t>(std::clamp(std::lround(rgb[c]),0L,255L));
            valid_b[idx]=1;
        }
    }
}


struct ResidualSummary {
    std::size_t valid_points = 0;
    double rmse_px = 0.0;              // Trimmed RMSE over all successfully projected matches.
    double p90_px = 0.0;               // 90th percentile over all successfully projected matches.
    std::size_t consistent_points = 0; // Error does not exceed the fixed threshold normalized by scale.
    double consistency_ratio = 0.0;
    double consistent_rmse_px = 0.0;
    double consistent_p90_px = 0.0;
    bool valid = false;
    bool consensus_valid = false;
};

// Summarizes finite geometric residuals with count, RMSE, median, and percentile statistics.
// -----------------------------------------------------------------------------
// 6) Post-warp hold-out evaluation and residual summaries
// -----------------------------------------------------------------------------
ResidualSummary summarizeResiduals(std::vector<double> errors, std::size_t expected_points,
                                   double consistency_threshold_px = 0.0) {
    ResidualSummary summary;
    errors.erase(std::remove_if(errors.begin(), errors.end(), [](double e) {
        return !std::isfinite(e) || e < 0.0 || e >= 1e11;
    }), errors.end());
    summary.valid_points = errors.size();
    if (errors.size() < std::max<std::size_t>(4, expected_points * 4 / 5)) return summary;
    std::sort(errors.begin(), errors.end());
    const std::size_t keep = std::max<std::size_t>(1,
        static_cast<std::size_t>(std::floor(errors.size() * 0.85)));
    double sum2 = 0.0;
    for (std::size_t i = 0; i < keep; ++i) sum2 += errors[i] * errors[i];
    summary.rmse_px = std::sqrt(sum2 / keep);
    summary.p90_px = errors[std::min(errors.size() - 1,
        static_cast<std::size_t>(std::floor(0.90 * (errors.size() - 1))))];
    summary.valid = std::isfinite(summary.rmse_px) && std::isfinite(summary.p90_px);

    if (consistency_threshold_px > 0.0 && std::isfinite(consistency_threshold_px)) {
        std::vector<double> consistent;
        for (double error : errors) {
            if (error <= consistency_threshold_px) consistent.push_back(error);
        }
        summary.consistent_points = consistent.size();
        summary.consistency_ratio = static_cast<double>(consistent.size()) / errors.size();
        if (consistent.size() >= Config::model_selection_min_consistent_matches) {
            double inlier_sum2 = 0.0;
            for (double error : consistent) inlier_sum2 += error * error;
            summary.consistent_rmse_px = std::sqrt(inlier_sum2 / consistent.size());
            const std::size_t p90_index = std::min(consistent.size() - 1,
                static_cast<std::size_t>(std::floor(0.90 * (consistent.size() - 1))));
            summary.consistent_p90_px = consistent[p90_index];
            summary.consensus_valid = std::isfinite(summary.consistent_rmse_px) &&
                                      std::isfinite(summary.consistent_p90_px);
        }
    }
    return summary;
}

// Evaluates a B-to-A Homography on held-out points without refitting the model.
ResidualSummary evaluateProjectiveHoldout(
    const Mat3& b_to_a, const std::vector<PointCorrespondence>& points,
    double consistency_threshold_px) {
    Mat3 a_to_b;
    if (points.empty() || !invert3x3(b_to_a, a_to_b)) return {};
    std::vector<double> errors;
    errors.reserve(points.size());
    for (const auto& p : points) {
        double ax = 0.0, ay = 0.0, bx = 0.0, by = 0.0;
        if (!transform(b_to_a, p.bx, p.by, ax, ay) ||
            !transform(a_to_b, p.ax, p.ay, bx, by)) continue;
        const double forward = std::hypot(ax - p.ax, ay - p.ay);
        const double backward = std::hypot(bx - p.bx, by - p.by);
        errors.push_back(std::sqrt(0.5 * (forward * forward + backward * backward)));
    }
    return summarizeResiduals(std::move(errors), points.size(), consistency_threshold_px);
}

ResidualSummary evaluateSphericalHoldout(
    const Image& image_a, const Image& image_b, const SphericalModel& model,
    const std::vector<PointCorrespondence>& points,
    const LocalWarpField* local_warp = nullptr,
    double consistency_threshold_px = 0.0) {
    std::vector<double> errors;
    errors.reserve(points.size());
    for (const auto& p : points) {
        double ax = 0.0, ay = 0.0, bx = 0.0, by = 0.0;
        double theta_a = 0.0, phi_a = 0.0, theta_b = 0.0, phi_b = 0.0;
        if (!projectPointToSphericalCanvas(image_a, model.camera_a, model,
                p.ax, p.ay, ax, ay, theta_a, phi_a) ||
            !projectPointToSphericalCanvas(image_b, model.camera_b, model,
                p.bx, p.by, bx, by, theta_b, phi_b)) continue;
        if (local_warp && local_warp->accepted && !local_warp->empty()) {
            double dx = 0.0, dy = 0.0;
            sampleLocalWarp(*local_warp, bx, by, dx, dy);
            bx += dx;
            by += dy;
        }
        errors.push_back(std::hypot(ax - bx, ay - by));
    }
    return summarizeResiduals(std::move(errors), points.size(), consistency_threshold_px);
}

} // End anonymous namespace

// Selects a validated camera path, warps layers, compensates exposure, computes a seam, blends, and crops.
// High-level stage-6 controller: validate geometry, build layers, correct exposure, select seam,
// blend around it, retain valid content and optionally export diagnostics.
// Main rendering stage: project both images, build validity/exposure maps, choose a seam, blend pyramids, and crop.
// -----------------------------------------------------------------------------
// 7) Public renderer orchestration
// Order: choose geometry -> build layers -> exposure -> seam -> blend -> crop.
// -----------------------------------------------------------------------------
// Renderer orchestration: compare validated global geometry candidates, compute shared
// canvas bounds, and warp both images with validity masks. Apply local parallax correction
// only if its independent validation passes. Then estimate exposure, build seam-risk data,
// find a low-cost seam, multi-band blend its neighbourhood, and crop to valid content.
// Optional diagnostics expose intermediate layers/masks for tests and debugging.
Image warpAndBlend(const Image& image_a, const Image& image_b, const Mat3& b_to_a,
                   const std::vector<PointCorrespondence>& inlier_correspondences,
                   bool* used_spherical_warp, double* estimated_focal_px,
                   double* camera_fit_rmse_px,
                   CameraFitDiagnostics* camera_diagnostics,
                   const std::vector<PointCorrespondence>& model_validation_correspondences,
                   GeometryModelDiagnostics* model_diagnostics,
                   int working_dimension,
                   PanoramaCropDiagnostics* crop_diagnostics,
                   WarpDiagnostics* warp_diagnostics) {
    if (image_a.empty() || image_b.empty())
        throw std::runtime_error("An input image is empty at the warping-and-blending stage.");

    int canvas_w=0, canvas_h=0;
    Image warped_a, warped_b;
    std::vector<std::uint8_t> valid_a, valid_b;
    SphericalModel spherical;
    double camera_fit_rmse = 0.0;
    CameraFitDiagnostics local_camera_diagnostics;
    CameraFitDiagnostics& diagnostics = camera_diagnostics ? *camera_diagnostics : local_camera_diagnostics;
    const bool spherical_candidate = estimateSphericalModel(
        image_a, image_b, b_to_a, inlier_correspondences, spherical,
        camera_fit_rmse, diagnostics, working_dimension);

    GeometryModelDiagnostics model;
    model.validation_matches = model_validation_correspondences.size();
    const double max_dimension = static_cast<double>(std::max({
        image_a.width, image_a.height, image_b.width, image_b.height}));
    diagnostics.local_parallax_min_gain_threshold_px =
        localWarpMinimumGainThresholdPx(max_dimension, working_dimension);
    const double model_consistency_threshold = scaleReferencePixelThreshold(
        Config::ransac_reprojection_threshold_reference_px,
        max_dimension, working_dimension);
    const ResidualSummary homography_validation = evaluateProjectiveHoldout(
        b_to_a, model_validation_correspondences, model_consistency_threshold);
    if (homography_validation.valid) {
        model.homography_valid_points = homography_validation.valid_points;
        model.homography_consistent_points = homography_validation.consistent_points;
        model.homography_consistency_ratio = homography_validation.consistency_ratio;
        model.homography_validation_rmse_px = homography_validation.consistent_rmse_px;
        model.homography_validation_p90_px = homography_validation.consistent_p90_px;
        model.homography_raw_trimmed_rmse_px = homography_validation.rmse_px;
        model.homography_raw_p90_px = homography_validation.p90_px;
        model.homography_candidate_valid = homography_validation.consensus_valid;
    }
    ResidualSummary spherical_validation;
    if (spherical_candidate && !model_validation_correspondences.empty()) {
        spherical_validation = evaluateSphericalHoldout(
            image_a, image_b, spherical, model_validation_correspondences,
            nullptr, model_consistency_threshold);
        if (spherical_validation.valid) {
            model.spherical_valid_points = spherical_validation.valid_points;
            model.spherical_consistent_points = spherical_validation.consistent_points;
            model.spherical_consistency_ratio = spherical_validation.consistency_ratio;
            model.spherical_validation_rmse_px = spherical_validation.consistent_rmse_px;
            model.spherical_validation_p90_px = spherical_validation.consistent_p90_px;
            model.spherical_raw_trimmed_rmse_px = spherical_validation.rmse_px;
            model.spherical_raw_p90_px = spherical_validation.p90_px;
            model.spherical_candidate_valid = spherical_validation.consensus_valid;
        }
    }

    const ModelSelectionEvidence homography_evidence{
        homography_validation.consensus_valid,
        homography_validation.consistency_ratio,
        homography_validation.consistent_rmse_px,
        homography_validation.consistent_p90_px};
    const ModelSelectionEvidence spherical_evidence{
        spherical_validation.consensus_valid,
        spherical_validation.consistency_ratio,
        spherical_validation.consistent_rmse_px,
        spherical_validation.consistent_p90_px};
    const GlobalModelSelectionDecision selection = selectGlobalGeometryModel(
        homography_evidence, spherical_evidence, model_consistency_threshold,
        Config::spherical_min_score_improvement);
    model.homography_score = selection.homography_score;
    model.spherical_score = selection.spherical_score;
    model.spherical_score_gain = selection.spherical_score_gain;
    model.spherical_required_score_gain = selection.required_spherical_gain;
    const bool use_spherical = selection.use_spherical;
    model.decision = selection.reason;

    if (model_diagnostics) *model_diagnostics = model;
    if (used_spherical_warp) *used_spherical_warp = use_spherical;
    if (estimated_focal_px) *estimated_focal_px = use_spherical ? spherical.focal : 0.0;
    if (camera_fit_rmse_px) *camera_fit_rmse_px =
        diagnostics.status == "accepted" ? camera_fit_rmse : diagnostics.final_rmse_px;
    std::vector<float> parallax_risk;
    if (use_spherical) {
        canvas_w=spherical.width; canvas_h=spherical.height;
        LocalWarpField local_warp;
        if (!inlier_correspondences.empty()) {
            local_warp = estimateValidatedLocalParallaxWarp(
                image_a, image_b, spherical, inlier_correspondences, diagnostics,
                working_dimension);
        }
        if (local_warp.accepted) {
            if (model_validation_correspondences.size() < 8) {
                local_warp.accepted = false;
                diagnostics.local_parallax_warp_decision = "rejected_external_holdout_insufficient";
                diagnostics.local_parallax_warp_rejection_reason =
                    "The pre-RANSAC spatial holdout is too small to validate the local correction independently.";
            } else {
                const ResidualSummary before = evaluateSphericalHoldout(
                    image_a, image_b, spherical, model_validation_correspondences,
                    nullptr, model_consistency_threshold);
                const ResidualSummary after = evaluateSphericalHoldout(
                    image_a, image_b, spherical, model_validation_correspondences,
                    &local_warp, model_consistency_threshold);
                const double min_gain_px = localWarpMinimumGainThresholdPx(
                    max_dimension, working_dimension);
                diagnostics.local_parallax_min_gain_threshold_px = min_gain_px;
                const bool external_improvement = before.valid && after.valid &&
                    before.valid_points == after.valid_points &&
                    (before.rmse_px - after.rmse_px) >= min_gain_px &&
                    after.rmse_px <= before.rmse_px * 0.90 &&
                    after.p90_px <= before.p90_px * 1.05;
                if (!external_improvement) {
                    local_warp.accepted = false;
                    diagnostics.local_parallax_warp_decision = "rejected_by_external_model_holdout";
                    diagnostics.local_parallax_warp_rejection_reason =
                        "The local correction does not sufficiently reduce error on the spatial holdout split before RANSAC.";
                } else {
                    diagnostics.local_parallax_warp_decision = "accepted_by_internal_and_external_holdout";
                    diagnostics.local_parallax_external_validation_rmse_before_px = before.rmse_px;
                    diagnostics.local_parallax_external_validation_rmse_after_px = after.rmse_px;
                    diagnostics.local_parallax_external_validation_p90_before_px = before.p90_px;
                    diagnostics.local_parallax_external_validation_p90_after_px = after.p90_px;
                    model.selected_validation_rmse_px = after.consistent_rmse_px;
                    model.selected_validation_p90_px = after.consistent_p90_px;
                    model.selected_validation_points = after.valid_points;
                    model.selected_consistent_points = after.consistent_points;
                    model.selected_consistency_ratio = after.consistency_ratio;
                    model.selected_raw_trimmed_rmse_px = after.rmse_px;
                    model.selected_raw_p90_px = after.p90_px;
                }
            }
        }
        model.selected_model = local_warp.accepted
            ? "spherical_camera+validated_local_residual" : "spherical_camera";
        if (model.selected_validation_points == 0 && spherical_validation.valid) {
            model.selected_validation_rmse_px = spherical_validation.consistent_rmse_px;
            model.selected_validation_p90_px = spherical_validation.consistent_p90_px;
            model.selected_validation_points = spherical_validation.valid_points;
            model.selected_consistent_points = spherical_validation.consistent_points;
            model.selected_consistency_ratio = spherical_validation.consistency_ratio;
            model.selected_raw_trimmed_rmse_px = spherical_validation.rmse_px;
            model.selected_raw_p90_px = spherical_validation.p90_px;
        }
        if (model_diagnostics) *model_diagnostics = model;

        buildSphericalLayer(image_a,spherical.camera_a,spherical,warped_a,valid_a);
        buildSphericalLayer(image_b,spherical.camera_b,spherical,warped_b,valid_b,
                            local_warp.accepted ? &local_warp : nullptr);
        if (!inlier_correspondences.empty()) {
            ParallaxRiskMap risk = makeSphericalParallaxRiskMap(
                image_a, image_b, spherical, inlier_correspondences,
                local_warp.accepted ? &local_warp : nullptr, diagnostics, working_dimension);
            parallax_risk = std::move(risk.values);
        }
    } else {
        model.selected_model = "global_homography";
        if (homography_validation.valid) {
            model.selected_validation_rmse_px = homography_validation.consistent_rmse_px;
            model.selected_validation_p90_px = homography_validation.consistent_p90_px;
            model.selected_validation_points = homography_validation.valid_points;
            model.selected_consistent_points = homography_validation.consistent_points;
            model.selected_consistency_ratio = homography_validation.consistency_ratio;
            model.selected_raw_trimmed_rmse_px = homography_validation.rmse_px;
            model.selected_raw_p90_px = homography_validation.p90_px;
        }
        if (model_diagnostics) *model_diagnostics = model;
        buildProjectiveLayers(image_a, image_b, b_to_a, canvas_w, canvas_h,
                              warped_a, warped_b, valid_a, valid_b);
        if (model_diagnostics) *model_diagnostics = model;
    }

    const std::size_t pixel_count=static_cast<std::size_t>(canvas_w)*canvas_h;
    std::vector<std::uint8_t> valid_union(pixel_count,0);
    for (std::size_t i=0;i<pixel_count;++i)
        valid_union[i]=static_cast<std::uint8_t>(valid_a[i] || valid_b[i]);

    const float exposure_gain=robustLumaGain(
        warped_a,warped_b,valid_a,valid_b,canvas_w,canvas_h);
    applyLumaGain(warped_b,valid_b,exposure_gain);

    SeamPathDiagnostics seam_path_diagnostics;
    const std::vector<int> seam = findVerticalSeam(
        warped_a, warped_b, valid_a, valid_b, canvas_w, canvas_h,
        parallax_risk, &seam_path_diagnostics);
    if (camera_diagnostics && !parallax_risk.empty()) {
        camera_diagnostics->seam_risk_mean = meanRiskAlongSeam(
            seam, parallax_risk, canvas_w, canvas_h,
            &camera_diagnostics->seam_risk_max);
    }

    Image panorama;
    panorama.width=canvas_w; panorama.height=canvas_h;
    panorama.pixels.assign(pixel_count*3,0);
    int seam_min=canvas_w,seam_max=-1;
    for (int y=0;y<canvas_h;++y) {
        seam_min=std::min(seam_min,seam[static_cast<std::size_t>(y)]);
        seam_max=std::max(seam_max,seam[static_cast<std::size_t>(y)]);
        for (int x=0;x<canvas_w;++x) {
            const std::size_t idx=static_cast<std::size_t>(y)*canvas_w+x;
            const bool va=valid_a[idx]!=0, vb=valid_b[idx]!=0;
            if (!va && !vb) continue;
            const bool choose_b=vb && (!va || x>seam[static_cast<std::size_t>(y)]);
            const auto* src=choose_b?warped_b.pixel(x,y):warped_a.pixel(x,y);
            auto* dst=panorama.pixel(x,y);
            std::copy(src,src+3,dst);
        }
    }

    const RuntimeScaleConfig scale_config = makeRuntimeScaleConfig(
        std::max(image_a.width, image_b.width), std::max(image_a.height, image_b.height));
    const int blend_radius = scale_config.blend_radius_px;
    if (camera_diagnostics) {
        camera_diagnostics->blend_radius_px = blend_radius;
        camera_diagnostics->blend_pyramid_levels = scale_config.blend_max_levels;
    }
    const int patch_x0=std::max(0,seam_min-blend_radius-4);
    const int patch_x1=std::min(canvas_w-1,seam_max+blend_radius+4);
    if (seam_max>=seam_min && patch_x1-patch_x0>=8) {
        Image patch=detail::multibandBlendPatch(warped_a,warped_b,valid_a,valid_b,seam,
            canvas_w,canvas_h,patch_x0,0,patch_x1-patch_x0+1,canvas_h,
            blend_radius,scale_config.blend_max_levels,parallax_risk);
        for (int y=0;y<canvas_h;++y) {
            auto* dst=panorama.pixel(patch_x0,y);
            const auto* src=patch.pixel(0,y);
            std::copy(src,src+static_cast<std::size_t>(patch.width)*3,dst);
        }
    }

    if (warp_diagnostics) {
        warp_diagnostics->canvas_width = canvas_w;
        warp_diagnostics->canvas_height = canvas_h;
        warp_diagnostics->warped_a = warped_a;
        warp_diagnostics->warped_b = warped_b;
        warp_diagnostics->panorama_before_crop = panorama;
        warp_diagnostics->valid_a = valid_a;
        warp_diagnostics->valid_b = valid_b;
        warp_diagnostics->source_ownership.assign(pixel_count, 0);
        warp_diagnostics->overlap_mask.assign(pixel_count, 0);
        warp_diagnostics->seam_mask.assign(pixel_count, 0);
        warp_diagnostics->seam_x_by_row = seam;
        warp_diagnostics->seam_valid_overlap_rows = seam_path_diagnostics.valid_overlap_rows;
        warp_diagnostics->seam_invalid_rows = seam_path_diagnostics.invalid_rows;
        warp_diagnostics->seam_mean_color_difference = seam_path_diagnostics.mean_color_difference;
        for (int y = 0; y < canvas_h; ++y) {
            const int sx = std::clamp(seam[static_cast<std::size_t>(y)], 0, canvas_w - 1);
            warp_diagnostics->seam_mask[static_cast<std::size_t>(y) * canvas_w + sx] = 255;
            for (int x = 0; x < canvas_w; ++x) {
                const std::size_t idx = static_cast<std::size_t>(y) * canvas_w + x;
                const bool va = valid_a[idx] != 0;
                const bool vb = valid_b[idx] != 0;
                if (va && vb) warp_diagnostics->overlap_mask[idx] = 255;
                if (!va && !vb) warp_diagnostics->source_ownership[idx] = 0;
                else if (vb && (!va || x > sx)) warp_diagnostics->source_ownership[idx] = 2;
                else warp_diagnostics->source_ownership[idx] = 1;
            }
        }
    }

    if (Config::preserve_all_valid_content_crop) {
        std::size_t valid_before_crop = 0;
        const Rect crop = validContentBounds(valid_union, canvas_w, canvas_h,
                                             &valid_before_crop);
        Image cropped;
        cropped.width = crop.width;
        cropped.height = crop.height;
        cropped.pixels.resize(static_cast<std::size_t>(crop.width) * crop.height * 3);
        for (int y = 0; y < crop.height; ++y) {
            const auto* src = panorama.pixel(crop.x, crop.y + y);
            auto* dst = cropped.pixel(0, y);
            std::copy(src, src + static_cast<std::size_t>(crop.width) * 3, dst);
        }

        std::size_t retained_valid_pixels = 0;
        for (int y = 0; y < crop.height; ++y) {
            const std::size_t row = static_cast<std::size_t>(crop.y + y) * canvas_w + crop.x;
            for (int x = 0; x < crop.width; ++x)
                retained_valid_pixels += valid_union[row + static_cast<std::size_t>(x)] != 0 ? 1u : 0u;
        }
        if (crop_diagnostics) {
            crop_diagnostics->canvas_width = canvas_w;
            crop_diagnostics->canvas_height = canvas_h;
            crop_diagnostics->crop_x = crop.x;
            crop_diagnostics->crop_y = crop.y;
            crop_diagnostics->crop_width = crop.width;
            crop_diagnostics->crop_height = crop.height;
            crop_diagnostics->valid_pixels_before_crop = valid_before_crop;
            crop_diagnostics->valid_pixels_retained = retained_valid_pixels;
            crop_diagnostics->valid_pixel_retention_ratio = valid_before_crop > 0
                ? static_cast<double>(retained_valid_pixels) / valid_before_crop : 1.0;
            crop_diagnostics->policy = "preserve_all_valid_content";
        }
        return cropped;
    }

    if (crop_diagnostics) {
        std::size_t valid_count = 0;
        for (std::uint8_t value : valid_union) valid_count += value != 0 ? 1u : 0u;
        crop_diagnostics->canvas_width = canvas_w;
        crop_diagnostics->canvas_height = canvas_h;
        crop_diagnostics->crop_x = 0;
        crop_diagnostics->crop_y = 0;
        crop_diagnostics->crop_width = canvas_w;
        crop_diagnostics->crop_height = canvas_h;
        crop_diagnostics->valid_pixels_before_crop = valid_count;
        crop_diagnostics->valid_pixels_retained = valid_count;
        crop_diagnostics->valid_pixel_retention_ratio = 1.0;
        crop_diagnostics->policy = "no_crop";
    }
    return panorama;
}

} // End namespace stitch
