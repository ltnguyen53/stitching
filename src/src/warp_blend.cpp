// Homography-only rendering: inverse projective warp, exposure compensation, seam search,
// multi-band blending, diagnostics, and crop.
#include "stitch/warp_blend.hpp"
#include "stitch/config.hpp"
#include "blending.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <vector>

namespace stitch {
namespace {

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

// Computes grayscale intensity and spatial gradients used by seam-cost calculation.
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
// Seam costs combine appearance, gradients, and valid-overlap constraints.
// -----------------------------------------------------------------------------
struct SeamPathDiagnostics {
    std::size_t valid_overlap_rows = 0;
    std::size_t invalid_rows = 0;
    double mean_color_difference = 0.0;
};

// Dynamic-programming seam: per-pixel color/gradient/validity costs are accumulated
// row by row, then backtracked to obtain one seam x-coordinate for each canvas row.
// Find a top-to-bottom low-cost seam through the overlap using dynamic programming.
// Per-pixel cost combines image disagreement and gradient differences. Each row stores
// the cheapest predecessor from the previous row; backtracking from the cheapest final
// position reconstructs one seam x-coordinate per row.
std::vector<int> findVerticalSeam(const Image& a, const Image& b,
                                  const std::vector<std::uint8_t>& valid_a,
                                  const std::vector<std::uint8_t>& valid_b,
                                  int width, int height,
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
        return colour + 0.22*grad_diff + 0.018*edge + boundary_penalty;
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
// Simple row-wise overwrite baseline used only for ablation. It places a hard cut
// at the midpoint of each row's valid overlap and does not inspect image appearance.
std::vector<int> makeOverwriteSeam(const std::vector<std::uint8_t>& valid_a,
                                   const std::vector<std::uint8_t>& valid_b,
                                   int width, int height) {
    std::vector<int> seam(static_cast<std::size_t>(height), width / 2);
    for (int y = 0; y < height; ++y) {
        int left = width;
        int right = -1;
        for (int x = 0; x < width; ++x) {
            const std::size_t i = static_cast<std::size_t>(y) * width + x;
            if (valid_a[i] && valid_b[i]) {
                left = std::min(left, x);
                right = std::max(right, x);
            }
        }
        if (right >= left) seam[static_cast<std::size_t>(y)] = (left + right) / 2;
    }
    return seam;
}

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

} // namespace

Image warpAndBlend(const Image& image_a, const Image& image_b,
                   const Mat3& b_to_a,
                   PanoramaCropDiagnostics* crop_diagnostics,
                   WarpDiagnostics* warp_diagnostics,
                   const RenderOptions& options) {
    if (image_a.empty() || image_b.empty())
        throw std::invalid_argument("Both images must be valid before projective warping.");

    int canvas_width = 0;
    int canvas_height = 0;
    Image warped_a;
    Image warped_b;
    std::vector<std::uint8_t> valid_a;
    std::vector<std::uint8_t> valid_b;
    buildProjectiveLayers(image_a, image_b, b_to_a, canvas_width, canvas_height,
                          warped_a, warped_b, valid_a, valid_b);

    const std::size_t pixel_count = static_cast<std::size_t>(canvas_width) * canvas_height;
    std::vector<std::uint8_t> valid_union(pixel_count, 0);
    for (std::size_t i = 0; i < pixel_count; ++i)
        valid_union[i] = static_cast<std::uint8_t>(valid_a[i] || valid_b[i]);

    if (options.exposure_compensation) {
        const float exposure_gain = robustLumaGain(
            warped_a, warped_b, valid_a, valid_b, canvas_width, canvas_height);
        applyLumaGain(warped_b, valid_b, exposure_gain);
    }

    SeamPathDiagnostics seam_diagnostics;
    const std::vector<int> seam = options.dynamic_seam_finding
        ? findVerticalSeam(warped_a, warped_b, valid_a, valid_b,
                           canvas_width, canvas_height, &seam_diagnostics)
        : makeOverwriteSeam(valid_a, valid_b, canvas_width, canvas_height);

    Image panorama;
    panorama.width = canvas_width;
    panorama.height = canvas_height;
    panorama.pixels.assign(pixel_count * 3, 0);
    int seam_min = canvas_width;
    int seam_max = -1;
    for (int y = 0; y < canvas_height; ++y) {
        seam_min = std::min(seam_min, seam[static_cast<std::size_t>(y)]);
        seam_max = std::max(seam_max, seam[static_cast<std::size_t>(y)]);
        for (int x = 0; x < canvas_width; ++x) {
            const std::size_t index = static_cast<std::size_t>(y) * canvas_width + x;
            const bool has_a = valid_a[index] != 0;
            const bool has_b = valid_b[index] != 0;
            if (!has_a && !has_b) continue;
            const bool choose_b = has_b && (!has_a || x > seam[static_cast<std::size_t>(y)]);
            const auto* source = choose_b ? warped_b.pixel(x, y) : warped_a.pixel(x, y);
            std::copy(source, source + 3, panorama.pixel(x, y));
        }
    }

    const RuntimeScaleConfig blend_policy = makeRuntimeScaleConfig(
        std::max(image_a.width, image_b.width), std::max(image_a.height, image_b.height));
    const int blend_radius = blend_policy.blend_radius_px;
    const int patch_x0 = std::max(0, seam_min - blend_radius - 4);
    const int patch_x1 = std::min(canvas_width - 1, seam_max + blend_radius + 4);
    if (seam_max >= seam_min && patch_x1 - patch_x0 >= 8) {
        Image patch = options.multi_band_blending
            ? detail::multibandBlendPatch(
                warped_a, warped_b, valid_a, valid_b, seam,
                canvas_width, patch_x0, 0, patch_x1 - patch_x0 + 1, canvas_height,
                blend_radius, blend_policy.blend_max_levels)
            : detail::featherBlendPatch(
                warped_a, warped_b, valid_a, valid_b, seam,
                canvas_width, patch_x0, 0, patch_x1 - patch_x0 + 1, canvas_height,
                blend_radius);
        for (int y = 0; y < canvas_height; ++y) {
            auto* destination = panorama.pixel(patch_x0, y);
            const auto* source = patch.pixel(0, y);
            std::copy(source, source + static_cast<std::size_t>(patch.width) * 3, destination);
        }
    }

    if (warp_diagnostics) {
        warp_diagnostics->canvas_width = canvas_width;
        warp_diagnostics->canvas_height = canvas_height;
        warp_diagnostics->warped_a = warped_a;
        warp_diagnostics->warped_b = warped_b;
        warp_diagnostics->panorama_before_crop = panorama;
        warp_diagnostics->valid_a = valid_a;
        warp_diagnostics->valid_b = valid_b;
        warp_diagnostics->source_ownership.assign(pixel_count, 0);
        warp_diagnostics->overlap_mask.assign(pixel_count, 0);
        warp_diagnostics->seam_mask.assign(pixel_count, 0);
        warp_diagnostics->seam_x_by_row = seam;
        warp_diagnostics->seam_valid_overlap_rows = seam_diagnostics.valid_overlap_rows;
        warp_diagnostics->seam_invalid_rows = seam_diagnostics.invalid_rows;
        warp_diagnostics->seam_mean_color_difference = seam_diagnostics.mean_color_difference;
        for (int y = 0; y < canvas_height; ++y) {
            const int seam_x = std::clamp(seam[static_cast<std::size_t>(y)], 0, canvas_width - 1);
            warp_diagnostics->seam_mask[static_cast<std::size_t>(y) * canvas_width + seam_x] = 255;
            for (int x = 0; x < canvas_width; ++x) {
                const std::size_t index = static_cast<std::size_t>(y) * canvas_width + x;
                const bool has_a = valid_a[index] != 0;
                const bool has_b = valid_b[index] != 0;
                if (has_a && has_b) warp_diagnostics->overlap_mask[index] = 255;
                if (!has_a && !has_b) warp_diagnostics->source_ownership[index] = 0;
                else if (has_b && (!has_a || x > seam_x)) warp_diagnostics->source_ownership[index] = 2;
                else warp_diagnostics->source_ownership[index] = 1;
            }
        }
    }

    if (Config::preserve_all_valid_content_crop) {
        std::size_t valid_before_crop = 0;
        const Rect crop = validContentBounds(valid_union, canvas_width, canvas_height,
                                             &valid_before_crop);
        Image cropped;
        cropped.width = crop.width;
        cropped.height = crop.height;
        cropped.pixels.resize(static_cast<std::size_t>(crop.width) * crop.height * 3);
        for (int y = 0; y < crop.height; ++y) {
            const auto* source = panorama.pixel(crop.x, crop.y + y);
            auto* destination = cropped.pixel(0, y);
            std::copy(source, source + static_cast<std::size_t>(crop.width) * 3, destination);
        }

        std::size_t retained_valid_pixels = 0;
        for (int y = 0; y < crop.height; ++y) {
            const std::size_t row = static_cast<std::size_t>(crop.y + y) * canvas_width + crop.x;
            for (int x = 0; x < crop.width; ++x)
                retained_valid_pixels += valid_union[row + static_cast<std::size_t>(x)] != 0 ? 1u : 0u;
        }
        if (crop_diagnostics) {
            crop_diagnostics->canvas_width = canvas_width;
            crop_diagnostics->canvas_height = canvas_height;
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
        crop_diagnostics->canvas_width = canvas_width;
        crop_diagnostics->canvas_height = canvas_height;
        crop_diagnostics->crop_x = 0;
        crop_diagnostics->crop_y = 0;
        crop_diagnostics->crop_width = canvas_width;
        crop_diagnostics->crop_height = canvas_height;
        crop_diagnostics->valid_pixels_before_crop = valid_count;
        crop_diagnostics->valid_pixels_retained = valid_count;
        crop_diagnostics->valid_pixel_retention_ratio = 1.0;
        crop_diagnostics->policy = "no_crop";
    }
    return panorama;
}

} // namespace stitch
