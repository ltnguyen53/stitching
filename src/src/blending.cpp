// Seam-local multi-band blending implementation.
// This module is intentionally private to the stitching library.
#include "blending.hpp"


#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <utility>
#include <vector>

namespace stitch::detail {
namespace {

struct FloatImage {
    int width = 0;
    int height = 0;
    int channels = 3;
    std::vector<float> pixels;

    FloatImage() = default;
    FloatImage(int w, int h, int c)
        : width(w), height(h), channels(c),
          pixels(static_cast<std::size_t>(w) * h * c, 0.0f) {}

    // Returns a mutable channel reference in the packed FloatImage row-major buffer.
    float& at(int x, int y, int c = 0) {
        return pixels[(static_cast<std::size_t>(y) * width + x) * channels + c];
    }
    // Reads one channel from the packed FloatImage row-major buffer.
    float at(int x, int y, int c = 0) const {
        return pixels[(static_cast<std::size_t>(y) * width + x) * channels + c];
    }
};

// Mirrors a sample index at image boundaries using OpenCV-style reflect-101 behavior.
int reflect101(int p, int length) {
    if (length <= 1) return 0;
    while (p < 0 || p >= length) {
        if (p < 0) p = -p;
        else p = 2 * length - p - 2;
    }
    return p;
}

// Builds one Gaussian-pyramid level using a separable 5-tap binomial low-pass kernel before decimation.
FloatImage gaussianDownsample(const FloatImage& source) {
    static constexpr float kernel[5] = {1.0f/16.0f, 4.0f/16.0f, 6.0f/16.0f,
                                        4.0f/16.0f, 1.0f/16.0f};
    FloatImage horizontal(source.width, source.height, source.channels);
    for (int y = 0; y < source.height; ++y) {
        for (int x = 0; x < source.width; ++x) {
            for (int c = 0; c < source.channels; ++c) {
                float sum = 0.0f;
                for (int k = -2; k <= 2; ++k)
                    sum += kernel[k+2] * source.at(reflect101(x+k, source.width), y, c);
                horizontal.at(x,y,c) = sum;
            }
        }
    }

    const int out_w = std::max(1, (source.width + 1) / 2);
    const int out_h = std::max(1, (source.height + 1) / 2);
    FloatImage output(out_w, out_h, source.channels);
    for (int y = 0; y < out_h; ++y) {
        const int sy = 2 * y;
        for (int x = 0; x < out_w; ++x) {
            const int sx = 2 * x;
            for (int c = 0; c < source.channels; ++c) {
                float sum = 0.0f;
                for (int k = -2; k <= 2; ++k)
                    sum += kernel[k+2] * horizontal.at(sx, reflect101(sy+k, source.height), c);
                output.at(x,y,c) = sum;
            }
        }
    }
    return output;
}

// Expands a pyramid level to a target size with bilinear interpolation for Laplacian reconstruction.
FloatImage upsampleBilinear(const FloatImage& source, int out_w, int out_h) {
    FloatImage output(out_w, out_h, source.channels);
    const double sx = static_cast<double>(source.width) / out_w;
    const double sy = static_cast<double>(source.height) / out_h;
    for (int y = 0; y < out_h; ++y) {
        const double fy = (y + 0.5) * sy - 0.5;
        const int y0_unclamped = static_cast<int>(std::floor(fy));
        const int y0 = std::clamp(y0_unclamped, 0, source.height - 1);
        const int y1 = std::clamp(y0_unclamped + 1, 0, source.height - 1);
        const float ay = static_cast<float>(std::clamp(fy - y0_unclamped, 0.0, 1.0));
        for (int x = 0; x < out_w; ++x) {
            const double fx = (x + 0.5) * sx - 0.5;
            const int x0_unclamped = static_cast<int>(std::floor(fx));
            const int x0 = std::clamp(x0_unclamped, 0, source.width - 1);
            const int x1 = std::clamp(x0_unclamped + 1, 0, source.width - 1);
            const float ax = static_cast<float>(std::clamp(fx - x0_unclamped, 0.0, 1.0));
            for (int c = 0; c < source.channels; ++c) {
                const float top = source.at(x0,y0,c) * (1.0f-ax) + source.at(x1,y0,c) * ax;
                const float bottom = source.at(x0,y1,c) * (1.0f-ax) + source.at(x1,y1,c) * ax;
                output.at(x,y,c) = top * (1.0f-ay) + bottom * ay;
            }
        }
    }
    return output;
}

// Estimates a robust brightness ratio from valid overlap pixels, ignoring saturated/unstable samples.

} // namespace

// Blend directly in RGB with a smooth spatial feather mask, without image pyramids.
Image featherBlendPatch(const Image& a, const Image& b,
                         const std::vector<std::uint8_t>& valid_a,
                         const std::vector<std::uint8_t>& valid_b,
                         const std::vector<int>& seam,
                         int full_width,
                         int x0, int y0, int patch_width, int patch_height,
                         int blend_radius) {
    Image output;
    output.width = patch_width;
    output.height = patch_height;
    output.pixels.resize(static_cast<std::size_t>(patch_width) * patch_height * 3);
    const float safe_radius = static_cast<float>(std::max(1, blend_radius));
    for (int py = 0; py < patch_height; ++py) {
        const int y = y0 + py;
        for (int px = 0; px < patch_width; ++px) {
            const int x = x0 + px;
            const std::size_t full_index = static_cast<std::size_t>(y) * full_width + x;
            const bool va = valid_a[full_index] != 0;
            const bool vb = valid_b[full_index] != 0;
            const auto* pa = va ? a.pixel(x, y) : (vb ? b.pixel(x, y) : nullptr);
            const auto* pb = vb ? b.pixel(x, y) : (va ? a.pixel(x, y) : nullptr);
            float t = 0.0f;
            if (va && vb) {
                const float signed_distance = static_cast<float>(x - seam[static_cast<std::size_t>(y)]);
                t = std::clamp(0.5f + signed_distance / (2.0f * safe_radius), 0.0f, 1.0f);
                t = t * t * (3.0f - 2.0f * t);
            } else if (vb) {
                t = 1.0f;
            }
            auto* destination = output.pixel(px, py);
            for (int c = 0; c < 3; ++c) {
                const float av = pa ? static_cast<float>(pa[c]) : 0.0f;
                const float bv = pb ? static_cast<float>(pb[c]) : av;
                destination[c] = static_cast<std::uint8_t>(std::clamp(
                    std::lround(av * (1.0f - t) + bv * t), 0L, 255L));
            }
        }
    }
    return output;
}

// Blend a seam-local patch at multiple spatial frequencies. Gaussian pyramids represent
// low-frequency content; Laplacian levels retain band-pass detail. A soft seam mask selects
// contributions from A and B at every level, then pyramid reconstruction forms the patch.
// Limiting the operation to the seam neighbourhood avoids full-canvas pyramid cost.
Image multibandBlendPatch(const Image& a, const Image& b,
                          const std::vector<std::uint8_t>& valid_a,
                          const std::vector<std::uint8_t>& valid_b,
                          const std::vector<int>& seam,
                          int full_width,
                          int x0, int y0, int patch_width, int patch_height,
                          int blend_radius, int max_pyramid_levels) {
    FloatImage base_a(patch_width, patch_height, 3);
    FloatImage base_b(patch_width, patch_height, 3);
    FloatImage base_mask(patch_width, patch_height, 1);

    for (int py = 0; py < patch_height; ++py) {
        const int y = y0 + py;
        for (int px = 0; px < patch_width; ++px) {
            const int x = x0 + px;
            const std::size_t i = static_cast<std::size_t>(y)*full_width+x;
            const bool va = valid_a[i] != 0;
            const bool vb = valid_b[i] != 0;
            const auto* pa = va ? a.pixel(x,y) : (vb ? b.pixel(x,y) : nullptr);
            const auto* pb = vb ? b.pixel(x,y) : (va ? a.pixel(x,y) : nullptr);
            for (int c = 0; c < 3; ++c) {
                base_a.at(px,py,c) = pa ? static_cast<float>(pa[c]) : 0.0f;
                base_b.at(px,py,c) = pb ? static_cast<float>(pb[c]) : 0.0f;
            }
            float t = 0.0f;
            if (va && vb) {
                const float signed_distance = static_cast<float>(x - seam[static_cast<std::size_t>(y)]);
                t = std::clamp(0.5f + signed_distance / (2.0f * blend_radius), 0.0f, 1.0f);
                t = t*t*(3.0f - 2.0f*t); // Cubic smoothstep interpolation.
            } else if (vb) {
                t = 1.0f;
            }
            base_mask.at(px,py) = t;
        }
    }

    std::vector<FloatImage> ga{std::move(base_a)};
    std::vector<FloatImage> gb{std::move(base_b)};
    std::vector<FloatImage> gm{std::move(base_mask)};
    int levels = std::clamp(max_pyramid_levels, 3, 6);
    while (levels > 2 &&
           (std::min(patch_width, patch_height) >> levels) < 12) --levels;
    for (int level = 0; level < levels; ++level) {
        if (ga.back().width <= 2 || ga.back().height <= 2) break;
        ga.push_back(gaussianDownsample(ga.back()));
        gb.push_back(gaussianDownsample(gb.back()));
        gm.push_back(gaussianDownsample(gm.back()));
    }
    const int actual_levels = static_cast<int>(ga.size()) - 1;

    std::vector<FloatImage> lap_a;
    std::vector<FloatImage> lap_b;
    lap_a.reserve(static_cast<std::size_t>(actual_levels));
    lap_b.reserve(static_cast<std::size_t>(actual_levels));
    for (int level = 0; level < actual_levels; ++level) {
        FloatImage up_a = upsampleBilinear(ga[static_cast<std::size_t>(level+1)],
                                           ga[static_cast<std::size_t>(level)].width,
                                           ga[static_cast<std::size_t>(level)].height);
        FloatImage up_b = upsampleBilinear(gb[static_cast<std::size_t>(level+1)],
                                           gb[static_cast<std::size_t>(level)].width,
                                           gb[static_cast<std::size_t>(level)].height);
        FloatImage la(ga[static_cast<std::size_t>(level)].width,
                      ga[static_cast<std::size_t>(level)].height, 3);
        FloatImage lb(gb[static_cast<std::size_t>(level)].width,
                      gb[static_cast<std::size_t>(level)].height, 3);
        for (std::size_t i = 0; i < la.pixels.size(); ++i) {
            la.pixels[i] = ga[static_cast<std::size_t>(level)].pixels[i] - up_a.pixels[i];
            lb.pixels[i] = gb[static_cast<std::size_t>(level)].pixels[i] - up_b.pixels[i];
        }
        lap_a.push_back(std::move(la));
        lap_b.push_back(std::move(lb));
    }

    const int coarsest = actual_levels;
    FloatImage blended(ga[static_cast<std::size_t>(coarsest)].width,
                       ga[static_cast<std::size_t>(coarsest)].height, 3);
    const FloatImage& ca = ga[static_cast<std::size_t>(coarsest)];
    const FloatImage& cb = gb[static_cast<std::size_t>(coarsest)];
    const FloatImage& cm = gm[static_cast<std::size_t>(coarsest)];
    for (std::size_t pixel = 0; pixel < static_cast<std::size_t>(blended.width)*blended.height; ++pixel) {
        const float t = cm.pixels[pixel];
        for (int c = 0; c < 3; ++c) {
            const std::size_t i = pixel*3 + static_cast<std::size_t>(c);
            blended.pixels[i] = ca.pixels[i]*(1.0f-t) + cb.pixels[i]*t;
        }
    }

    for (int level = actual_levels - 1; level >= 0; --level) {
        FloatImage up = upsampleBilinear(blended,
            lap_a[static_cast<std::size_t>(level)].width,
            lap_a[static_cast<std::size_t>(level)].height);
        const FloatImage& la = lap_a[static_cast<std::size_t>(level)];
        const FloatImage& lb = lap_b[static_cast<std::size_t>(level)];
        const FloatImage& mask = gm[static_cast<std::size_t>(level)];
        for (std::size_t pixel = 0; pixel < static_cast<std::size_t>(up.width)*up.height; ++pixel) {
            const float t = mask.pixels[pixel];
            for (int c = 0; c < 3; ++c) {
                const std::size_t i = pixel*3 + static_cast<std::size_t>(c);
                up.pixels[i] += la.pixels[i]*(1.0f-t) + lb.pixels[i]*t;
            }
        }
        blended = std::move(up);
    }

    Image output;
    output.width = patch_width;
    output.height = patch_height;
    output.pixels.resize(static_cast<std::size_t>(patch_width)*patch_height*3);
    for (std::size_t i = 0; i < output.pixels.size(); ++i)
        output.pixels[i] = static_cast<std::uint8_t>(std::clamp(std::lround(blended.pixels[i]), 0L, 255L));
    return output;
}


} // namespace stitch::detail
