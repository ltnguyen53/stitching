// Coordinate convention: image samples are pixel-centre coordinates. The +0.5/-0.5
// mapping below keeps pixel centres aligned when native and working resolutions differ.
// Large reductions use area averaging to avoid aliasing; smaller scale changes use bilinear
// interpolation. Feature locations are later mapped back to native-image coordinates.

#include "stitch/resample.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <stdexcept>


// MODULE OVERVIEW: Working-resolution module: resizes images for compute and provides pixel-center coordinate conversions between working and native image spaces.
namespace stitch {
namespace {

// Resizes an RGB image with bilinear interpolation for enlargement and general-purpose sampling.
Image resizeBilinear(const Image& source, int out_width, int out_height) {
    Image output;
    output.width = out_width;
    output.height = out_height;
    output.pixels.resize(static_cast<std::size_t>(out_width) * out_height * 3);

    for (int y = 0; y < out_height; ++y) {
        const double sy = std::clamp(
            (y + 0.5) * source.height / out_height - 0.5,
            0.0, static_cast<double>(source.height - 1));
        const int y0 = static_cast<int>(std::floor(sy));
        const int y1 = std::min(y0 + 1, source.height - 1);
        const double fy = sy - y0;
        for (int x = 0; x < out_width; ++x) {
            const double sx = std::clamp(
                (x + 0.5) * source.width / out_width - 0.5,
                0.0, static_cast<double>(source.width - 1));
            const int x0 = static_cast<int>(std::floor(sx));
            const int x1 = std::min(x0 + 1, source.width - 1);
            const double fx = sx - x0;
            const std::uint8_t* p00 = source.pixel(x0, y0);
            const std::uint8_t* p10 = source.pixel(x1, y0);
            const std::uint8_t* p01 = source.pixel(x0, y1);
            const std::uint8_t* p11 = source.pixel(x1, y1);
            std::uint8_t* dst = output.pixel(x, y);
            for (int c = 0; c < 3; ++c) {
                const double top = (1.0 - fx) * p00[c] + fx * p10[c];
                const double bottom = (1.0 - fx) * p01[c] + fx * p11[c];
                dst[c] = static_cast<std::uint8_t>(std::clamp(
                    std::lround((1.0 - fy) * top + fy * bottom), 0L, 255L));
            }
        }
    }
    return output;
}

// Resizes an RGB image using area-overlap weights to reduce aliasing during downsampling.
Image resizeArea(const Image& source, int out_width, int out_height) {
    Image output;
    output.width = out_width;
    output.height = out_height;
    output.pixels.resize(static_cast<std::size_t>(out_width) * out_height * 3);

    const double sx = static_cast<double>(source.width) / out_width;
    const double sy = static_cast<double>(source.height) / out_height;
    for (int oy = 0; oy < out_height; ++oy) {
        const double y_begin = oy * sy;
        const double y_end = (oy + 1) * sy;
        const int iy_begin = std::max(0, static_cast<int>(std::floor(y_begin)));
        const int iy_end = std::min(source.height - 1,
                                    static_cast<int>(std::ceil(y_end)) - 1);
        for (int ox = 0; ox < out_width; ++ox) {
            const double x_begin = ox * sx;
            const double x_end = (ox + 1) * sx;
            const int ix_begin = std::max(0, static_cast<int>(std::floor(x_begin)));
            const int ix_end = std::min(source.width - 1,
                                        static_cast<int>(std::ceil(x_end)) - 1);
            double sums[3]{};
            double total_weight = 0.0;
            for (int iy = iy_begin; iy <= iy_end; ++iy) {
                const double wy = std::max(0.0,
                    std::min(y_end, static_cast<double>(iy + 1)) -
                    std::max(y_begin, static_cast<double>(iy)));
                for (int ix = ix_begin; ix <= ix_end; ++ix) {
                    const double wx = std::max(0.0,
                        std::min(x_end, static_cast<double>(ix + 1)) -
                        std::max(x_begin, static_cast<double>(ix)));
                    const double weight = wx * wy;
                    if (weight <= 0.0) continue;
                    const std::uint8_t* src = source.pixel(ix, iy);
                    for (int c = 0; c < 3; ++c) sums[c] += weight * src[c];
                    total_weight += weight;
                }
            }
            std::uint8_t* dst = output.pixel(ox, oy);
            const double inv_weight = total_weight > 0.0 ? 1.0 / total_weight : 0.0;
            for (int c = 0; c < 3; ++c) {
                dst[c] = static_cast<std::uint8_t>(std::clamp(
                    std::lround(sums[c] * inv_weight), 0L, 255L));
            }
        }
    }
    return output;
}

} // End anonymous namespace

// Resizes by the longest side while preserving aspect ratio; returns the source unchanged at equal size.
// Preserves aspect ratio while setting the longest image side to the runtime working dimension.
Image resizeToWorkingDimension(const Image& source, int working_dimension) {
    if (source.empty()) throw std::runtime_error("Cannot resample an empty image.");
    if (working_dimension < 1) throw std::runtime_error("Working dimensions must be positive.");
    const int source_max = std::max(source.width, source.height);
    if (source_max == working_dimension) return source;

    const double scale = static_cast<double>(working_dimension) / source_max;
    const int out_width = std::max(1, static_cast<int>(std::lround(source.width * scale)));
    const int out_height = std::max(1, static_cast<int>(std::lround(source.height * scale)));
    const double reduction = std::max(static_cast<double>(source.width) / out_width,
                                      static_cast<double>(source.height) / out_height);
    if (scale < 1.0 && reduction > 2.0 + 1e-9)
        return resizeArea(source, out_width, out_height);
    return resizeBilinear(source, out_width, out_height);
}

// Converts a working-space coordinate to the corresponding native pixel-center coordinate.
double mapWorkingToNativeCoordinate(double working_coordinate,
                                    int native_size, int working_size) {
    if (native_size <= 0 || working_size <= 0)
        throw std::runtime_error("Coordinate mapping requires positive dimensions.");
    return (working_coordinate + 0.5) *
           static_cast<double>(native_size) / working_size - 0.5;
}

// Converts a native pixel-center coordinate to the working coordinate system.
double mapNativeToWorkingCoordinate(double native_coordinate,
                                    int native_size, int working_size) {
    if (native_size <= 0 || working_size <= 0)
        throw std::runtime_error("Coordinate mapping requires positive dimensions.");
    return (native_coordinate + 0.5) *
           static_cast<double>(working_size) / native_size - 0.5;
}

} // End namespace stitch
