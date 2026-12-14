// Data contract: Image stores interleaved RGB bytes; GrayImage stores one float in [0, 1] per pixel.
// The luminance conversion reduces three color channels to the intensity signal used by
// Harris gradients and the descriptor. A separable Gaussian is used because G(x,y)=g(x)g(y):
// two 1-D passes produce the same ideal Gaussian result with fewer operations than a 2-D kernel.

#include "stitch/preprocess.hpp"
#include "stitch/config.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <stdexcept>


// MODULE OVERVIEW: Preprocessing module: converts RGB input to grayscale and applies the scale-aware smoothing used by feature detection.
namespace stitch {

// Produces the intensity image consumed by both Harris detection and gradient descriptors.
// Produces normalized luminance and smooths it before Harris gradient products are evaluated.
GrayImage toGrayAndBlur(const Image& input) {
    if (input.empty()) throw std::runtime_error("The grayscale-and-smoothing function received an empty image.");

    GrayImage gray;
    gray.width = input.width;
    gray.height = input.height;
    gray.pixels.resize(static_cast<std::size_t>(gray.width) * gray.height);

    for (int y = 0; y < input.height; ++y) {
        for (int x = 0; x < input.width; ++x) {
            const std::uint8_t* p = input.pixel(x, y);
            gray.at(x, y) = (0.299f * p[0] + 0.587f * p[1] + 0.114f * p[2]) / 255.0f;
        }
    }

    const RuntimeScaleConfig scale_config = makeRuntimeScaleConfig(input.width, input.height);
    const double sigma = scale_config.preprocess_sigma_px;
    const int radius = std::clamp(static_cast<int>(std::ceil(3.0 * sigma)), 1, 5);
    std::vector<float> kernel(static_cast<std::size_t>(2 * radius + 1), 0.0f);
    double kernel_sum = 0.0;
    for (int k = -radius; k <= radius; ++k) {
        const double value = std::exp(-(static_cast<double>(k) * k) / (2.0 * sigma * sigma));
        kernel[static_cast<std::size_t>(k + radius)] = static_cast<float>(value);
        kernel_sum += value;
    }
    for (float& value : kernel) value = static_cast<float>(value / kernel_sum);

    std::vector<float> temp(gray.pixels.size(), 0.0f);
    std::vector<float> blurred(gray.pixels.size(), 0.0f);
    for (int y = 0; y < gray.height; ++y) {
        for (int x = 0; x < gray.width; ++x) {
            float sum = 0.0f;
            for (int k = -radius; k <= radius; ++k) {
                const int xx = std::clamp(x + k, 0, gray.width - 1);
                sum += kernel[static_cast<std::size_t>(k + radius)] * gray.at(xx, y);
            }
            temp[static_cast<std::size_t>(y) * gray.width + x] = sum;
        }
    }
    for (int y = 0; y < gray.height; ++y) {
        for (int x = 0; x < gray.width; ++x) {
            float sum = 0.0f;
            for (int k = -radius; k <= radius; ++k) {
                const int yy = std::clamp(y + k, 0, gray.height - 1);
                sum += kernel[static_cast<std::size_t>(k + radius)] *
                       temp[static_cast<std::size_t>(yy) * gray.width + x];
            }
            blurred[static_cast<std::size_t>(y) * gray.width + x] = sum;
        }
    }

    gray.pixels.swap(blurred);
    return gray;
}

} // End namespace stitch
