// Preprocessing API: convert an RGB image to grayscale and apply Gaussian smoothing.


#pragma once
#include "stitch/types.hpp"

namespace stitch {

// Converts packed RGB to normalized grayscale and applies Gaussian smoothing before corner detection.
// Convert RGB to luminance and apply scale-aware Gaussian smoothing.
GrayImage toGrayAndBlur(const Image& input);

} // End namespace stitch
