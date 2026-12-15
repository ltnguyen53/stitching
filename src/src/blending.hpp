// Private implementation interface for seam-local multi-band blending.
#pragma once

#include "stitch/types.hpp"
#include <cstdint>
#include <vector>

namespace stitch::detail {

// Blend a bounded patch around the selected seam using Gaussian/Laplacian pyramids.
Image featherBlendPatch(const Image& a, const Image& b,
                         const std::vector<std::uint8_t>& valid_a,
                         const std::vector<std::uint8_t>& valid_b,
                         const std::vector<int>& seam,
                         int full_width,
                         int x0, int y0, int patch_width, int patch_height,
                         int blend_radius);

Image multibandBlendPatch(const Image& a, const Image& b,
                          const std::vector<std::uint8_t>& valid_a,
                          const std::vector<std::uint8_t>& valid_b,
                          const std::vector<int>& seam,
                          int full_width,
                          int x0, int y0, int patch_width, int patch_height,
                          int blend_radius, int max_pyramid_levels);

} // namespace stitch::detail
