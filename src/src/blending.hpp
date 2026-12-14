// Private implementation interface for seam-local multi-band blending.
#pragma once

#include "stitch/types.hpp"
#include <cstdint>
#include <vector>

namespace stitch::detail {

// Blend a bounded patch around the selected seam using Gaussian/Laplacian pyramids.
Image multibandBlendPatch(const Image& a, const Image& b,
                          const std::vector<std::uint8_t>& valid_a,
                          const std::vector<std::uint8_t>& valid_b,
                          const std::vector<int>& seam,
                          int full_width, int full_height,
                          int x0, int y0, int patch_width, int patch_height,
                          int blend_radius, int max_pyramid_levels,
                          const std::vector<float>& parallax_risk);

} // namespace stitch::detail
