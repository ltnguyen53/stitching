// Homography-based projective warp, exposure compensation, seam finding, blending, and crop.
#pragma once

#include "stitch/types.hpp"

namespace stitch {

Image warpAndBlend(const Image& image_a,
                   const Image& image_b,
                   const Mat3& b_to_a,
                   PanoramaCropDiagnostics* crop_diagnostics = nullptr,
                   WarpDiagnostics* warp_diagnostics = nullptr,
                   const RenderOptions& options = RenderOptions{});

} // namespace stitch
