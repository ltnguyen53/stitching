// Feature API: Harris keypoint detection and 128-dimensional gradient descriptor extraction.


#pragma once
#include "stitch/types.hpp"
#include <vector>

namespace stitch {

// Detects spatially distributed Harris corners across the configured scale pyramid.
// Returned x/y coordinates use the supplied GrayImage coordinate system; this function
// detects points only and does not compute descriptors.
// Returned coordinates refer to the input GrayImage; octave identifies the pyramid level.
std::vector<Keypoint> detectHarris(const GrayImage& gray);
// Builds one 128-value gradient histogram descriptor for each usable keypoint.
// The descriptor uses 4x4 spatial cells and 8 orientation bins per cell. RootSIFT-style
// normalization, multiple dominant orientations, and affine-shape adaptation are optional.
// Keypoint positions and descriptor sampling must use the same GrayImage resolution.
// Optional switches are passed from Config; output order follows the accepted keypoints.
std::vector<Feature> describeGradient128(const GrayImage& gray,
                                           const std::vector<Keypoint>& keypoints,
                                           bool use_root_sift = true,
                                           bool multi_orientation = false,
                                           bool affine_adapt = false);

} // End namespace stitch
