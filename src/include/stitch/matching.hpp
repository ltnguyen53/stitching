// Descriptor matching API. Returned match indices address the two input feature vectors.


#pragma once
#include "stitch/types.hpp"
#include <vector>

namespace stitch {

// Matches descriptors from image A to image B. Match indices address the original feature arrays.
// The implementation applies nearest-neighbour ratio and mutual-consistency checks.
// distance is descriptor distance, not geometric reprojection error. Optional diagnostics
// explain candidate evaluation and rejection counts.
// Optional diagnostics expose rejection counts without changing the returned correspondences.
// Match 128-D descriptors with ratio, distance, scale, and optional mutual checks.
std::vector<Match> matchGradient128(const std::vector<Feature>& a,
                                    const std::vector<Feature>& b,
                                    MatchingDiagnostics* diagnostics = nullptr,
                                    MatchingStageDiagnostics* stage_diagnostics = nullptr);

} // End namespace stitch
