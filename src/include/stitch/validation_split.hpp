// Deterministic spatial partition of descriptor matches for independent Homography validation.
#pragma once

#include "stitch/types.hpp"
#include <vector>

namespace stitch {

struct SpatialMatchSplit {
    std::vector<Match> training;
    std::vector<Match> validation;
};

SpatialMatchSplit splitMatchesForValidation(
    const std::vector<Match>& matches,
    const std::vector<Feature>& features_a,
    const std::vector<Feature>& features_b,
    int width_a, int height_a, int width_b, int height_b,
    int holdout_offset = 0);

} // namespace stitch
