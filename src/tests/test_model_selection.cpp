
#include "stitch/model_selection.hpp"

#include <cstdlib>
#include <iostream>
#include <set>

int main() {
    using namespace stitch;
    constexpr int width = 400;
    constexpr int height = 300;
    std::vector<Feature> a(160), b(160);
    std::vector<Match> matches;
    int index = 0;
    for (int gy = 0; gy < 10; ++gy) {
        for (int gx = 0; gx < 16; ++gx) {
            const float x = 8.0f + gx * 24.0f;
            const float y = 8.0f + gy * 28.0f;
            a[static_cast<std::size_t>(index)].keypoint.x = x;
            a[static_cast<std::size_t>(index)].keypoint.y = y;
            b[static_cast<std::size_t>(index)].keypoint.x = x + 5.0f;
            b[static_cast<std::size_t>(index)].keypoint.y = y + 2.0f;
            matches.push_back({index, index, 1.0f});
            ++index;
        }
    }

    const SpatialMatchSplit first = splitMatchesForModelSelection(
        matches, a, b, width, height, width, height);
    const SpatialMatchSplit second = splitMatchesForModelSelection(
        matches, a, b, width, height, width, height);
    const SpatialMatchSplit shifted = splitMatchesForModelSelection(
        matches, a, b, width, height, width, height, 1);
    if (first.validation.size() < 12 || first.training.size() + first.validation.size() != matches.size()) {
        std::cerr << "The 20% spatial validation set must not be empty; training set="
                  << first.training.size() << ", validation set=" << first.validation.size() << '\n';
        return 1;
    }
    if (first.validation.size() != second.validation.size()) return 2;
    std::set<std::pair<int,int>> train_pairs;
    for (const Match& m : first.training) train_pairs.insert({m.index_a, m.index_b});
    for (const Match& m : first.validation) {
        if (train_pairs.count({m.index_a, m.index_b}) != 0) {
            std::cerr << "The training and validation sets overlap\n";
            return 3;
        }
    }
    for (std::size_t i = 0; i < first.validation.size(); ++i) {
        if (first.validation[i].index_a != second.validation[i].index_a ||
            first.validation[i].index_b != second.validation[i].index_b) {
            std::cerr << "The spatially independent validation split is not reproducible\n";
            return 4;
        }
    }
    std::set<std::pair<int,int>> validation_pairs_first, validation_pairs_shifted;
    for (const Match& m : first.validation) validation_pairs_first.insert({m.index_a,m.index_b});
    for (const Match& m : shifted.validation) validation_pairs_shifted.insert({m.index_a,m.index_b});
    if (validation_pairs_first == validation_pairs_shifted) {
        std::cerr << "Changing the independent validation offset did not change the retained match set\n";
        return 6;
    }

    std::vector<Match> small(matches.begin(), matches.begin() + 15);
    const SpatialMatchSplit no_split = splitMatchesForModelSelection(
        small, a, b, width, height, width, height);
    if (!no_split.validation.empty() || no_split.training.size() != small.size()) {
        std::cerr << "A small correspondence set must be retained for RANSAC\n";
        return 5;
    }
    std::cout << "PASS: reproducible 4x4 spatial split; training set=" << first.training.size()
              << ", validation set=" << first.validation.size() << '\n';
    return 0;
}
