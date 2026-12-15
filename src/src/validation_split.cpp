// Spatial hold-out partition used to keep validation matches out of Homography RANSAC.
#include "stitch/validation_split.hpp"
#include "stitch/config.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <unordered_set>

namespace stitch {
namespace {

std::uint64_t matchKey(const Match& match) {
    const auto a = static_cast<std::uint32_t>(match.index_a);
    const auto b = static_cast<std::uint32_t>(match.index_b);
    return (static_cast<std::uint64_t>(a) * 73856093ULL) ^
           (static_cast<std::uint64_t>(b) * 19349663ULL);
}

std::uint64_t pairKey(const Match& match) {
    return (static_cast<std::uint64_t>(static_cast<std::uint32_t>(match.index_a)) << 32) |
           static_cast<std::uint32_t>(match.index_b);
}

} // namespace

SpatialMatchSplit splitMatchesForValidation(
    const std::vector<Match>& matches,
    const std::vector<Feature>& features_a,
    const std::vector<Feature>& features_b,
    int width_a, int height_a, int width_b, int height_b,
    int holdout_offset) {
    SpatialMatchSplit split;
    if (matches.size() < 20) {
        split.training = matches;
        return split;
    }

    constexpr int grid_cols = 4;
    constexpr int grid_rows = 4;
    std::array<std::vector<Match>, grid_cols * grid_rows> cells;
    for (const Match& match : matches) {
        if (match.index_a < 0 || match.index_b < 0 ||
            match.index_a >= static_cast<int>(features_a.size()) ||
            match.index_b >= static_cast<int>(features_b.size())) continue;
        const Keypoint& a = features_a[static_cast<std::size_t>(match.index_a)].keypoint;
        const Keypoint& b = features_b[static_cast<std::size_t>(match.index_b)].keypoint;
        const double nx = 0.5 * (a.x / std::max(1, width_a) + b.x / std::max(1, width_b));
        const double ny = 0.5 * (a.y / std::max(1, height_a) + b.y / std::max(1, height_b));
        const int gx = std::clamp(static_cast<int>(nx * grid_cols), 0, grid_cols - 1);
        const int gy = std::clamp(static_cast<int>(ny * grid_rows), 0, grid_rows - 1);
        cells[static_cast<std::size_t>(gy * grid_cols + gx)].push_back(match);
    }

    std::size_t valid_count = 0;
    for (auto& cell : cells) {
        valid_count += cell.size();
        std::sort(cell.begin(), cell.end(), [](const Match& lhs, const Match& rhs) {
            return matchKey(lhs) < matchKey(rhs);
        });
    }
    if (valid_count < 20) {
        split.training = matches;
        return split;
    }

    const std::size_t requested_holdout = std::max<std::size_t>(
        valid_count >= 60 ? Config::validation_min_holdout_matches : 4,
        static_cast<std::size_t>(std::lround(
            valid_count * Config::validation_holdout_fraction)));
    const std::size_t target = std::min(valid_count - 12, requested_holdout);

    std::array<std::size_t, grid_cols * grid_rows> cursors{};
    std::array<std::size_t, grid_cols * grid_rows> starts{};
    const std::size_t normalized_offset = static_cast<std::size_t>(
        (holdout_offset % static_cast<int>(cells.size()) + static_cast<int>(cells.size())) %
        static_cast<int>(cells.size()));
    for (std::size_t cell_index = 0; cell_index < cells.size(); ++cell_index) {
        const std::size_t size = cells[cell_index].size();
        if (size == 0) continue;
        const std::size_t shift = normalized_offset % size;
        starts[cell_index] = (size - 1 + size - shift) % size;
    }
    std::size_t selected = 0;
    while (selected < target) {
        bool progressed = false;
        for (std::size_t step = 0; step < cells.size() && selected < target; ++step) {
            const std::size_t cell_index = (normalized_offset + step) % cells.size();
            auto& cell = cells[cell_index];
            if (cursors[cell_index] >= cell.size()) continue;
            const std::size_t pick = (starts[cell_index] + cell.size() -
                                      (cursors[cell_index]++ % cell.size())) % cell.size();
            split.validation.push_back(cell[pick]);
            ++selected;
            progressed = true;
        }
        if (!progressed) break;
    }

    std::unordered_set<std::uint64_t> held_out;
    held_out.reserve(split.validation.size() * 2 + 1);
    for (const Match& match : split.validation) held_out.insert(pairKey(match));
    for (const Match& match : matches) {
        if (match.index_a < 0 || match.index_b < 0 ||
            match.index_a >= static_cast<int>(features_a.size()) ||
            match.index_b >= static_cast<int>(features_b.size())) continue;
        if (held_out.find(pairKey(match)) == held_out.end()) split.training.push_back(match);
    }

    if (split.training.size() < 12 || split.validation.size() < 4) {
        split.training = matches;
        split.validation.clear();
    }
    return split;
}


} // namespace stitch
