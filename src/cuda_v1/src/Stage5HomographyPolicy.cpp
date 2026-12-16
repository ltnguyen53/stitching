// ============================================================================
// CUDA V1 - STAGE 5 HOST POLICY
// ============================================================================
// The CPU deliberately retains the small, sequential parts of RANSAC:
//   * stable match ordering and deterministic mt19937 sample generation;
//   * spatial-support rejection for each four-point sample;
//   * ordered best-hypothesis selection and adaptive stopping;
//   * the final two inlier refits and result-index bookkeeping.
//
// Each candidate hypothesis' normalized DLT, Jacobi 9x9 eigensolve, inverse,
// and symmetric transfer scoring are performed by ransacFitScoreKernel.
// ============================================================================

#include "stitch_cuda/v1/stage5_homography_policy.hpp"

#include "stitch/config.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <numeric>
#include <stdexcept>

namespace stitch_cuda::v1 {
namespace {

using Matrix3 = std::array<double, 9>;

inline double& at(Matrix3& matrix, int row, int column) {
    return matrix[static_cast<std::size_t>(row) * 3 + column];
}
inline double at(const Matrix3& matrix, int row, int column) {
    return matrix[static_cast<std::size_t>(row) * 3 + column];
}

Matrix3 multiply3x3(const Matrix3& a, const Matrix3& b) {
    Matrix3 output{};
    for (int row = 0; row < 3; ++row) {
        for (int inner = 0; inner < 3; ++inner) {
            for (int column = 0; column < 3; ++column) {
                at(output, row, column) += at(a, row, inner) * at(b, inner, column);
            }
        }
    }
    return output;
}

double frobeniusNorm3x3(const Matrix3& matrix) {
    double sum = 0.0;
    for (double value : matrix) sum += value * value;
    return std::sqrt(sum);
}

bool projectPoint(const double h[9], const DevicePoint2& point,
                  DevicePoint2& output) {
    const double z = h[6] * point.x + h[7] * point.y + h[8];
    if (std::abs(z) < 1.0e-12) return false;
    output.x = (h[0] * point.x + h[1] * point.y + h[2]) / z;
    output.y = (h[3] * point.x + h[4] * point.y + h[5]) / z;
    return std::isfinite(output.x) && std::isfinite(output.y);
}

bool invert3x3(const double h[9], double inverse[9]) {
    const double a = h[0], b = h[1], c = h[2];
    const double d = h[3], e = h[4], f = h[5];
    const double g = h[6], hh = h[7], i = h[8];
    const double determinant = a * (e * i - f * hh) -
                               b * (d * i - f * g) +
                               c * (d * hh - e * g);
    if (!std::isfinite(determinant) || std::abs(determinant) < 1.0e-14) return false;
    const double scale = 1.0 / determinant;
    const double values[9] = {
        (e * i - f * hh) * scale, (c * hh - b * i) * scale, (b * f - c * e) * scale,
        (f * g - d * i) * scale, (a * i - c * g) * scale, (c * d - a * f) * scale,
        (d * hh - e * g) * scale, (b * g - a * hh) * scale, (a * e - b * d) * scale
    };
    for (int index = 0; index < 9; ++index) {
        inverse[index] = values[index];
        if (!std::isfinite(inverse[index])) return false;
    }
    return true;
}

bool mapForError(const double h[9], const DevicePoint2& source,
                 const DevicePoint2& destination, double& error) {
    DevicePoint2 projected{};
    if (!projectPoint(h, source, projected)) {
        error = 1.0e12;
        return true;
    }
    error = std::hypot(projected.x - destination.x, projected.y - destination.y);
    if (!std::isfinite(error)) error = 1.0e12;
    return true;
}

bool normalizePointSet(const std::vector<DevicePoint2>& points,
                       const std::vector<int>& indices,
                       Matrix3& transform,
                       Matrix3& inverse) {
    double centroid_x = 0.0;
    double centroid_y = 0.0;
    for (int index : indices) {
        const DevicePoint2& point = points[static_cast<std::size_t>(index)];
        centroid_x += point.x;
        centroid_y += point.y;
    }
    centroid_x /= static_cast<double>(indices.size());
    centroid_y /= static_cast<double>(indices.size());

    double mean_distance = 0.0;
    for (int index : indices) {
        const DevicePoint2& point = points[static_cast<std::size_t>(index)];
        mean_distance += std::hypot(point.x - centroid_x, point.y - centroid_y);
    }
    mean_distance /= static_cast<double>(indices.size());
    if (mean_distance < 1.0e-9) return false;

    const double scale = std::sqrt(2.0) / mean_distance;
    transform = {scale, 0.0, -scale * centroid_x,
                 0.0, scale, -scale * centroid_y,
                 0.0, 0.0, 1.0};
    inverse = {1.0 / scale, 0.0, centroid_x,
               0.0, 1.0 / scale, centroid_y,
               0.0, 0.0, 1.0};
    return true;
}

bool hasSpatialSupportImpl(const std::vector<DevicePoint2>& points,
                           const int sample_indices[4]) {
    if (points.empty()) return false;

    double global_min_x = 1.0e100, global_min_y = 1.0e100;
    double global_max_x = -1.0e100, global_max_y = -1.0e100;
    for (const DevicePoint2& point : points) {
        global_min_x = std::min(global_min_x, point.x);
        global_min_y = std::min(global_min_y, point.y);
        global_max_x = std::max(global_max_x, point.x);
        global_max_y = std::max(global_max_y, point.y);
    }
    const double global_width = std::max(1.0, global_max_x - global_min_x);
    const double global_height = std::max(1.0, global_max_y - global_min_y);

    double min_x = 1.0e100, min_y = 1.0e100;
    double max_x = -1.0e100, max_y = -1.0e100;
    for (int slot = 0; slot < 4; ++slot) {
        const int index = sample_indices[slot];
        if (index < 0 || index >= static_cast<int>(points.size())) return false;
        const DevicePoint2& point = points[static_cast<std::size_t>(index)];
        min_x = std::min(min_x, point.x);
        min_y = std::min(min_y, point.y);
        max_x = std::max(max_x, point.x);
        max_y = std::max(max_y, point.y);
    }
    if ((max_x - min_x) < 0.03 * global_width ||
        (max_y - min_y) < 0.03 * global_height) return false;

    double max_twice_area = 0.0;
    for (int i = 0; i < 4; ++i) {
        for (int j = i + 1; j < 4; ++j) {
            for (int k = j + 1; k < 4; ++k) {
                const DevicePoint2& a = points[static_cast<std::size_t>(sample_indices[i])];
                const DevicePoint2& b = points[static_cast<std::size_t>(sample_indices[j])];
                const DevicePoint2& c = points[static_cast<std::size_t>(sample_indices[k])];
                const double area2 = std::abs((b.x - a.x) * (c.y - a.y) -
                                              (b.y - a.y) * (c.x - a.x));
                max_twice_area = std::max(max_twice_area, area2);
            }
        }
    }
    return max_twice_area >= 0.0008 * global_width * global_height;
}

} // namespace

PreparedHomographyDataV1 prepareHomographyDataV1(
    const std::vector<stitch::Feature>& features_a,
    const std::vector<stitch::Feature>& features_b,
    const std::vector<stitch::Match>& matches) {
    PreparedHomographyDataV1 prepared;
    std::vector<std::size_t> ordered_indices;
    ordered_indices.reserve(matches.size());
    for (std::size_t index = 0; index < matches.size(); ++index) {
        const stitch::Match& match = matches[index];
        if (match.index_a >= 0 && match.index_b >= 0 &&
            match.index_a < static_cast<int>(features_a.size()) &&
            match.index_b < static_cast<int>(features_b.size())) {
            ordered_indices.push_back(index);
        }
    }

    std::stable_sort(ordered_indices.begin(), ordered_indices.end(),
        [&](std::size_t lhs, std::size_t rhs) {
            const stitch::Match& a = matches[lhs];
            const stitch::Match& b = matches[rhs];
            if (a.ratio != b.ratio) return a.ratio < b.ratio;
            if (a.distance != b.distance) return a.distance < b.distance;
            return lhs < rhs;
        });

    prepared.source_b.reserve(ordered_indices.size());
    prepared.destination_a.reserve(ordered_indices.size());
    prepared.ordered_match_indices.reserve(ordered_indices.size());
    for (std::size_t original_index : ordered_indices) {
        const stitch::Match& match = matches[original_index];
        const stitch::Keypoint& point_a =
            features_a[static_cast<std::size_t>(match.index_a)].keypoint;
        const stitch::Keypoint& point_b =
            features_b[static_cast<std::size_t>(match.index_b)].keypoint;
        prepared.destination_a.push_back({point_a.x, point_a.y});
        prepared.source_b.push_back({point_b.x, point_b.y});
        prepared.ordered_match_indices.push_back(static_cast<int>(original_index));
    }
    return prepared;
}

bool sampleHasSpatialSupportHostV1(
    const std::vector<DevicePoint2>& points, const int sample_indices[4]) {
    return hasSpatialSupportImpl(points, sample_indices);
}

DeviceRansacSample makeRansacSampleV1(
    int iteration,
    int correspondence_count,
    const std::vector<DevicePoint2>& source_b,
    const std::vector<DevicePoint2>& destination_a,
    std::mt19937& rng) {
    DeviceRansacSample sample{};
    sample.iteration = iteration;
    if (correspondence_count < 4 ||
        source_b.size() != static_cast<std::size_t>(correspondence_count) ||
        destination_a.size() != static_cast<std::size_t>(correspondence_count)) {
        return sample;
    }

    const int growth_iterations = std::max(1, static_cast<int>(std::lround(
        stitch::Config::ransac_max_iterations * stitch::Config::prosac_growth_fraction)));
    const double growth = std::min(1.0,
        static_cast<double>(iteration + 1) / static_cast<double>(growth_iterations));
    const int pool_size = std::min(correspondence_count,
        std::max(4, 4 + static_cast<int>(std::floor(
            (correspondence_count - 4) * growth))));
    sample.pool_size = pool_size;

    std::uniform_int_distribution<int> pick(0, pool_size - 1);
    int selected = 0;
    while (selected < 4) {
        const int candidate = pick(rng);
        bool already_selected = false;
        for (int previous = 0; previous < selected; ++previous) {
            if (sample.indices[previous] == candidate) {
                already_selected = true;
                break;
            }
        }
        if (!already_selected) sample.indices[selected++] = candidate;
    }

    sample.valid = hasSpatialSupportImpl(source_b, sample.indices) &&
                   hasSpatialSupportImpl(destination_a, sample.indices);
    return sample;
}

bool fitHomographyNormalizedHostV1(
    const std::vector<DevicePoint2>& source,
    const std::vector<DevicePoint2>& destination,
    const std::vector<int>& indices,
    double homography_out[9]) {
    if (indices.size() < 4 || source.size() != destination.size()) return false;
    for (int index : indices) {
        if (index < 0 || index >= static_cast<int>(source.size())) return false;
    }

    Matrix3 source_transform{}, source_inverse{};
    Matrix3 destination_transform{}, destination_inverse{};
    if (!normalizePointSet(source, indices, source_transform, source_inverse) ||
        !normalizePointSet(destination, indices, destination_transform, destination_inverse)) {
        return false;
    }

    double ata[9][9]{};
    auto accumulate_row = [&](const double row[9]) {
        for (int r = 0; r < 9; ++r)
            for (int c = 0; c < 9; ++c)
                ata[r][c] += row[r] * row[c];
    };

    for (int index : indices) {
        const DevicePoint2& src = source[static_cast<std::size_t>(index)];
        const DevicePoint2& dst = destination[static_cast<std::size_t>(index)];
        const double sx = source_transform[0] * src.x + source_transform[2];
        const double sy = source_transform[4] * src.y + source_transform[5];
        const double dx = destination_transform[0] * dst.x + destination_transform[2];
        const double dy = destination_transform[4] * dst.y + destination_transform[5];
        const double row_u[9] = {-sx, -sy, -1.0, 0.0, 0.0, 0.0,
                                 dx * sx, dx * sy, dx};
        const double row_v[9] = {0.0, 0.0, 0.0, -sx, -sy, -1.0,
                                 dy * sx, dy * sy, dy};
        accumulate_row(row_u);
        accumulate_row(row_v);
    }

    double eigenvectors[9][9]{};
    for (int i = 0; i < 9; ++i) eigenvectors[i][i] = 1.0;
    constexpr int max_iterations = 2000;
    for (int iteration = 0; iteration < max_iterations; ++iteration) {
        int p = 0, q = 1;
        double largest = 0.0;
        for (int row = 0; row < 9; ++row) {
            for (int column = row + 1; column < 9; ++column) {
                const double value = std::abs(ata[row][column]);
                if (value > largest) {
                    largest = value;
                    p = row;
                    q = column;
                }
            }
        }
        if (largest < 1.0e-13) break;
        const double app = ata[p][p], aqq = ata[q][q], apq = ata[p][q];
        if (std::abs(apq) < 1.0e-18) continue;
        const double tau = (aqq - app) / (2.0 * apq);
        const double t = (tau >= 0.0 ? 1.0 : -1.0) /
            (std::abs(tau) + std::sqrt(1.0 + tau * tau));
        const double cosine = 1.0 / std::sqrt(1.0 + t * t);
        const double sine = t * cosine;
        for (int k = 0; k < 9; ++k) {
            if (k == p || k == q) continue;
            const double akp = ata[k][p], akq = ata[k][q];
            ata[k][p] = ata[p][k] = cosine * akp - sine * akq;
            ata[k][q] = ata[q][k] = sine * akp + cosine * akq;
        }
        ata[p][p] = app - t * apq;
        ata[q][q] = aqq + t * apq;
        ata[p][q] = ata[q][p] = 0.0;
        for (int k = 0; k < 9; ++k) {
            const double vkp = eigenvectors[k][p], vkq = eigenvectors[k][q];
            eigenvectors[k][p] = cosine * vkp - sine * vkq;
            eigenvectors[k][q] = sine * vkp + cosine * vkq;
        }
    }

    int smallest = 0;
    for (int i = 1; i < 9; ++i)
        if (ata[i][i] < ata[smallest][smallest]) smallest = i;
    double solution[9]{};
    double norm_squared = 0.0;
    for (int i = 0; i < 9; ++i) {
        solution[i] = eigenvectors[i][smallest];
        norm_squared += solution[i] * solution[i];
    }
    const double norm = std::sqrt(norm_squared);
    if (!std::isfinite(norm) || norm < 1.0e-12) return false;
    for (double& value : solution) value /= norm;

    Matrix3 normalized_h{};
    for (int i = 0; i < 9; ++i) normalized_h[static_cast<std::size_t>(i)] = solution[i];
    Matrix3 homography = multiply3x3(
        destination_inverse,
        multiply3x3(normalized_h, source_transform));
    double scale = homography[8];
    if (std::abs(scale) < 1.0e-10) scale = frobeniusNorm3x3(homography);
    if (!std::isfinite(scale) || std::abs(scale) < 1.0e-12) return false;
    for (int i = 0; i < 9; ++i) {
        homography_out[i] = homography[static_cast<std::size_t>(i)] / scale;
        if (!std::isfinite(homography_out[i])) return false;
    }
    return true;
}

double symmetricTransferErrorHostV1(
    const double forward_h[9], const double backward_h[9],
    const DevicePoint2& source, const DevicePoint2& destination) {
    double forward_error = 1.0e12;
    double backward_error = 1.0e12;
    mapForError(forward_h, source, destination, forward_error);
    mapForError(backward_h, destination, source, backward_error);
    if (!std::isfinite(forward_error) || !std::isfinite(backward_error)) return 1.0e12;
    return std::sqrt(0.5 * (forward_error * forward_error +
                            backward_error * backward_error));
}

bool finalizeHomographyHostV1(
    const PreparedHomographyDataV1& prepared,
    const double initial_homography[9],
    const std::vector<std::uint32_t>& initial_inlier_mask,
    double inlier_threshold,
    stitch::HomographyResult& result) {
    const std::size_t count = prepared.source_b.size();
    if (count != prepared.destination_a.size() ||
        count != prepared.ordered_match_indices.size() ||
        !std::isfinite(inlier_threshold) || inlier_threshold <= 0.0) return false;
    const std::size_t word_count = (count + 31U) / 32U;
    if (initial_inlier_mask.size() != word_count) return false;

    std::vector<int> best_inliers;
    best_inliers.reserve(count);
    for (std::size_t index = 0; index < count; ++index) {
        const std::uint32_t word = initial_inlier_mask[index / 32U];
        if ((word & (std::uint32_t{1} << (index % 32U))) != 0U)
            best_inliers.push_back(static_cast<int>(index));
    }
    if (best_inliers.size() < stitch::Config::min_inliers) return false;

    double best_h[9];
    std::copy(initial_homography, initial_homography + 9, best_h);

    // V0 refit pass 1: fit the winning consensus set when the DLT succeeds.
    double refined_h[9]{};
    if (fitHomographyNormalizedHostV1(
            prepared.source_b, prepared.destination_a, best_inliers, refined_h)) {
        std::copy(refined_h, refined_h + 9, best_h);
    }

    double best_inverse[9]{};
    if (!invert3x3(best_h, best_inverse)) return false;

    // Reclassify every training correspondence using the first refitted model.
    std::vector<int> refined_inliers;
    refined_inliers.reserve(count);
    for (std::size_t index = 0; index < count; ++index) {
        const double error = symmetricTransferErrorHostV1(
            best_h, best_inverse, prepared.source_b[index], prepared.destination_a[index]);
        if (error <= inlier_threshold) refined_inliers.push_back(static_cast<int>(index));
    }

    // V0 refit pass 2. As in V0, the second refit uses the reclassified inlier
    // list, and that list remains the reported consensus even if fitting fails.
    if (refined_inliers.size() >= stitch::Config::min_inliers) {
        double second_refit[9]{};
        if (fitHomographyNormalizedHostV1(
                prepared.source_b, prepared.destination_a, refined_inliers, second_refit)) {
            std::copy(second_refit, second_refit + 9, best_h);
        }
        best_inliers = std::move(refined_inliers);
    }

    if (!invert3x3(best_h, best_inverse)) return false;
    double squared_error = 0.0;
    for (int index : best_inliers) {
        const double error = symmetricTransferErrorHostV1(
            best_h, best_inverse,
            prepared.source_b[static_cast<std::size_t>(index)],
            prepared.destination_a[static_cast<std::size_t>(index)]);
        squared_error += error * error;
    }

    result.b_to_a.v = {best_h[0], best_h[1], best_h[2],
                       best_h[3], best_h[4], best_h[5],
                       best_h[6], best_h[7], best_h[8]};
    result.inlier_match_indices.clear();
    result.inlier_match_indices.reserve(best_inliers.size());
    for (int ordered_index : best_inliers) {
        if (ordered_index >= 0 &&
            ordered_index < static_cast<int>(prepared.ordered_match_indices.size())) {
            result.inlier_match_indices.push_back(
                prepared.ordered_match_indices[static_cast<std::size_t>(ordered_index)]);
        }
    }
    result.rmse = std::sqrt(squared_error /
        static_cast<double>(std::max<std::size_t>(1, best_inliers.size())));
    return true;
}

} // namespace stitch_cuda::v1
