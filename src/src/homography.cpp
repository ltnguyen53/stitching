// Geometry stage: fitHomography() uses Hartley-normalized Direct Linear Transform (DLT).
// Each point set is translated to its centroid and scaled so its mean distance from the origin
// is sqrt(2); the homogeneous system A h = 0 is solved by the smallest eigenvector of A^T A.
// RANSAC samples four correspondences, rejects spatially degenerate samples, and scores a
// candidate with symmetric transfer error in both image directions. Final inliers are refit.
// The returned matrix maps moving-image B coordinates to reference-image A coordinates.

#include "stitch/homography.hpp"
#include "stitch/config.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <numeric>
#include <random>
#include <vector>


// MODULE OVERVIEW: Projective geometry module: contains point mapping, normalized linear estimation, robust sampling, and held-out reprojection evaluation. All transforms in this project map image B coordinates into image A coordinates.
namespace stitch {
namespace {

struct Point2 { double x = 0.0; double y = 0.0; };

// Multiplies two 3x3 matrices using the project row/column convention.
Mat3 multiply(const Mat3& a, const Mat3& b) {
    Mat3 c;
    c.v.fill(0.0);
    for (int r = 0; r < 3; ++r)
        for (int k = 0; k < 3; ++k)
            for (int col = 0; col < 3; ++col)
                c(r, col) += a(r, k) * b(k, col);
    return c;
}

// Computes the Frobenius norm used by matrix conditioning and convergence checks.
double frobeniusNorm(const Mat3& m) {
    double sum=0.0;
    for (double value:m.v) sum+=value*value;
    return std::sqrt(sum);
}

// Applies a projective transform and rejects points with invalid or near-zero homogeneous depth.
bool mapPoint(const Mat3& h, const Point2& p, Point2& out) {
    const double z = h(2,0)*p.x + h(2,1)*p.y + h(2,2);
    if (std::abs(z) < 1e-12) return false;
    out.x = (h(0,0)*p.x + h(0,1)*p.y + h(0,2)) / z;
    out.y = (h(1,0)*p.x + h(1,1)*p.y + h(1,2)) / z;
    return std::isfinite(out.x) && std::isfinite(out.y);
}

struct Normalization {
    Mat3 transform;
    Mat3 inverse;
};

// Hartley normalization centers points and scales their mean distance to improve DLT conditioning.
bool normalizePoints(const std::vector<Point2>& data,
                     const std::vector<int>& indices,
                     Normalization& norm) {
    double cx = 0.0, cy = 0.0;
    for (int idx : indices) { cx += data[static_cast<std::size_t>(idx)].x; cy += data[static_cast<std::size_t>(idx)].y; }
    cx /= indices.size(); cy /= indices.size();
    double mean_distance = 0.0;
    for (int idx : indices) {
        const auto& p = data[static_cast<std::size_t>(idx)];
        mean_distance += std::hypot(p.x - cx, p.y - cy);
    }
    mean_distance /= indices.size();
    if (mean_distance < 1e-9) return false;
    const double scale = std::sqrt(2.0) / mean_distance;
    norm.transform.v = {scale, 0, -scale*cx,
                        0, scale, -scale*cy,
                        0, 0, 1};
    norm.inverse.v = {1.0/scale, 0, cx,
                      0, 1.0/scale, cy,
                      0, 0, 1};
    return true;
}

// Finds the smallest-eigenvalue eigenvector of the 9x9 DLT normal matrix.
bool smallestEigenvectorSymmetric9(double matrix[9][9], double eigenvector[9]) {
    double vectors[9][9]{};
    for (int i=0;i<9;++i) vectors[i][i]=1.0;

    constexpr int max_iterations=2000;
    for (int iteration=0;iteration<max_iterations;++iteration) {
        int p=0,q=1;
        double largest=0.0;
        for (int r=0;r<9;++r) for (int c=r+1;c<9;++c) {
            const double value=std::abs(matrix[r][c]);
            if (value>largest) { largest=value; p=r; q=c; }
        }
        if (largest<1e-13) break;

        const double app=matrix[p][p], aqq=matrix[q][q], apq=matrix[p][q];
        if (std::abs(apq)<1e-18) continue;
        const double tau=(aqq-app)/(2.0*apq);
        const double t=(tau>=0.0 ? 1.0 : -1.0) /
                       (std::abs(tau)+std::sqrt(1.0+tau*tau));
        const double cosine=1.0/std::sqrt(1.0+t*t);
        const double sine=t*cosine;

        for (int k=0;k<9;++k) {
            if (k==p || k==q) continue;
            const double akp=matrix[k][p], akq=matrix[k][q];
            matrix[k][p]=matrix[p][k]=cosine*akp-sine*akq;
            matrix[k][q]=matrix[q][k]=sine*akp+cosine*akq;
        }
        matrix[p][p]=app-t*apq;
        matrix[q][q]=aqq+t*apq;
        matrix[p][q]=matrix[q][p]=0.0;

        for (int k=0;k<9;++k) {
            const double vkp=vectors[k][p], vkq=vectors[k][q];
            vectors[k][p]=cosine*vkp-sine*vkq;
            vectors[k][q]=sine*vkp+cosine*vkq;
        }
    }

    int smallest=0;
    for (int i=1;i<9;++i)
        if (matrix[i][i]<matrix[smallest][smallest]) smallest=i;
    double norm=0.0;
    for (int i=0;i<9;++i) {
        eigenvector[i]=vectors[i][smallest];
        norm+=eigenvector[i]*eigenvector[i];
    }
    norm=std::sqrt(norm);
    if (!std::isfinite(norm) || norm<1e-12) return false;
    for (int i=0;i<9;++i) eigenvector[i]/=norm;
    return true;
}

// Solves the normalized DLT system and denormalizes the resulting projective transform.
// Fit one projective transform with normalized DLT. Hartley normalization centers each
// point set and scales its mean distance to sqrt(2), improving numerical conditioning.
// The smallest-eigenvalue vector of A^T*A gives the nine homogeneous coefficients; the
// transforms are then removed to return to the caller's original pixel coordinates.
// This least-squares fit is not robust to outliers on its own.
bool fitHomography(const std::vector<Point2>& src,
                   const std::vector<Point2>& dst,
                   const std::vector<int>& indices,
                   Mat3& h) {
    if (indices.size()<4) return false;
    Normalization ns,nd;
    if (!normalizePoints(src,indices,ns) || !normalizePoints(dst,indices,nd)) return false;

    double ata[9][9]{};
    auto accumulateRow=[&](const double row[9]) {
        for (int r=0;r<9;++r)
            for (int c=0;c<9;++c) ata[r][c]+=row[r]*row[c];
    };
    for (int idx:indices) {
        Point2 s,d;
        if (!mapPoint(ns.transform,src[static_cast<std::size_t>(idx)],s) ||
            !mapPoint(nd.transform,dst[static_cast<std::size_t>(idx)],d)) return false;
        const double row_u[9]={-s.x,-s.y,-1.0,0.0,0.0,0.0,d.x*s.x,d.x*s.y,d.x};
        const double row_v[9]={0.0,0.0,0.0,-s.x,-s.y,-1.0,d.y*s.x,d.y*s.y,d.y};
        accumulateRow(row_u);
        accumulateRow(row_v);
    }

    double solution[9]{};
    if (!smallestEigenvectorSymmetric9(ata,solution)) return false;
    Mat3 hn;
    for (int i=0;i<9;++i) hn.v[static_cast<std::size_t>(i)]=solution[i];
    h=multiply(nd.inverse,multiply(hn,ns.transform));
    double scale=h(2,2);
    if (std::abs(scale)<1e-10) scale=frobeniusNorm(h);
    if (!std::isfinite(scale) || std::abs(scale)<1e-12) return false;
    for (double& value:h.v) value/=scale;
    return std::all_of(h.v.begin(),h.v.end(),[](double value){return std::isfinite(value);});
}

// Computes forward transfer error for one source/destination point correspondence.
double reprojectionError(const Mat3& h, const Point2& src, const Point2& dst) {
    Point2 projected;
    if (!mapPoint(h, src, projected)) return 1e12;
    return std::hypot(projected.x - dst.x, projected.y - dst.y);
}

// Inverts a 3x3 Homography and reports singular/ill-conditioned input as failure.
bool invertHomography(const Mat3& m, Mat3& inverse) {
    const double a=m(0,0), b=m(0,1), c=m(0,2);
    const double d=m(1,0), e=m(1,1), f=m(1,2);
    const double g=m(2,0), h=m(2,1), i=m(2,2);
    const double determinant=a*(e*i-f*h)-b*(d*i-f*g)+c*(d*h-e*g);
    if (!std::isfinite(determinant) || std::abs(determinant)<1e-14) return false;
    const double scale=1.0/determinant;
    inverse.v={(e*i-f*h)*scale,(c*h-b*i)*scale,(b*f-c*e)*scale,
               (f*g-d*i)*scale,(a*i-c*g)*scale,(c*d-a*f)*scale,
               (d*h-e*g)*scale,(b*g-a*h)*scale,(a*e-b*d)*scale};
    return std::all_of(inverse.v.begin(),inverse.v.end(),
                       [](double value){return std::isfinite(value);});
}

// Symmetric transfer error balances forward and inverse reprojection errors:
// e = sqrt((||H p - q||^2 + ||H^-1 q - p||^2) / 2).
// Measure the correspondence in both directions: B->A and A->B. The symmetric error
// penalizes a model that behaves well in only one direction. Invalid/near-infinite
// projections return infinity so they cannot become inliers.
double symmetricTransferError(const Mat3& forward, const Mat3& backward,
                              const Point2& source, const Point2& destination) {
    const double forward_error=reprojectionError(forward,source,destination);
    const double backward_error=reprojectionError(backward,destination,source);
    if (!std::isfinite(forward_error) || !std::isfinite(backward_error)) return 1e12;
    return std::sqrt(0.5*(forward_error*forward_error+backward_error*backward_error));
}

bool sampleHasSpatialSupport(const std::vector<Point2>& points,
                             const std::vector<int>& sample) {
    if (sample.size() < 4) return false;
    double global_min_x = 1e100, global_min_y = 1e100;
    double global_max_x = -1e100, global_max_y = -1e100;
    for (const Point2& p : points) {
        global_min_x = std::min(global_min_x, p.x);
        global_min_y = std::min(global_min_y, p.y);
        global_max_x = std::max(global_max_x, p.x);
        global_max_y = std::max(global_max_y, p.y);
    }
    const double global_w = std::max(1.0, global_max_x - global_min_x);
    const double global_h = std::max(1.0, global_max_y - global_min_y);
    double min_x = 1e100, min_y = 1e100;
    double max_x = -1e100, max_y = -1e100;
    for (int idx : sample) {
        const Point2& p = points[static_cast<std::size_t>(idx)];
        min_x = std::min(min_x, p.x); min_y = std::min(min_y, p.y);
        max_x = std::max(max_x, p.x); max_y = std::max(max_y, p.y);
    }
    if ((max_x - min_x) < 0.03 * global_w ||
        (max_y - min_y) < 0.03 * global_h) return false;

    double max_twice_area = 0.0;
    for (std::size_t i = 0; i < sample.size(); ++i) {
        for (std::size_t j = i + 1; j < sample.size(); ++j) {
            for (std::size_t k = j + 1; k < sample.size(); ++k) {
                const Point2& a = points[static_cast<std::size_t>(sample[i])];
                const Point2& b = points[static_cast<std::size_t>(sample[j])];
                const Point2& c = points[static_cast<std::size_t>(sample[k])];
                const double area2 = std::abs((b.x-a.x)*(c.y-a.y) -
                                              (b.y-a.y)*(c.x-a.x));
                max_twice_area = std::max(max_twice_area, area2);
            }
        }
    }
    return max_twice_area >= 0.0008 * global_w * global_h;
}


// Returns the requested percentile from a copy of the residual sample distribution.
double percentile(std::vector<double> values, double fraction) {
    if (values.empty()) return 0.0;
    std::sort(values.begin(), values.end());
    const double position = std::clamp(fraction, 0.0, 1.0) * (values.size() - 1);
    const std::size_t lower = static_cast<std::size_t>(std::floor(position));
    const std::size_t upper = static_cast<std::size_t>(std::ceil(position));
    const double weight = position - lower;
    return values[lower] * (1.0 - weight) + values[upper] * weight;
}

} // End anonymous namespace

// Robustly estimates a B-to-A transform; candidate samples are scored by reprojection consistency.
// Robust estimation around fitHomography(): sample four matches, reject spatially
// degenerate samples, fit a candidate, and classify matches by symmetric transfer error.
// Refit the best consensus using all its inliers. Returned indices address the input
// matches array; this function does not know which matches are reserved for hold-out.
bool estimateHomographyRansac(const std::vector<Feature>& features_a,
                              const std::vector<Feature>& features_b,
                              const std::vector<Match>& matches,
                              HomographyResult& result,
                              double reprojection_threshold_px) {
    if (matches.size() < 4) return false;
    const double inlier_threshold = (std::isfinite(reprojection_threshold_px) && reprojection_threshold_px > 0.0)
        ? reprojection_threshold_px : Config::ransac_reprojection_threshold_reference_px;

    std::vector<std::size_t> ordered_match_indices;
    ordered_match_indices.reserve(matches.size());
    for (std::size_t i = 0; i < matches.size(); ++i) {
        const Match& m = matches[i];
        if (m.index_a >= 0 && m.index_b >= 0 &&
            m.index_a < static_cast<int>(features_a.size()) &&
            m.index_b < static_cast<int>(features_b.size()))
            ordered_match_indices.push_back(i);
    }
    std::stable_sort(ordered_match_indices.begin(), ordered_match_indices.end(),
        [&](std::size_t lhs, std::size_t rhs) {
            const Match& a = matches[lhs];
            const Match& b = matches[rhs];
            if (a.ratio != b.ratio) return a.ratio < b.ratio;
            if (a.distance != b.distance) return a.distance < b.distance;
            return lhs < rhs;
        });

    std::vector<Point2> src_b;
    std::vector<Point2> dst_a;
    src_b.reserve(ordered_match_indices.size());
    dst_a.reserve(ordered_match_indices.size());
    for (std::size_t original_index : ordered_match_indices) {
        const Match& m = matches[original_index];
        const auto& pa = features_a[static_cast<std::size_t>(m.index_a)].keypoint;
        const auto& pb = features_b[static_cast<std::size_t>(m.index_b)].keypoint;
        dst_a.push_back({pa.x, pa.y});
        src_b.push_back({pb.x, pb.y});
    }
    if (src_b.size() < 4) return false;

    std::mt19937 rng(Config::ransac_seed);
    std::vector<int> best_inliers;
    Mat3 best_h;
    double best_squared_error = 1e100;
    int iteration_limit = Config::ransac_max_iterations;
    const int growth_iterations = std::max(1, static_cast<int>(std::lround(
        Config::ransac_max_iterations * Config::prosac_growth_fraction)));

    for (int iteration = 0; iteration < iteration_limit; ++iteration) {
        const double growth = std::min(1.0, static_cast<double>(iteration + 1) / growth_iterations);
        const int pool_size = std::min(static_cast<int>(src_b.size()),
            std::max(4, 4 + static_cast<int>(std::floor((src_b.size() - 4) * growth))));
        std::uniform_int_distribution<int> pick(0, pool_size - 1);
        std::vector<int> sample;
        sample.reserve(4);
        while (sample.size() < 4) {
            const int candidate = pick(rng);
            if (std::find(sample.begin(), sample.end(), candidate) == sample.end())
                sample.push_back(candidate);
        }

        if (!sampleHasSpatialSupport(src_b, sample) ||
            !sampleHasSpatialSupport(dst_a, sample)) continue;

        Mat3 candidate_h, candidate_inverse;
        if (!fitHomography(src_b, dst_a, sample, candidate_h) ||
            !invertHomography(candidate_h, candidate_inverse)) continue;

        std::vector<int> inliers;
        double squared_error = 0.0;
        for (std::size_t i = 0; i < src_b.size(); ++i) {
            const double e = symmetricTransferError(candidate_h, candidate_inverse,
                                                    src_b[i], dst_a[i]);
            if (e <= inlier_threshold) {
                inliers.push_back(static_cast<int>(i));
                squared_error += e * e;
            }
        }

        if (inliers.size() > best_inliers.size() ||
            (inliers.size() == best_inliers.size() && squared_error < best_squared_error)) {
            best_inliers = std::move(inliers);
            best_h = candidate_h;
            best_squared_error = squared_error;

            if (pool_size == static_cast<int>(src_b.size())) {
                const double ratio = static_cast<double>(best_inliers.size()) / src_b.size();
                if (ratio > 0.0 && ratio < 1.0) {
                    const double miss = 1.0 - std::pow(ratio, 4.0);
                    if (miss > 1e-12 && miss < 1.0) {
                        const int required = static_cast<int>(std::ceil(
                            std::log(1.0 - Config::ransac_confidence) / std::log(miss)));
                        iteration_limit = std::min(iteration_limit, std::max(iteration + 1, required));
                    }
                } else if (ratio >= 1.0) {
                    iteration_limit = iteration + 1;
                }
            }
        }
    }

    if (best_inliers.size() < Config::min_inliers) return false;

    Mat3 refined;
    if (fitHomography(src_b, dst_a, best_inliers, refined)) best_h = refined;

    Mat3 best_inverse;
    if (!invertHomography(best_h, best_inverse)) return false;
    std::vector<int> refined_inliers;
    double squared_error = 0.0;
    for (std::size_t i = 0; i < src_b.size(); ++i) {
        const double e = symmetricTransferError(best_h, best_inverse, src_b[i], dst_a[i]);
        if (e <= inlier_threshold) {
            refined_inliers.push_back(static_cast<int>(i));
            squared_error += e * e;
        }
    }
    if (refined_inliers.size() >= Config::min_inliers) {
        Mat3 second_refit;
        if (fitHomography(src_b, dst_a, refined_inliers, second_refit)) best_h = second_refit;
        best_inliers = std::move(refined_inliers);
    }

    if (!invertHomography(best_h, best_inverse)) return false;
    squared_error = 0.0;
    for (int idx : best_inliers) {
        const double e = symmetricTransferError(best_h, best_inverse,
            src_b[static_cast<std::size_t>(idx)], dst_a[static_cast<std::size_t>(idx)]);
        squared_error += e * e;
    }

    result.b_to_a = best_h;
    result.inlier_match_indices.clear();
    result.inlier_match_indices.reserve(best_inliers.size());
    for (int ordered_index : best_inliers) {
        if (ordered_index >= 0 && ordered_index < static_cast<int>(ordered_match_indices.size()))
            result.inlier_match_indices.push_back(
                static_cast<int>(ordered_match_indices[static_cast<std::size_t>(ordered_index)]));
    }
    result.rmse = std::sqrt(squared_error / std::max<std::size_t>(1, best_inliers.size()));
    return true;
}


// Evaluate a fixed transform without modifying it. Callers should supply correspondences
// excluded from fitting. Report valid projections, threshold-consistent points, inlier-only
// RMSE/median/p90, and raw p90 including outliers to expose poor generalization.
HomographyValidationSummary evaluateHomographyHoldout(
    const Mat3& b_to_a,
    const std::vector<PointCorrespondence>& points,
    double reprojection_threshold_px) {
    HomographyValidationSummary out;
    out.input_points = points.size();
    if (!std::isfinite(reprojection_threshold_px) || reprojection_threshold_px <= 0.0)
        return out;

    Mat3 a_to_b;
    if (!invertHomography(b_to_a, a_to_b)) return out;

    std::vector<double> errors;
    errors.reserve(points.size());
    std::vector<double> inlier_errors;
    inlier_errors.reserve(points.size());
    double squared_error = 0.0;
    for (const PointCorrespondence& point : points) {
        if (!std::isfinite(point.ax) || !std::isfinite(point.ay) ||
            !std::isfinite(point.bx) || !std::isfinite(point.by)) continue;
        const Point2 src_b{point.bx, point.by};
        const Point2 dst_a{point.ax, point.ay};
        const double error = symmetricTransferError(b_to_a, a_to_b, src_b, dst_a);
        if (!std::isfinite(error) || error >= 1e11) continue;
        ++out.valid_points;
        errors.push_back(error);
        if (error <= reprojection_threshold_px) {
            ++out.consistent_points;
            inlier_errors.push_back(error);
            squared_error += error * error;
        }
    }
    if (out.valid_points > 0) {
        out.consistency_ratio = static_cast<double>(out.consistent_points) /
                                static_cast<double>(out.valid_points);
        out.raw_p90_px = percentile(errors, 0.90);
    }
    if (!inlier_errors.empty()) {
        out.rmse_px = std::sqrt(squared_error / static_cast<double>(inlier_errors.size()));
        out.median_px = percentile(inlier_errors, 0.50);
        out.p90_px = percentile(inlier_errors, 0.90);
    }
    return out;
}

} // End namespace stitch
