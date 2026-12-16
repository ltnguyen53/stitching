// ============================================================================
// CUDA V1 - STAGE 5: HOMOGRAPHY ESTIMATION
// ============================================================================
// Kernel 13, ransacFitScoreKernel:
//   One CUDA thread owns one four-point RANSAC hypothesis. It performs the
//   complete Hartley-normalized DLT fit, Jacobi 9x9 smallest-eigenvector solve,
//   homography denormalization/inversion, and symmetric transfer-error scoring.
//
// The host retains the small sequential decisions from V0: stable input-match
// ordering, seeded mt19937 sample generation, spatial-support rejection,
// best-model tie-breaking, adaptive stopping, and the two final inlier refits.
// The hypothesis results include an inlier bitset, so CPU refitting does not
// need to re-run the full scoring pass for the selected model.
// ============================================================================

#include "stitch_cuda/v1/stage5_homography.cuh"

#include "stitch/config.hpp"
#include "stitch_cuda/cuda_buffer.cuh"
#include "stitch_cuda/cuda_check.cuh"
#include "stitch_cuda/cuda_timing.cuh"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <random>
#include <stdexcept>
#include <utility>
#include <vector>

namespace stitch_cuda::v1 {
namespace {

constexpr int kThreadsPerBlock = 64;
// Use one large deterministic batch in Basic CUDA so the one-thread-per-
// hypothesis mapping launches enough blocks to occupy the T4. CPU adaptive
// stopping still selects only the same RANSAC prefix as V0; results beyond
// that stopping point are ignored. A streaming/batched early-stop optimization
// can be evaluated later after profiling.
constexpr int kHypothesesPerBatch = stitch::Config::ransac_max_iterations;

__device__ __forceinline__ bool finiteDouble(double value) {
    return isfinite(value) != 0;
}

__device__ __forceinline__ bool projectPointDevice(
    const double h[9], const DevicePoint2& point, DevicePoint2& output) {
    const double z = h[6] * point.x + h[7] * point.y + h[8];
    if (fabs(z) < 1.0e-12) return false;
    output.x = (h[0] * point.x + h[1] * point.y + h[2]) / z;
    output.y = (h[3] * point.x + h[4] * point.y + h[5]) / z;
    return finiteDouble(output.x) && finiteDouble(output.y);
}

__device__ __forceinline__ void normalizeFourPointSet(
    const DevicePoint2* points,
    const DeviceRansacSample& sample,
    bool source_set,
    double transform[9],
    double inverse[9],
    bool& valid) {
    double centroid_x = 0.0;
    double centroid_y = 0.0;
    for (int slot = 0; slot < 4; ++slot) {
        const DevicePoint2& point = points[sample.indices[slot]];
        centroid_x += point.x;
        centroid_y += point.y;
    }
    centroid_x *= 0.25;
    centroid_y *= 0.25;

    double mean_distance = 0.0;
    for (int slot = 0; slot < 4; ++slot) {
        const DevicePoint2& point = points[sample.indices[slot]];
        const double dx = point.x - centroid_x;
        const double dy = point.y - centroid_y;
        mean_distance += hypot(dx, dy);
    }
    mean_distance *= 0.25;
    if (!finiteDouble(mean_distance) || mean_distance < 1.0e-9) {
        valid = false;
        return;
    }

    const double scale = sqrt(2.0) / mean_distance;
    transform[0] = scale; transform[1] = 0.0; transform[2] = -scale * centroid_x;
    transform[3] = 0.0; transform[4] = scale; transform[5] = -scale * centroid_y;
    transform[6] = 0.0; transform[7] = 0.0; transform[8] = 1.0;
    inverse[0] = 1.0 / scale; inverse[1] = 0.0; inverse[2] = centroid_x;
    inverse[3] = 0.0; inverse[4] = 1.0 / scale; inverse[5] = centroid_y;
    inverse[6] = 0.0; inverse[7] = 0.0; inverse[8] = 1.0;
    (void)source_set;
}

__device__ __forceinline__ void accumulateDltRow(double ata[81], const double row[9]) {
    for (int r = 0; r < 9; ++r) {
        for (int c = 0; c < 9; ++c) {
            ata[r * 9 + c] += row[r] * row[c];
        }
    }
}

// Jacobi diagonalization copied in mathematical structure from V0's
// smallestEigenvectorSymmetric9(). The matrix and eigenvector accumulator use
// double precision because this 9x9 solve is sensitive to rounding.
__device__ bool smallestEigenvectorSymmetric9Device(double matrix[81], double eigenvector[9]) {
    double vectors[81];
    for (int i = 0; i < 81; ++i) vectors[i] = 0.0;
    for (int i = 0; i < 9; ++i) vectors[i * 9 + i] = 1.0;

    constexpr int max_iterations = 2000;
    for (int iteration = 0; iteration < max_iterations; ++iteration) {
        int p = 0;
        int q = 1;
        double largest = 0.0;
        for (int r = 0; r < 9; ++r) {
            for (int c = r + 1; c < 9; ++c) {
                const double value = fabs(matrix[r * 9 + c]);
                if (value > largest) {
                    largest = value;
                    p = r;
                    q = c;
                }
            }
        }
        if (largest < 1.0e-13) break;

        const double app = matrix[p * 9 + p];
        const double aqq = matrix[q * 9 + q];
        const double apq = matrix[p * 9 + q];
        if (fabs(apq) < 1.0e-18) continue;
        const double tau = (aqq - app) / (2.0 * apq);
        const double t = (tau >= 0.0 ? 1.0 : -1.0) /
                         (fabs(tau) + sqrt(1.0 + tau * tau));
        const double cosine = 1.0 / sqrt(1.0 + t * t);
        const double sine = t * cosine;

        for (int k = 0; k < 9; ++k) {
            if (k == p || k == q) continue;
            const double akp = matrix[k * 9 + p];
            const double akq = matrix[k * 9 + q];
            matrix[k * 9 + p] = matrix[p * 9 + k] = cosine * akp - sine * akq;
            matrix[k * 9 + q] = matrix[q * 9 + k] = sine * akp + cosine * akq;
        }
        matrix[p * 9 + p] = app - t * apq;
        matrix[q * 9 + q] = aqq + t * apq;
        matrix[p * 9 + q] = matrix[q * 9 + p] = 0.0;

        for (int k = 0; k < 9; ++k) {
            const double vkp = vectors[k * 9 + p];
            const double vkq = vectors[k * 9 + q];
            vectors[k * 9 + p] = cosine * vkp - sine * vkq;
            vectors[k * 9 + q] = sine * vkp + cosine * vkq;
        }
    }

    int smallest = 0;
    for (int i = 1; i < 9; ++i) {
        if (matrix[i * 9 + i] < matrix[smallest * 9 + smallest]) smallest = i;
    }
    double norm_squared = 0.0;
    for (int i = 0; i < 9; ++i) {
        eigenvector[i] = vectors[i * 9 + smallest];
        norm_squared += eigenvector[i] * eigenvector[i];
    }
    const double norm = sqrt(norm_squared);
    if (!finiteDouble(norm) || norm < 1.0e-12) return false;
    for (int i = 0; i < 9; ++i) eigenvector[i] /= norm;
    return true;
}

__device__ __forceinline__ void multiply3x3Device(
    const double a[9], const double b[9], double output[9]) {
    for (int i = 0; i < 9; ++i) output[i] = 0.0;
    for (int row = 0; row < 3; ++row) {
        for (int inner = 0; inner < 3; ++inner) {
            for (int column = 0; column < 3; ++column) {
                output[row * 3 + column] +=
                    a[row * 3 + inner] * b[inner * 3 + column];
            }
        }
    }
}

__device__ bool fitFourPointNormalizedDltDevice(
    const DevicePoint2* source_b,
    const DevicePoint2* destination_a,
    const DeviceRansacSample& sample,
    double homography[9]) {
    double source_transform[9], source_inverse[9];
    double destination_transform[9], destination_inverse[9];
    bool valid = true;
    normalizeFourPointSet(source_b, sample, true,
                          source_transform, source_inverse, valid);
    if (!valid) return false;
    normalizeFourPointSet(destination_a, sample, false,
                          destination_transform, destination_inverse, valid);
    if (!valid) return false;

    double ata[81];
    for (int i = 0; i < 81; ++i) ata[i] = 0.0;

    for (int slot = 0; slot < 4; ++slot) {
        const int point_index = sample.indices[slot];
        const DevicePoint2& source = source_b[point_index];
        const DevicePoint2& destination = destination_a[point_index];
        const double sx = source_transform[0] * source.x + source_transform[2];
        const double sy = source_transform[4] * source.y + source_transform[5];
        const double dx = destination_transform[0] * destination.x + destination_transform[2];
        const double dy = destination_transform[4] * destination.y + destination_transform[5];
        const double row_u[9] = {-sx, -sy, -1.0, 0.0, 0.0, 0.0,
                                 dx * sx, dx * sy, dx};
        const double row_v[9] = {0.0, 0.0, 0.0, -sx, -sy, -1.0,
                                 dy * sx, dy * sy, dy};
        accumulateDltRow(ata, row_u);
        accumulateDltRow(ata, row_v);
    }

    double solution[9];
    if (!smallestEigenvectorSymmetric9Device(ata, solution)) return false;

    double normalized_h[9];
    for (int i = 0; i < 9; ++i) normalized_h[i] = solution[i];
    double intermediate[9];
    multiply3x3Device(normalized_h, source_transform, intermediate);
    multiply3x3Device(destination_inverse, intermediate, homography);

    double scale = homography[8];
    if (fabs(scale) < 1.0e-10) {
        double norm_squared = 0.0;
        for (int i = 0; i < 9; ++i) norm_squared += homography[i] * homography[i];
        scale = sqrt(norm_squared);
    }
    if (!finiteDouble(scale) || fabs(scale) < 1.0e-12) return false;
    for (int i = 0; i < 9; ++i) {
        homography[i] /= scale;
        if (!finiteDouble(homography[i])) return false;
    }
    return true;
}

__device__ bool invertHomographyDevice(const double h[9], double inverse[9]) {
    const double a = h[0], b = h[1], c = h[2];
    const double d = h[3], e = h[4], f = h[5];
    const double g = h[6], hh = h[7], i = h[8];
    const double determinant = a * (e * i - f * hh) -
                               b * (d * i - f * g) +
                               c * (d * hh - e * g);
    if (!finiteDouble(determinant) || fabs(determinant) < 1.0e-14) return false;
    const double scale = 1.0 / determinant;
    inverse[0] = (e * i - f * hh) * scale;
    inverse[1] = (c * hh - b * i) * scale;
    inverse[2] = (b * f - c * e) * scale;
    inverse[3] = (f * g - d * i) * scale;
    inverse[4] = (a * i - c * g) * scale;
    inverse[5] = (c * d - a * f) * scale;
    inverse[6] = (d * hh - e * g) * scale;
    inverse[7] = (b * g - a * hh) * scale;
    inverse[8] = (a * e - b * d) * scale;
    for (int index = 0; index < 9; ++index) {
        if (!finiteDouble(inverse[index])) return false;
    }
    return true;
}

__device__ __forceinline__ double symmetricTransferErrorDevice(
    const double forward[9], const double backward[9],
    const DevicePoint2& source, const DevicePoint2& destination) {
    DevicePoint2 forward_projected{};
    DevicePoint2 backward_projected{};
    double forward_error = 1.0e12;
    double backward_error = 1.0e12;
    if (projectPointDevice(forward, source, forward_projected)) {
        const double dx = forward_projected.x - destination.x;
        const double dy = forward_projected.y - destination.y;
        forward_error = hypot(dx, dy);
    }
    if (projectPointDevice(backward, destination, backward_projected)) {
        const double dx = backward_projected.x - source.x;
        const double dy = backward_projected.y - source.y;
        backward_error = hypot(dx, dy);
    }
    if (!finiteDouble(forward_error) || !finiteDouble(backward_error)) return 1.0e12;
    return sqrt(0.5 * (forward_error * forward_error + backward_error * backward_error));
}

// One thread performs a complete independent RANSAC hypothesis. Inlier masks
// are packed into 32-bit words to keep result transfers compact. Each thread
// writes only to its own row of the bitset, so no atomics are required.
__global__ void ransacFitScoreKernel(
    const DevicePoint2* source_b,
    const DevicePoint2* destination_a,
    const DeviceRansacSample* samples,
    DeviceHypothesisResult* results,
    std::uint32_t* inlier_masks,
    int hypothesis_count,
    int correspondence_count,
    int mask_word_count,
    double inlier_threshold) {
    const int hypothesis_index = blockIdx.x * blockDim.x + threadIdx.x;
    if (hypothesis_index >= hypothesis_count) return;

    DeviceHypothesisResult& result = results[hypothesis_index];
    result.squared_error = 0.0;
    result.inlier_count = 0;
    result.valid = 0;
    for (int coefficient = 0; coefficient < 9; ++coefficient)
        result.homography[coefficient] = 0.0;

    const DeviceRansacSample sample = samples[hypothesis_index];
    const std::size_t mask_base = static_cast<std::size_t>(hypothesis_index) *
                                  static_cast<std::size_t>(mask_word_count);
    if (!sample.valid) {
        for (int word = 0; word < mask_word_count; ++word)
            inlier_masks[mask_base + word] = 0U;
        return;
    }

    double homography[9];
    double inverse[9];
    if (!fitFourPointNormalizedDltDevice(
            source_b, destination_a, sample, homography) ||
        !invertHomographyDevice(homography, inverse)) {
        for (int word = 0; word < mask_word_count; ++word)
            inlier_masks[mask_base + word] = 0U;
        return;
    }

    int inlier_count = 0;
    double squared_error = 0.0;
    for (int word = 0; word < mask_word_count; ++word) {
        std::uint32_t packed_inliers = 0U;
        const int first_index = word * 32;
        for (int bit = 0; bit < 32; ++bit) {
            const int correspondence_index = first_index + bit;
            if (correspondence_index >= correspondence_count) break;
            const double error = symmetricTransferErrorDevice(
                homography, inverse,
                source_b[correspondence_index],
                destination_a[correspondence_index]);
            if (error <= inlier_threshold) {
                packed_inliers |= (std::uint32_t{1} << bit);
                ++inlier_count;
                squared_error += error * error;
            }
        }
        inlier_masks[mask_base + word] = packed_inliers;
    }

    for (int coefficient = 0; coefficient < 9; ++coefficient)
        result.homography[coefficient] = homography[coefficient];
    result.squared_error = squared_error;
    result.inlier_count = inlier_count;
    result.valid = 1;
}

} // namespace

Stage5HomographyResultV1 runStage5HomographyV1(
    const std::vector<stitch::Feature>& features_a,
    const std::vector<stitch::Feature>& features_b,
    const std::vector<stitch::Match>& training_matches,
    double reprojection_threshold_px,
    CudaStream& stream) {
    const auto total_start = std::chrono::steady_clock::now();
    Stage5HomographyResultV1 output;

    if (!std::isfinite(reprojection_threshold_px) || reprojection_threshold_px <= 0.0)
        throw std::invalid_argument("Stage 5 requires a finite positive reprojection threshold.");

    const auto preparation_start = std::chrono::steady_clock::now();
    PreparedHomographyDataV1 prepared = prepareHomographyDataV1(
        features_a, features_b, training_matches);
    const std::size_t correspondence_count_size = prepared.source_b.size();
    if (correspondence_count_size < 4) {
        output.timing.total_host_ms = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - total_start).count();
        return output;
    }
    if (correspondence_count_size > static_cast<std::size_t>(std::numeric_limits<int>::max()))
        throw std::overflow_error("Stage 5 correspondence count exceeds CUDA integer indexing.");

    const int correspondence_count = static_cast<int>(correspondence_count_size);
    const int mask_word_count = (correspondence_count + 31) / 32;
    const std::size_t max_mask_words =
        static_cast<std::size_t>(kHypothesesPerBatch) * static_cast<std::size_t>(mask_word_count);
    if (mask_word_count <= 0 || max_mask_words >
        std::numeric_limits<std::size_t>::max() / sizeof(std::uint32_t)) {
        throw std::overflow_error("Stage 5 inlier bitset allocation size overflow.");
    }
    output.timing.host_sample_schedule_ms += std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - preparation_start).count();

    // Upload correspondence coordinates once. The arrays are small compared
    // with image buffers and are reused by every RANSAC batch.
    DeviceBuffer<DevicePoint2> device_source(correspondence_count_size);
    DeviceBuffer<DevicePoint2> device_destination(correspondence_count_size);
    CudaEventTimer correspondence_upload_timer;
    correspondence_upload_timer.start(stream.get());
    device_source.copyFromHost(prepared.source_b.data(), correspondence_count_size, stream.get());
    device_destination.copyFromHost(
        prepared.destination_a.data(), correspondence_count_size, stream.get());
    correspondence_upload_timer.stop(stream.get());
    output.timing.correspondence_upload_ms = correspondence_upload_timer.elapsedMilliseconds();

    DeviceBuffer<DeviceRansacSample> device_samples(kHypothesesPerBatch);
    DeviceBuffer<DeviceHypothesisResult> device_results(kHypothesesPerBatch);
    DeviceBuffer<std::uint32_t> device_inlier_masks(max_mask_words);

    std::vector<DeviceRansacSample> host_samples;
    std::vector<DeviceHypothesisResult> host_results;
    std::vector<std::uint32_t> host_masks;
    host_samples.reserve(kHypothesesPerBatch);
    host_results.resize(kHypothesesPerBatch);
    host_masks.resize(max_mask_words);

    std::mt19937 rng(stitch::Config::ransac_seed);
    bool has_best_model = false;
    double best_homography[9]{};
    double best_squared_error = 1.0e100;
    int best_inlier_count = 0;
    std::vector<std::uint32_t> best_inlier_mask(static_cast<std::size_t>(mask_word_count), 0U);
    int iteration_limit = stitch::Config::ransac_max_iterations;
    int next_iteration = 0;

    while (next_iteration < iteration_limit) {
        const int batch_count = std::min(
            kHypothesesPerBatch, iteration_limit - next_iteration);
        host_samples.clear();
        const auto schedule_start = std::chrono::steady_clock::now();
        for (int local_index = 0; local_index < batch_count; ++local_index) {
            const int iteration = next_iteration + local_index;
            host_samples.push_back(makeRansacSampleV1(
                iteration, correspondence_count,
                prepared.source_b, prepared.destination_a, rng));
            ++output.diagnostics.scheduled_iterations;
            if (!host_samples.back().valid)
                ++output.diagnostics.spatially_rejected_samples;
        }
        output.timing.host_sample_schedule_ms += std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - schedule_start).count();

        CudaEventTimer sample_upload_timer;
        sample_upload_timer.start(stream.get());
        device_samples.copyFromHost(
            host_samples.data(), static_cast<std::size_t>(batch_count), stream.get());
        sample_upload_timer.stop(stream.get());
        output.timing.sample_upload_ms += sample_upload_timer.elapsedMilliseconds();

        CudaEventTimer kernel_timer;
        kernel_timer.start(stream.get());
        const int grid_size = (batch_count + kThreadsPerBlock - 1) / kThreadsPerBlock;
        ransacFitScoreKernel<<<grid_size, kThreadsPerBlock, 0, stream.get()>>>(
            device_source.data(), device_destination.data(), device_samples.data(),
            device_results.data(), device_inlier_masks.data(),
            batch_count, correspondence_count, mask_word_count,
            reprojection_threshold_px);
        STITCH_CUDA_CHECK_LAUNCH("ransacFitScoreKernel");
        kernel_timer.stop(stream.get());
        output.timing.fit_score_kernel_ms += kernel_timer.elapsedMilliseconds();

        CudaEventTimer download_timer;
        download_timer.start(stream.get());
        device_results.copyToHost(host_results.data(),
                                  static_cast<std::size_t>(batch_count), stream.get());
        device_inlier_masks.copyToHost(
            host_masks.data(), static_cast<std::size_t>(batch_count) *
                                   static_cast<std::size_t>(mask_word_count),
            stream.get());
        download_timer.stop(stream.get());
        output.timing.result_download_ms += download_timer.elapsedMilliseconds();
        stream.synchronize();

        output.diagnostics.gpu_hypotheses_evaluated += batch_count;
        for (int local_index = 0; local_index < batch_count; ++local_index) {
            if (host_results[static_cast<std::size_t>(local_index)].valid)
                ++output.diagnostics.valid_hypotheses;
        }

        // Process hypotheses in original RANSAC iteration order. GPU work for
        // the tail of a batch may already be complete when adaptive stopping
        // shortens the limit; those tail results are intentionally ignored.
        const auto control_start = std::chrono::steady_clock::now();
        bool stop_after_batch = false;
        for (int local_index = 0; local_index < batch_count; ++local_index) {
            const DeviceRansacSample& sample = host_samples[static_cast<std::size_t>(local_index)];
            const DeviceHypothesisResult& hypothesis =
                host_results[static_cast<std::size_t>(local_index)];
            ++output.diagnostics.ransac_iterations_considered;

            if (hypothesis.valid) {
                if (hypothesis.inlier_count > best_inlier_count ||
                    (hypothesis.inlier_count == best_inlier_count &&
                     hypothesis.squared_error < best_squared_error)) {
                    has_best_model = true;
                    best_inlier_count = hypothesis.inlier_count;
                    best_squared_error = hypothesis.squared_error;
                    for (int coefficient = 0; coefficient < 9; ++coefficient)
                        best_homography[coefficient] = hypothesis.homography[coefficient];
                    const std::size_t mask_offset =
                        static_cast<std::size_t>(local_index) *
                        static_cast<std::size_t>(mask_word_count);
                    std::copy_n(host_masks.data() + mask_offset,
                                mask_word_count, best_inlier_mask.data());

                    // Preserve V0's adaptive stopping update exactly: it is only
                    // considered after the PROSAC-like pool has reached all matches.
                    if (sample.pool_size == correspondence_count) {
                        const double inlier_ratio =
                            static_cast<double>(best_inlier_count) /
                            static_cast<double>(correspondence_count);
                        if (inlier_ratio > 0.0 && inlier_ratio < 1.0) {
                            const double miss_probability =
                                1.0 - std::pow(inlier_ratio, 4.0);
                            if (miss_probability > 1.0e-12 && miss_probability < 1.0) {
                                const int required = static_cast<int>(std::ceil(
                                    std::log(1.0 - stitch::Config::ransac_confidence) /
                                    std::log(miss_probability)));
                                iteration_limit = std::min(
                                    iteration_limit, std::max(sample.iteration + 1, required));
                            }
                        } else if (inlier_ratio >= 1.0) {
                            iteration_limit = sample.iteration + 1;
                        }
                    }
                }
            }

            if (sample.iteration + 1 >= iteration_limit) {
                stop_after_batch = true;
                break;
            }
        }
        output.timing.host_best_model_control_ms +=
            std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - control_start).count();

        next_iteration += batch_count;
        if (stop_after_batch) break;
    }

    output.diagnostics.best_inlier_count = best_inlier_count;
    output.diagnostics.best_squared_symmetric_error = best_squared_error;
    if (!has_best_model || best_inlier_count < static_cast<int>(stitch::Config::min_inliers)) {
        output.timing.total_gpu_ms = output.timing.correspondence_upload_ms +
            output.timing.sample_upload_ms + output.timing.fit_score_kernel_ms +
            output.timing.result_download_ms;
        output.timing.total_host_ms = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - total_start).count();
        return output;
    }

    const auto refit_start = std::chrono::steady_clock::now();
    output.success = finalizeHomographyHostV1(
        prepared, best_homography, best_inlier_mask,
        reprojection_threshold_px, output.homography);
    output.timing.host_refit_ms = std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - refit_start).count();

    output.timing.total_gpu_ms = output.timing.correspondence_upload_ms +
        output.timing.sample_upload_ms + output.timing.fit_score_kernel_ms +
        output.timing.result_download_ms;
    output.timing.total_host_ms = std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - total_start).count();
    return output;
}

} // namespace stitch_cuda::v1
