
#include "stitch/features.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <limits>
#include <set>
#include <vector>

namespace {
stitch::GrayImage makeTexture(int width, int height) {
    stitch::GrayImage image;
    image.width = width;
    image.height = height;
    image.pixels.resize(static_cast<std::size_t>(width) * height);
    for (int y = 0; y < height; ++y) {
        for (int x = 0; x < width; ++x) {
            const double wave = 0.20 * std::sin(x * 0.071) +
                                0.17 * std::cos(y * 0.093) +
                                0.13 * std::sin((x + y) * 0.047);
            const bool checker = ((x / 13) + (y / 17)) % 2 == 0;
            const double block = checker ? 0.18 : -0.18;
            const double dots = ((x % 47) < 5 && (y % 41) < 5) ? 0.25 : 0.0;
            image.at(x, y) = static_cast<float>(std::clamp(0.5 + wave + block + dots, 0.0, 1.0));
        }
    }
    return image;
}

stitch::GrayImage resizeHalf(const stitch::GrayImage& source) {
    stitch::GrayImage out;
    out.width = source.width / 2;
    out.height = source.height / 2;
    out.pixels.resize(static_cast<std::size_t>(out.width) * out.height);
    for (int y = 0; y < out.height; ++y)
        for (int x = 0; x < out.width; ++x)
            out.at(x, y) = 0.25f * (source.at(2*x, 2*y) + source.at(2*x+1, 2*y) +
                                   source.at(2*x, 2*y+1) + source.at(2*x+1, 2*y+1));
    return out;
}

float sampleBilinear(const stitch::GrayImage& image, double x, double y) {
    if (x < 0.0 || y < 0.0 || x >= image.width - 1.0 || y >= image.height - 1.0) return 0.0f;
    const int x0 = static_cast<int>(std::floor(x));
    const int y0 = static_cast<int>(std::floor(y));
    const float dx = static_cast<float>(x - x0);
    const float dy = static_cast<float>(y - y0);
    return (1.0f - dy) * ((1.0f - dx) * image.at(x0, y0) + dx * image.at(x0 + 1, y0)) +
           dy * ((1.0f - dx) * image.at(x0, y0 + 1) + dx * image.at(x0 + 1, y0 + 1));
}

stitch::GrayImage transformImage(const stitch::GrayImage& source,
                                 double angle_radians, double tx, double ty,
                                 double gain, double bias) {
    stitch::GrayImage out{source.width, source.height,
                          std::vector<float>(source.pixels.size(), 0.0f)};
    const double cx = 0.5 * (source.width - 1);
    const double cy = 0.5 * (source.height - 1);
    const double c = std::cos(angle_radians);
    const double s = std::sin(angle_radians);
    for (int y = 0; y < out.height; ++y) {
        for (int x = 0; x < out.width; ++x) {
            const double qx = x - cx - tx;
            const double qy = y - cy - ty;
            const double sx = cx + c * qx + s * qy;
            const double sy = cy - s * qx + c * qy;
            out.at(x, y) = static_cast<float>(std::clamp(
                gain * sampleBilinear(source, sx, sy) + bias, 0.0, 1.0));
        }
    }
    return out;
}

stitch::GrayImage anisotropicScaleImage(const stitch::GrayImage& source,
                                        double scale_x, double scale_y,
                                        double gain = 1.0, double bias = 0.0) {
    stitch::GrayImage out{source.width, source.height,
                          std::vector<float>(source.pixels.size(), 0.0f)};
    const double cx = 0.5 * (source.width - 1);
    const double cy = 0.5 * (source.height - 1);
    for (int y = 0; y < out.height; ++y) {
        for (int x = 0; x < out.width; ++x) {
            const double sx = cx + (x - cx) / scale_x;
            const double sy = cy + (y - cy) / scale_y;
            out.at(x, y) = static_cast<float>(std::clamp(
                gain * sampleBilinear(source, sx, sy) + bias, 0.0, 1.0));
        }
    }
    return out;
}

double descriptorDistance(const stitch::Feature& a, const stitch::Feature& b) {
    double sum = 0.0;
    for (std::size_t i = 0; i < 128; ++i) {
        const double d = a.descriptor.values[i] - b.descriptor.values[i];
        sum += d * d;
    }
    return std::sqrt(sum);
}

bool validDescriptors(const std::vector<stitch::Feature>& features) {
    for (const auto& feature : features) {
        double norm = 0.0;
        for (float value : feature.descriptor.values) {
            if (!std::isfinite(value)) return false;
            norm += static_cast<double>(value) * value;
        }
        if (std::abs(norm - 1.0) > 1e-3) return false;
        if (!(feature.keypoint.scale >= 1.0f && feature.keypoint.scale <= 4.0f)) return false;
    }
    return true;
}
}

int main() {
    const auto full = makeTexture(640, 480);
    const auto half = resizeHalf(full);
    const auto full_keypoints = stitch::detectHarris(full);
    const auto half_keypoints = stitch::detectHarris(half);
    if (full_keypoints.size() < 100 || half_keypoints.size() < 80) {
        std::cerr << "The multi-scale keypoint count is below the expected value: " << full_keypoints.size()
                  << " / " << half_keypoints.size() << "\n";
        return 1;
    }
    std::size_t subpixel_count = 0;
    for (const auto& kp : full_keypoints) {
        if (std::abs(kp.x - std::round(kp.x)) > 1e-3f ||
            std::abs(kp.y - std::round(kp.y)) > 1e-3f) ++subpixel_count;
    }
    if (subpixel_count == 0) {
        std::cerr << "Harris keypoints were not refined to subpixel coordinates\n";
        return 6;
    }

    std::set<int> full_octaves, half_octaves;
    for (const auto& kp : full_keypoints) full_octaves.insert(kp.octave);
    for (const auto& kp : half_keypoints) half_octaves.insert(kp.octave);
    if (full_octaves.size() < 2 || half_octaves.size() < 2) {
        std::cerr << "The detector did not generate keypoints at at least two pyramid levels\n";
        return 2;
    }

    const auto full_features = stitch::describeGradient128(full, full_keypoints);
    const auto half_features = stitch::describeGradient128(half, half_keypoints);
    if (full_features.size() < 80 || half_features.size() < 60 ||
        !validDescriptors(full_features) || !validDescriptors(half_features)) {
        std::cerr << "Scale-adaptive descriptor validation failed\n";
        return 3;
    }

    stitch::Keypoint full_probe;
    full_probe.x = 320.0f;
    full_probe.y = 240.0f;
    full_probe.scale = 2.0f;
    full_probe.octave = 2;
    stitch::Keypoint half_probe;
    half_probe.x = 160.0f;
    half_probe.y = 120.0f;
    half_probe.scale = 1.0f;
    half_probe.octave = 0;
    const auto full_probe_desc = stitch::describeGradient128(full, {full_probe}, true, false, false);
    const auto half_probe_desc = stitch::describeGradient128(half, {half_probe}, true, false, false);
    if (full_probe_desc.size() != 1 || half_probe_desc.size() != 1) {
        std::cerr << "Could not create the scale-adaptive descriptor test sample\n";
        return 4;
    }
    double descriptor_distance_squared = 0.0;
    for (std::size_t i = 0; i < 128; ++i) {
        const double difference = full_probe_desc[0].descriptor.values[i] -
                                  half_probe_desc[0].descriptor.values[i];
        descriptor_distance_squared += difference * difference;
    }
    const double descriptor_distance = std::sqrt(descriptor_distance_squared);
    if (!std::isfinite(descriptor_distance) || descriptor_distance > 0.75) {
        std::cerr << "Scale-adaptive descriptors do not match: " << descriptor_distance << "\n";
        return 5;
    }
    const auto full_scale_plain = stitch::describeGradient128(full, {full_probe}, true, false, false);
    const auto half_scale_plain = stitch::describeGradient128(half, {half_probe}, true, false, false);
    const auto full_scale_classic = stitch::describeGradient128(full, {full_probe}, false, false, false);
    const auto half_scale_classic = stitch::describeGradient128(half, {half_probe}, false, false, false);
    const double scale_plain_distance = descriptorDistance(full_scale_plain[0], half_scale_plain[0]);
    const double scale_classic_distance = descriptorDistance(full_scale_classic[0], half_scale_classic[0]);

    const auto photometric = transformImage(full, 0.0, 0.0, 0.0, 0.72, 0.12);
    const auto photo_desc = stitch::describeGradient128(photometric, {full_probe}, true, false, false);
    const auto source_desc = stitch::describeGradient128(full, {full_probe}, true, false, false);
    if (photo_desc.size() != 1 || source_desc.size() != 1) {
        std::cerr << "The RootSIFT illumination-stability test descriptor is missing\n";
        return 7;
    }
    const double photo_distance = descriptorDistance(photo_desc[0], source_desc[0]);
    if (!std::isfinite(photo_distance) || photo_distance > 0.12) {
        std::cerr << "RootSIFT is not sufficiently stable under gain/offset changes: " << photo_distance << "\n";
        return 8;
    }

    const auto translated = transformImage(full, 0.0, 13.0, -9.0, 1.0, 0.0);
    stitch::Keypoint translated_probe = full_probe;
    translated_probe.x += 13.0f;
    translated_probe.y -= 9.0f;
    const auto translated_desc = stitch::describeGradient128(
        translated, {translated_probe}, true, false, false);
    if (translated_desc.size() != 1 ||
        descriptorDistance(source_desc[0], translated_desc[0]) > 0.08) {
        std::cerr << "Descriptor translation-stability test failed\n";
        return 9;
    }

    constexpr double rotation = 27.0 * 3.14159265358979323846 / 180.0;
    const auto rotated = transformImage(full, rotation, 0.0, 0.0, 1.0, 0.0);
    const auto rotated_desc = stitch::describeGradient128(rotated, {full_probe}, true, true, false);
    const auto source_multi_desc = stitch::describeGradient128(full, {full_probe}, true, true, false);
    if (rotated_desc.empty() || source_multi_desc.empty() || rotated_desc.size() > 2 ||
        source_multi_desc.size() > 2) {
        std::cerr << "The multi-orientation descriptor count is incorrect\n";
        return 10;
    }
    double best_rotation_distance = std::numeric_limits<double>::infinity();
    for (const auto& lhs : source_multi_desc)
        for (const auto& rhs : rotated_desc)
            best_rotation_distance = std::min(best_rotation_distance, descriptorDistance(lhs, rhs));
    const auto rotated_single_desc = stitch::describeGradient128(rotated, {full_probe}, true, false, false);
    const auto source_single_desc = stitch::describeGradient128(full, {full_probe}, true, false, false);
    const double single_rotation_distance = descriptorDistance(source_single_desc[0], rotated_single_desc[0]);
    if (!std::isfinite(best_rotation_distance) || best_rotation_distance > 0.55 ||
        best_rotation_distance > single_rotation_distance + 1e-6) {
        std::cerr << "Rotation-stability test failed: " << best_rotation_distance << "\n";
        return 11;
    }

    const auto affine_scaled = anisotropicScaleImage(full, 1.25, 0.80);
    const auto affine_source_adapted = stitch::describeGradient128(full, {full_probe}, true, false, true);
    const auto affine_target_adapted = stitch::describeGradient128(affine_scaled, {full_probe}, true, false, true);
    const auto affine_source_plain = stitch::describeGradient128(full, {full_probe}, true, false, false);
    const auto affine_target_plain = stitch::describeGradient128(affine_scaled, {full_probe}, true, false, false);
    if (affine_source_adapted.size() != 1 || affine_target_adapted.size() != 1 ||
        affine_source_plain.size() != 1 || affine_target_plain.size() != 1) {
        std::cerr << "The affine-adaptation test descriptor is missing\n";
        return 13;
    }
    const double affine_distance_adapted = descriptorDistance(
        affine_source_adapted[0], affine_target_adapted[0]);
    const double affine_distance_plain = descriptorDistance(
        affine_source_plain[0], affine_target_plain[0]);
    if (!std::isfinite(affine_distance_adapted) ||
        affine_distance_adapted >= affine_distance_plain ||
        affine_distance_adapted > 0.80) {
        std::cerr << "Affine adaptation did not reduce descriptor distance: after correction="
                  << affine_distance_adapted << ", plain=" << affine_distance_plain << "\n";
        return 14;
    }

    stitch::GrayImage cross{160, 160, std::vector<float>(160U * 160U, 0.15f)};
    for (int y = 20; y < 140; ++y)
        for (int x = 74; x < 86; ++x) cross.at(x, y) = 0.85f;
    for (int y = 74; y < 86; ++y)
        for (int x = 20; x < 140; ++x) cross.at(x, y) = 0.85f;
    stitch::Keypoint cross_kp;
    cross_kp.x = 80.0f; cross_kp.y = 80.0f; cross_kp.scale = 1.0f;
    const auto cross_single = stitch::describeGradient128(cross, {cross_kp}, true, false, false);
    const auto cross_multi = stitch::describeGradient128(cross, {cross_kp}, true, true, false);
    if (cross_single.size() != 1 || cross_multi.size() < 2 || cross_multi.size() > 2) {
        std::cerr << "The secondary orientation peak was not retained: " << cross_single.size()
                  << " / " << cross_multi.size() << "\n";
        return 12;
    }

    std::cout << "PASS: detected feature-pyramid levels=" << full_octaves.size()
              << "/" << half_octaves.size()
              << ", keypoints=" << full_keypoints.size() << "/" << half_keypoints.size()
              << ", descriptors=" << full_features.size() << "/" << half_features.size()
              << ", subpixel-refined keypoints=" << subpixel_count
              << ", descriptor distance under 2:1 resize=" << descriptor_distance
              << " (no affine=" << scale_plain_distance << ", classic=" << scale_classic_distance << ")"
              << ", RootSIFT distance under gain/offset changes=" << photo_distance
              << ", distance after translation=" << descriptorDistance(source_desc[0], translated_desc[0])
              << ", rotation single/multi-best=" << single_rotation_distance << "/" << best_rotation_distance
              << ", affine adapted/plain=" << affine_distance_adapted << "/" << affine_distance_plain << "\n";
    return 0;
}
