#include "stitch/warp_blend.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <string>

using namespace stitch;

static void require(bool condition, const std::string& message) {
    if (!condition) throw std::runtime_error(message);
}

static Image makeTexturedImage(int width, int height) {
    Image image;
    image.width = width;
    image.height = height;
    image.pixels.resize(static_cast<std::size_t>(width) * height * 3);
    for (int y = 0; y < height; ++y) {
        for (int x = 0; x < width; ++x) {
            auto* pixel = image.pixel(x, y);
            pixel[0] = static_cast<std::uint8_t>((x * 3 + y) % 256);
            pixel[1] = static_cast<std::uint8_t>((x + y * 5) % 256);
            pixel[2] = static_cast<std::uint8_t>((x * 7 + y * 2) % 256);
        }
    }
    return image;
}

int main() {
    try {
        constexpr int width = 160;
        constexpr int height = 120;
        const Image image = makeTexturedImage(width, height);

        PanoramaCropDiagnostics identity_crop;
        WarpDiagnostics identity_warp;
        const Image identity = warpAndBlend(image, image, Mat3{}, &identity_crop, &identity_warp);
        require(!identity.empty(), "Identity projective warp must produce an image.");
        require(identity.width == width && identity.height == height,
                "Content-preserving crop should remove only the canvas safety margin for identity warp.");
        const std::size_t canvas_pixels = static_cast<std::size_t>(identity_warp.canvas_width) * identity_warp.canvas_height;
        require(identity_warp.valid_a.size() == canvas_pixels && identity_warp.valid_b.size() == canvas_pixels,
                "Both source validity masks must match the projective canvas.");
        require(identity_warp.overlap_mask.size() == canvas_pixels,
                "The overlap mask must match the projective canvas.");
        require(identity_warp.seam_x_by_row.size() == static_cast<std::size_t>(identity_warp.canvas_height),
                "The seam path must contain one x-coordinate per canvas row.");
        require(identity_warp.seam_valid_overlap_rows > 0,
                "The dynamic-programming seam must traverse valid overlap rows.");
        require(identity_crop.policy == "preserve_all_valid_content" &&
                identity_crop.valid_pixels_before_crop == identity_crop.valid_pixels_retained &&
                std::abs(identity_crop.valid_pixel_retention_ratio - 1.0) < 1e-12,
                "Content-preserving crop must retain all valid pixels.");

        Image left = makeTexturedImage(width, height);
        Image right = makeTexturedImage(width, height);
        for (int y = 0; y < height; ++y) {
            auto* left_edge = left.pixel(width - 1, y);
            left_edge[0] = 245; left_edge[1] = 20; left_edge[2] = 30;
            auto* right_edge = right.pixel(0, y);
            right_edge[0] = 20; right_edge[1] = 235; right_edge[2] = 35;
        }
        Mat3 translation;
        translation.v = {1, 0, -30, 0, 1, 20, 0, 0, 1};
        PanoramaCropDiagnostics translated_crop;
        const Image translated = warpAndBlend(left, right, translation, &translated_crop, nullptr);
        require(!translated.empty(), "A translated Homography must produce a panorama.");
        require(translated.width == width + 30 && translated.height == height + 20,
                "The crop dimensions must preserve the complete transformed source bounds.");
        require(translated_crop.valid_pixel_retention_ratio == 1.0,
                "The translated panorama crop must retain all valid source pixels.");

        RenderOptions ablation_options;
        ablation_options.exposure_compensation = false;
        ablation_options.dynamic_seam_finding = false;
        ablation_options.multi_band_blending = false;
        const Image ablation = warpAndBlend(left, right, translation, nullptr, nullptr, ablation_options);
        require(!ablation.empty() && ablation.width == translated.width && ablation.height == translated.height,
                "Ablation switches must preserve output geometry and create a valid panorama.");

        std::cout << "PASS: projective inverse warp, optional exposure/seam/multi-band ablations, and crop\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "TEST FAILURE: " << error.what() << '\n';
        return 1;
    }
}
