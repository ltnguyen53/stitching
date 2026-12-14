// Panorama API: apply selected B-to-A geometry, warp both images, blend their overlap, and crop.


#pragma once
#include "stitch/types.hpp"

namespace stitch {

// Constructs a panorama from reference image A and moving image B.
// b_to_a maps B coordinates into A coordinates. Correspondences provide camera-fitting and
// validation evidence; model_validation_correspondences must not have fitted b_to_a. The
// renderer may choose a validated spherical model instead of the supplied planar transform.
// Diagnostic pointers are optional output-only parameters. The returned image is cropped
// to valid content; working_dimension controls scale-aware rendering policy.
// Optional diagnostic pointers are output-only; the returned Image is the cropped blended panorama.
// Render and blend A with B using H(B→A). Optional pointers receive diagnostics only;
// the returned image is the final cropped panorama. working_dimension controls scale-aware rendering.
Image warpAndBlend(const Image& image_a,
                   const Image& image_b,
                   const Mat3& b_to_a,
                   const std::vector<PointCorrespondence>& inlier_correspondences = {},
                   bool* used_spherical_warp = nullptr,
                   double* estimated_focal_px = nullptr,
                   double* camera_fit_rmse_px = nullptr,
                   CameraFitDiagnostics* camera_diagnostics = nullptr,
                   const std::vector<PointCorrespondence>& model_validation_correspondences = {},
                   GeometryModelDiagnostics* model_diagnostics = nullptr,
                   int working_dimension = 1920,
                   PanoramaCropDiagnostics* crop_diagnostics = nullptr,
                   WarpDiagnostics* warp_diagnostics = nullptr);

} // End namespace stitch
