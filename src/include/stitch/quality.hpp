// Quality API: classify geometric validation results independently of execution success.


#pragma once

#include "stitch/types.hpp"

namespace stitch {

// Applies project-specific geometric validation gates to the selected model and camera diagnostics.
// This deterministic engineering gate is not a subjective visual-quality score. output_created
// must reflect whether rendering actually produced an image.
// A PASS is not a perceptual guarantee for seam visibility, ghosting, or exposure consistency.
// Apply documented geometric and rendering gates; this is not a perceptual user study.
QualityDiagnostics evaluatePanoramaQuality(
    bool spherical_warp,
    const CameraFitDiagnostics& camera,
    int input_width_a, int input_height_a,
    int input_width_b, int input_height_b,
    bool output_created,
    const GeometryModelDiagnostics* model_diagnostics = nullptr);

} // End namespace stitch
