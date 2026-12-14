// Local-warp API: fit a smooth displacement field and accept it only when validation improves.


#pragma once

#include <cstddef>
#include <string>
#include <vector>

namespace stitch {

// A validated correspondence residual used as a local displacement observation.
struct LocalWarpSample {
    double x = 0.0;   // Coordinates on the spherical-camera canvas for an observation from image B.
    double y = 0.0;
    double dx = 0.0;  // Local displacement required to move the point to its corresponding position in image A.
    double dy = 0.0;
};

// Smooth 2-D displacement grid applied after global projection; empty() checks usability.
struct LocalWarpField {
    int canvas_width = 0;
    int canvas_height = 0;
    int columns = 0;
    int rows = 0;
    double spacing = 1.0;
    std::vector<float> dx;
    std::vector<float> dy;
    double max_displacement_px = 0.0;
    double max_gradient = 0.0;
    double validation_rmse_before_px = 0.0;
    double validation_rmse_after_px = 0.0;
    double validation_median_before_px = 0.0;
    double validation_median_after_px = 0.0;
    double validation_p90_before_px = 0.0;
    double validation_p90_after_px = 0.0;
    double required_minimum_gain_px = 0.0;
    bool accepted = false;
    std::string rejection_reason;

    // Reports whether the displacement grid has enough cells and samples to be evaluated.
bool empty() const { return columns <= 1 || rows <= 1 || dx.empty() || dy.empty(); }
};

// Fitting outcome plus validation diagnostics; a rejected field must not be applied.
struct LocalWarpFitResult {
    LocalWarpField field;
    std::size_t train_samples = 0;
    std::size_t validation_samples = 0;
};

// Fits a smooth displacement grid on training samples and accepts it only if held-out error improves.
// Fit and validate a smooth local warp; only returns an accepted field when hold-out checks pass.
LocalWarpFitResult fitValidatedLocalWarp(
    int canvas_width, int canvas_height,
    const std::vector<LocalWarpSample>& training,
    const std::vector<LocalWarpSample>& validation,
    double max_input_dimension,
    double working_dimension = 1920.0);

// Bilinearly samples the accepted displacement field at a panorama-canvas coordinate.
// Bilinearly sample the displacement field at a source-image coordinate.
void sampleLocalWarp(const LocalWarpField& field, double x, double y,
                     double& dx, double& dy);

} // End namespace stitch
