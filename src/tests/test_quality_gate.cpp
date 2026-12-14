
#include "stitch/quality.hpp"

#include <cmath>
#include <cstdlib>
#include <limits>
#include <iostream>
#include <string>

namespace {
void require(bool condition, const char* message) {
    if (!condition) {
        std::cerr << "TEST FAILURE: " << message << '\n';
        std::exit(1);
    }
}

stitch::CameraFitDiagnostics goodCamera() {
    stitch::CameraFitDiagnostics c;
    c.status = "accepted";
    c.camera_fit_holdout_points = 30;
    c.post_warp_validation_points = 30;
    c.validation_points = 30;
    c.validation_rmse_px = 4.0;
    c.validation_p90_error_px = 8.0;
    c.post_warp_validation_rmse_px = 3.0;
    c.post_warp_validation_p90_error_px = 7.0;
    c.lm_converged = true;
    c.lm_termination_reason = "relative_objective_tolerance";
    c.focal_at_search_bound = false;
    c.validation_objective_ratio = 1.05;
    return c;
}
}

int main() {
    using namespace stitch;

    auto c = goodCamera();
    auto q = evaluatePanoramaQuality(true, c, 3840, 2160, 3840, 2160, true);
    require(q.status == "PASS", "A valid independent validation set must pass.");

    c = goodCamera();
    c.post_warp_validation_rmse_px = 9.0; // 0.234% of 3840: warning band
    q = evaluatePanoramaQuality(true, c, 3840, 2160, 3840, 2160, true);
    require(q.status == "WARNING", "A moderate increase in post-warp error must produce a warning.");

    c = goodCamera();
    c.post_warp_validation_rmse_px = 16.0; // 0.417% of 3840: fail band
    q = evaluatePanoramaQuality(true, c, 3840, 2160, 3840, 2160, true);
    require(q.status == "FAIL", "A large post-warp error must fail.");

    c = goodCamera();
    c.lm_converged = false;
    c.lm_termination_reason = "max_iterations";
    q = evaluatePanoramaQuality(true, c, 3840, 2160, 3840, 2160, true);
    require(q.status == "FAIL", "Levenberg–Marquardt termination at the iteration limit must fail the quality check.");

    c = goodCamera();
    c.focal_at_search_bound = true;
    q = evaluatePanoramaQuality(true, c, 3840, 2160, 3840, 2160, true);
    require(q.status == "WARNING", "A focal length at the search boundary must produce a warning.");

    c = goodCamera();
    q = evaluatePanoramaQuality(true, c, 3840, 2160, 3840, 2160, false);
    require(q.status == "FAIL", "A missing panorama output must fail.");

    c = goodCamera();
    c.validation_rmse_px = 40.0; // above 0.8% of 3840
    q = evaluatePanoramaQuality(true, c, 3840, 2160, 3840, 2160, true);
    require(q.status == "FAIL", "Spherical-camera validation RMSE above the failure threshold must be marked FAIL.");

    c = goodCamera();
    c.status = "rejected";
    q = evaluatePanoramaQuality(false, c, 3840, 2160, 3840, 2160, true);
    require(q.status == "WARNING", "Fallback to the planar model must be recorded as a warning.");

    c = goodCamera();
    c.validation_points = 0;
    c.camera_fit_holdout_points = 0;
    c.post_warp_validation_points = 0;
    q = evaluatePanoramaQuality(true, c, 3840, 2160, 3840, 2160, true);
    require(q.status == "WARNING", "A missing independent validation set must not be treated as PASS.");

    c = goodCamera();
    c.post_warp_validation_p90_error_px = 40.0; // > 0.8% of 3840
    q = evaluatePanoramaQuality(true, c, 3840, 2160, 3840, 2160, true);
    require(q.status == "FAIL", "Post-warp validation P90 above the failure threshold must be marked FAIL.");

    c = goodCamera();
    c.validation_rmse_px = std::numeric_limits<double>::quiet_NaN();
    q = evaluatePanoramaQuality(true, c, 3840, 2160, 3840, 2160, true);
    require(q.status == "FAIL", "Non-finite camera residuals must fail the quality check.");

    GeometryModelDiagnostics model;
    model.selected_model = "global_homography";
    model.selected_validation_points = 24;
    model.selected_consistent_points = 24;
    model.selected_consistency_ratio = 1.0;
    model.selected_validation_rmse_px = 4.0;
    model.selected_validation_p90_px = 8.0;
    q = evaluatePanoramaQuality(false, goodCamera(), 3840, 2160, 3840, 2160, true, &model);
    require(q.status == "PASS", "A validated planar model must pass without requiring spherical-camera Levenberg–Marquardt optimization.");

    model.selected_validation_rmse_px = 16.0;
    q = evaluatePanoramaQuality(false, goodCamera(), 3840, 2160, 3840, 2160, true, &model);
    require(q.status == "FAIL", "Planar-model validation error above the threshold must fail.");

    model.selected_validation_points = 6;
    model.selected_validation_rmse_px = 1.0;
    q = evaluatePanoramaQuality(false, goodCamera(), 3840, 2160, 3840, 2160, true, &model);
    require(q.status == "WARNING", "An undersized planar-model validation set must not be treated as PASS.");

    std::cout << "All quality-gate tests passed.\n";
    return 0;
}
