// Quality gate: converts independent geometric-validation measurements into PASS, WARNING, or FAIL.
// These statuses assess geometric consistency, not every perceptual property of the final panorama.


#include "stitch/quality.hpp"
#include "stitch/config.hpp"

#include <algorithm>
#include <cmath>


// MODULE OVERVIEW: Quality-gate module: translates geometric and panorama diagnostics into PASS/WARNING/FAIL. These thresholds are acceptance policy, not direct measures of perceptual quality.
namespace stitch {

// Classifies execution-independent geometry evidence using normalized support, RMSE and P90 thresholds.
// Convert geometry/camera/render evidence into PASS/WARNING/FAIL. This function does not
// modify the panorama and is not a perceptual image-quality estimator. It checks configured
// sample counts, normalized hold-out residuals, model consistency and output creation;
// each failed gate is recorded with a human-readable reason.
QualityDiagnostics evaluatePanoramaQuality(
    bool spherical_warp,
    const CameraFitDiagnostics& camera,
    int input_width_a, int input_height_a,
    int input_width_b, int input_height_b,
    bool output_created,
    const GeometryModelDiagnostics* model_diagnostics) {
    QualityDiagnostics q;
    const double dimension = static_cast<double>(std::max({
        1, input_width_a, input_height_a, input_width_b, input_height_b}));

    if (!output_created) {
        q.failures.emplace_back("The output panorama was not created.");
        q.status = "FAIL";
        return q;
    }

    if (model_diagnostics && model_diagnostics->selected_model != "undecided") {
        if (model_diagnostics->selected_validation_points < Config::model_selection_min_holdout_matches) {
            q.warnings.emplace_back(
                "The selected model has fewer spatial validation points before RANSAC than the recommended minimum.");
        } else {
            q.model_selection_consistency_ratio = model_diagnostics->selected_consistency_ratio;
            if (model_diagnostics->selected_consistent_points <
                Config::model_selection_min_consistent_matches) {
                q.failures.emplace_back(
                    "The selected geometric model explains too few held-out correspondences that were not used during estimation.");
            }
            if (!std::isfinite(q.model_selection_consistency_ratio)) {
                q.failures.emplace_back("The model validation-consistency ratio is not finite.");
            } else if (q.model_selection_consistency_ratio < Config::model_selection_min_support_fail) {
                q.failures.emplace_back(
                    "The model validation-consistency ratio is below the failure threshold.");
            } else if (q.model_selection_consistency_ratio < Config::model_selection_min_support_warn) {
                q.warnings.emplace_back(
                    "The fraction of held-out descriptor matches inconsistent with the geometric model exceeds the warning threshold.");
            }

            q.normalized_model_selection_rmse =
                model_diagnostics->selected_validation_rmse_px / dimension;
            q.normalized_model_selection_p90 =
                model_diagnostics->selected_validation_p90_px / dimension;
            if (!std::isfinite(q.normalized_model_selection_rmse) ||
                !std::isfinite(q.normalized_model_selection_p90)) {
                q.failures.emplace_back("Error metrics for validation points consistent with the model are not finite.");
            } else {
                if (q.normalized_model_selection_rmse > Config::quality_post_warp_holdout_fail_fraction)
                    q.failures.emplace_back("RMSE of validation points consistent with the model exceeds the configured failure threshold.");
                else if (q.normalized_model_selection_rmse > Config::quality_post_warp_holdout_pass_fraction)
                    q.warnings.emplace_back("RMSE of validation points consistent with the model exceeds the preferred range.");
                if (q.normalized_model_selection_p90 > Config::quality_post_warp_holdout_p90_fail_fraction)
                    q.failures.emplace_back("P90 of validation points consistent with the model exceeds the configured failure threshold.");
                else if (q.normalized_model_selection_p90 > Config::quality_post_warp_holdout_p90_warn_fraction)
                    q.warnings.emplace_back("P90 of validation points consistent with the model indicates a heavy error tail.");
            }
        }
    }

    if (model_diagnostics && model_diagnostics->selected_model == "global_homography") {
        if (!q.failures.empty()) q.status = "FAIL";
        else if (!q.warnings.empty()) q.status = "WARNING";
        else q.status = "PASS";
        return q;
    }

    if (!spherical_warp || camera.status != "accepted") {
        q.warnings.emplace_back(
            "The spherical-camera model was rejected; the program uses the fallback planar model. "
            "The program created an output image, but the spherical-camera geometric model did not pass validation.");
    }

    if (camera.camera_fit_holdout_points < Config::camera_min_holdout_points ||
        camera.post_warp_validation_points < Config::camera_min_holdout_points) {
        q.warnings.emplace_back(
            "There are not enough independent validation points for the spherical camera or post-warp evaluation to support a strong quality conclusion.");
    }

    if (camera.validation_points > 0) {
        if (!std::isfinite(camera.validation_rmse_px) ||
            !std::isfinite(camera.validation_p90_error_px)) {
            q.failures.emplace_back("Spherical-camera validation error metrics are not finite.");
        } else {
            q.normalized_camera_holdout_rmse = camera.validation_rmse_px / dimension;
            q.normalized_camera_holdout_p90 = camera.validation_p90_error_px / dimension;
        }
        if (q.normalized_camera_holdout_rmse > Config::quality_camera_holdout_rmse_fail_fraction) {
            q.failures.emplace_back("Spherical-camera validation RMSE exceeds the configured failure threshold.");
        } else if (q.normalized_camera_holdout_rmse > Config::quality_camera_holdout_rmse_warn_fraction) {
            q.warnings.emplace_back("Spherical-camera validation RMSE exceeds the warning threshold.");
        }
        if (q.normalized_camera_holdout_p90 > Config::quality_camera_holdout_p90_fail_fraction) {
            q.failures.emplace_back("Spherical-camera validation P90 exceeds the configured failure threshold.");
        } else if (q.normalized_camera_holdout_p90 > Config::quality_camera_holdout_p90_warn_fraction) {
            q.warnings.emplace_back("Spherical-camera validation P90 indicates a heavy error tail.");
        }
    } else {
        q.warnings.emplace_back("No independent validation errors are available for the spherical camera.");
    }

    if (camera.post_warp_validation_points > 0) {
        if (!std::isfinite(camera.post_warp_validation_rmse_px) ||
            !std::isfinite(camera.post_warp_validation_p90_error_px)) {
            q.failures.emplace_back("Post-warp validation error metrics are not finite.");
        } else {
            q.normalized_post_warp_holdout_rmse =
                camera.post_warp_validation_rmse_px / dimension;
            q.normalized_post_warp_holdout_p90 =
                camera.post_warp_validation_p90_error_px / dimension;
        }
        if (q.normalized_post_warp_holdout_rmse > Config::quality_post_warp_holdout_fail_fraction) {
            q.failures.emplace_back("Post-warp validation RMSE exceeds the configured failure threshold.");
        } else if (q.normalized_post_warp_holdout_rmse > Config::quality_post_warp_holdout_pass_fraction) {
            q.warnings.emplace_back("Post-warp validation RMSE exceeds the preferred range.");
        }
        if (q.normalized_post_warp_holdout_p90 > Config::quality_post_warp_holdout_p90_fail_fraction) {
            q.failures.emplace_back("Post-warp validation P90 exceeds the configured failure threshold.");
        } else if (q.normalized_post_warp_holdout_p90 > Config::quality_post_warp_holdout_p90_warn_fraction) {
            q.warnings.emplace_back("Post-warp validation P90 indicates that local misalignment may remain in some image regions.");
        }
    } else {
        q.warnings.emplace_back("No independent validation errors are available after image warping.");
    }

    if (camera.lm_termination_reason == "max_iterations") {
        q.failures.emplace_back("The spherical-camera Levenberg–Marquardt optimization reached its iteration limit without satisfying the convergence criterion.");
    } else if (!camera.lm_converged && camera.lm_termination_reason != "not_run" &&
               camera.lm_termination_reason != "not_available") {
        q.warnings.emplace_back("The spherical-camera Levenberg–Marquardt optimization stopped without confirmed convergence: " +
                                camera.lm_termination_reason + ".");
    } else if (camera.status == "accepted" && !camera.lm_converged) {
        q.warnings.emplace_back("The spherical-camera candidate was accepted, but Levenberg–Marquardt convergence was not recorded.");
    }

    if (camera.focal_at_search_bound) {
        q.warnings.emplace_back(
            "The estimated focal length reached the search boundary; the optimum may lie outside the configured range.");
    }

    if (camera.parallax_risk_samples >= 12 && camera.seam_risk_mean > 0.20) {
        q.warnings.emplace_back(
            "The seam crosses a region with high spherical-camera correspondence residuals; "
            "local double edges may remain even after adjusting the seam according to parallax risk.");
    }

    if (camera.validation_points > 0 && camera.validation_objective_ratio > 1.50) {
        q.warnings.emplace_back("The spherical-camera objective value on the validation set is substantially higher than on the model-fitting set.");
    }

    if (!q.failures.empty()) q.status = "FAIL";
    else if (!q.warnings.empty()) q.status = "WARNING";
    else q.status = "PASS";
    return q;
}

} // End namespace stitch
