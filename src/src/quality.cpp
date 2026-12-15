// Classifies the Homography validation evidence and output creation status.
#include "stitch/quality.hpp"
#include "stitch/config.hpp"

#include <algorithm>
#include <cmath>

namespace stitch {

QualityDiagnostics evaluatePanoramaQuality(
    const HomographyValidationSummary& validation,
    int input_width_a, int input_height_a,
    int input_width_b, int input_height_b,
    bool output_created) {
    QualityDiagnostics result;
    if (!output_created) {
        result.failures.emplace_back("The output panorama was not created.");
        result.status = "FAIL";
        return result;
    }

    if (validation.valid_points < Config::validation_min_holdout_matches) {
        result.warnings.emplace_back(
            "There are not enough independent held-out correspondences for a strong Homography quality assessment.");
    } else {
        result.holdout_consistency_ratio = validation.consistency_ratio;
        if (validation.consistent_points < Config::validation_min_consistent_matches) {
            result.failures.emplace_back(
                "The Homography explains too few held-out correspondences that were not used during RANSAC fitting.");
        }
        if (!std::isfinite(result.holdout_consistency_ratio)) {
            result.failures.emplace_back("The Homography validation-consistency ratio is not finite.");
        } else if (result.holdout_consistency_ratio < Config::validation_min_support_fail) {
            result.failures.emplace_back("The Homography validation-consistency ratio is below the failure threshold.");
        } else if (result.holdout_consistency_ratio < Config::validation_min_support_warn) {
            result.warnings.emplace_back("The fraction of held-out matches inconsistent with the Homography exceeds the warning threshold.");
        }

        const double dimension = static_cast<double>(std::max({
            1, input_width_a, input_height_a, input_width_b, input_height_b}));
        result.normalized_holdout_rmse = validation.rmse_px / dimension;
        result.normalized_holdout_p90 = validation.p90_px / dimension;
        if (!std::isfinite(result.normalized_holdout_rmse) ||
            !std::isfinite(result.normalized_holdout_p90)) {
            result.failures.emplace_back("Homography held-out RMSE/P90 metrics are not finite.");
        } else {
            if (result.normalized_holdout_rmse > Config::quality_holdout_rmse_fail_fraction) {
                result.failures.emplace_back("Homography held-out RMSE exceeds the configured failure threshold.");
            } else if (result.normalized_holdout_rmse > Config::quality_holdout_rmse_pass_fraction) {
                result.warnings.emplace_back("Homography held-out RMSE exceeds the preferred range.");
            }
            if (result.normalized_holdout_p90 > Config::quality_holdout_p90_fail_fraction) {
                result.failures.emplace_back("Homography held-out P90 exceeds the configured failure threshold.");
            } else if (result.normalized_holdout_p90 > Config::quality_holdout_p90_warn_fraction) {
                result.warnings.emplace_back("Homography held-out P90 indicates a heavy error tail.");
            }
        }
    }

    if (!result.failures.empty()) result.status = "FAIL";
    else if (!result.warnings.empty()) result.status = "WARNING";
    else result.status = "PASS";
    return result;
}

} // namespace stitch
