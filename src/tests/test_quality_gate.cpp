#include "stitch/quality.hpp"

#include <cmath>
#include <iostream>
#include <stdexcept>
#include <string>

using namespace stitch;

static void require(bool condition, const std::string& message) {
    if (!condition) throw std::runtime_error(message);
}

int main() {
    try {
        HomographyValidationSummary validation;
        validation.input_points = 30;
        validation.valid_points = 30;
        validation.consistent_points = 30;
        validation.consistency_ratio = 1.0;
        validation.rmse_px = 2.0;
        validation.p90_px = 4.0;
        auto good = evaluatePanoramaQuality(validation, 3840, 2160, 3840, 2160, true);
        require(good.status == "PASS", "A well-supported Homography and valid panorama should pass.");

        validation.rmse_px = 10.0;
        auto warning = evaluatePanoramaQuality(validation, 3840, 2160, 3840, 2160, true);
        require(warning.status == "WARNING", "Moderate normalized RMSE should produce a warning.");

        validation.rmse_px = 20.0;
        auto failed_error = evaluatePanoramaQuality(validation, 3840, 2160, 3840, 2160, true);
        require(failed_error.status == "FAIL", "Excessive normalized RMSE should fail quality evaluation.");

        validation.rmse_px = 2.0;
        validation.consistent_points = 5;
        validation.consistency_ratio = 0.16;
        auto failed_support = evaluatePanoramaQuality(validation, 3840, 2160, 3840, 2160, true);
        require(failed_support.status == "FAIL", "Insufficient held-out support should fail quality evaluation.");

        validation.valid_points = 5;
        validation.consistent_points = 0;
        validation.consistency_ratio = 0.0;
        auto insufficient = evaluatePanoramaQuality(validation, 3840, 2160, 3840, 2160, true);
        require(insufficient.status == "WARNING", "A small hold-out set should be reported as insufficient evidence.");

        auto missing_output = evaluatePanoramaQuality(validation, 3840, 2160, 3840, 2160, false);
        require(missing_output.status == "FAIL", "A missing panorama must always fail.");

        validation.valid_points = 20;
        validation.consistent_points = 20;
        validation.consistency_ratio = 1.0;
        validation.rmse_px = std::numeric_limits<double>::quiet_NaN();
        auto non_finite = evaluatePanoramaQuality(validation, 3840, 2160, 3840, 2160, true);
        require(non_finite.status == "FAIL", "Non-finite validation metrics must fail.");

        std::cout << "PASS: Homography validation quality gate\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "TEST FAILURE: " << error.what() << '\n';
        return 1;
    }
}
