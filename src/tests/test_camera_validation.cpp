
#include "stitch/camera_validation.hpp"

#include <cmath>
#include <iostream>
#include <set>
#include <tuple>

int main() {
    using namespace stitch;
    std::vector<PointCorrespondence> points;
    for (int y = 0; y < 10; ++y) {
        for (int x = 0; x < 12; ++x) {
            const double ax = 40.0 + x * 95.0 + (y % 2) * 3.0;
            const double ay = 30.0 + y * 65.0 + (x % 3) * 2.0;
            points.push_back({ax, ay, ax - 35.0, ay + 4.0});
        }
    }
    const auto split = splitCameraCorrespondences(points, 1200, 720, 1200, 720, 0.20, 12, 20);
    if (split.fit.size() < 20 || split.validation.size() < 12) {
        std::cerr << "Spatial validation splitting did not preserve the required minimum sizes for the training and validation sets: "
                  << split.fit.size() << "/" << split.validation.size() << "\n";
        return 1;
    }
    if (split.fit.size() + split.validation.size() != points.size()) {
        std::cerr << "Validation splitting dropped or duplicated a correspondence pair\n";
        return 2;
    }

    std::set<std::tuple<double,double,double,double>> train_set;
    for (const auto& p : split.fit) train_set.emplace(p.ax,p.ay,p.bx,p.by);
    for (const auto& p : split.validation) {
        if (train_set.count({p.ax,p.ay,p.bx,p.by}) != 0) {
            std::cerr << "A validation correspondence was incorrectly included in the training set\n";
            return 3;
        }
    }

    const auto repeat = splitCameraCorrespondences(points, 1200, 720, 1200, 720, 0.20, 12, 20);
    if (repeat.fit.size() != split.fit.size() || repeat.validation.size() != split.validation.size()) {
        std::cerr << "Validation splitting is not reproducible\n";
        return 4;
    }
    for (std::size_t i = 0; i < split.validation.size(); ++i) {
        const auto& a = split.validation[i];
        const auto& b = repeat.validation[i];
        if (a.ax != b.ax || a.ay != b.ay || a.bx != b.bx || a.by != b.by) {
            std::cerr << "Repeating the independent validation split changed the validation-point order\n";
            return 5;
        }
    }

    std::vector<PointCorrespondence> tiny(points.begin(), points.begin() + 24);
    const auto tiny_split = splitCameraCorrespondences(tiny,1200,720,1200,720,0.20,12,20);
    if (!tiny_split.validation.empty() || tiny_split.fit.size() != tiny.size()) {
        std::cerr << "The handling rule for too few correspondence pairs is incorrect\n";
        return 6;
    }

    if (!cameraLmPassesCandidateGate(true, true) ||
        cameraLmPassesCandidateGate(false, true) ||
        !cameraLmPassesCandidateGate(false, false)) {
        std::cerr << "The spherical-camera candidate acceptance criteria are inconsistent\n";
        return 7;
    }

    std::cout << "PASS: reproducible spatial validation split; training set=" << split.fit.size()
              << ", validation set=" << split.validation.size() << "\n";
    return 0;
}
