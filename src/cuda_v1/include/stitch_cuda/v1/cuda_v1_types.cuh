#pragma once

// Shared plain-old-data structures used by V1 stage kernels and host orchestration.
// Keep these layouts simple: the same structures are copied between host and device.
#include <cstdint>

namespace stitch::cuda_backend::v1_detail {

struct DeviceKeypoint {
    float x, y, response, angle, scale;
    int octave;
};

struct DeviceFeature {
    float x, y, response, angle, scale;
    int octave;
    int keypoint_id;
    int valid;
    float descriptor[128];
};

struct DeviceCandidate {
    int x, y;
    float response, offset_x, offset_y;
};

struct DeviceNearest {
    int best_index;
    float best_squared;
    int second_index;
    float second_squared;
    int ratio_pass;
};

struct DeviceMatch {
    int index_a;
    int index_b;
    float distance;
    float ratio;
    int forward_ratio_pass;
    int reverse_ratio_pass;
    int mutual_pass;
    int valid;
};

struct DevicePoint {
    double ax, ay, bx, by;
};

struct DeviceSample {
    int index[4];
    int valid;
};

struct DeviceHypothesis {
    double h[9];
    int inliers;
    double squared_error;
    int valid;
};

struct DeviceBounds {
    int min_x, min_y, max_x, max_y;
    unsigned long long valid_count;
};

} // namespace stitch::cuda_backend::v1_detail
