// Plain data structures passed between V1 kernels.
// Keep these types trivially copyable: they contain no std::vector, std::string,
// owning pointers, or CPU-only objects. Host-side ownership belongs in the
// cuda_common DeviceBuffer/DeviceImage wrappers.
#pragma once

#include <cstdint>
#include <type_traits>

namespace stitch_cuda::v1 {

struct DeviceKeypoint {
    float x;
    float y;
    float response;
    float angle;
    float scale;
    int octave;
    int keypoint_id;
};

struct DeviceFeature {
    DeviceKeypoint keypoint;
    float descriptor[128];
};

struct DeviceMatch {
    int index_a;
    int index_b;
    float squared_distance;
    float ratio;
};


// Result of scanning one query feature against all scale-compatible candidates.
// The second candidate is tracked by physical-keypoint identity, not merely by
// feature-array index, matching V0 when multiple orientation variants exist.
struct DeviceNearestTwo {
    int best_index;
    long long best_identity;
    float best_squared;
    long long second_identity;
    float second_squared;
};

// Double-precision point records used by the small geometric estimation stage.
struct DevicePoint2 {
    double x;
    double y;
};

// One deterministic four-correspondence RANSAC sample prepared by the CPU.
// Invalid spatial-support samples are still represented so iteration numbering
// and the mt19937 sequence remain identical to the sequential V0 loop.
struct DeviceRansacSample {
    int indices[4];
    int pool_size;
    int iteration;
    int valid;
};

// One hypothesis result. The matching inlier bitset is stored in a separate
// batch buffer, with ceil(correspondence_count / 32) words per hypothesis.
struct DeviceHypothesisResult {
    double homography[9];
    double squared_error;
    int inlier_count;
    int valid;
};

struct DeviceHomography {
    double values[9];
};

struct DeviceStageTiming {
    float preprocessing_ms;
    float harris_ms;
    float description_ms;
    float matching_ms;
    float homography_ms;
    float warp_blend_ms;
};

static_assert(std::is_trivially_copyable<DeviceKeypoint>::value,
              "DeviceKeypoint must remain trivially copyable.");
static_assert(std::is_trivially_copyable<DeviceFeature>::value,
              "DeviceFeature must remain trivially copyable.");
static_assert(std::is_trivially_copyable<DeviceMatch>::value,
              "DeviceMatch must remain trivially copyable.");
static_assert(std::is_trivially_copyable<DeviceNearestTwo>::value,
              "DeviceNearestTwo must remain trivially copyable.");
static_assert(std::is_trivially_copyable<DevicePoint2>::value,
              "DevicePoint2 must remain trivially copyable.");
static_assert(std::is_trivially_copyable<DeviceRansacSample>::value,
              "DeviceRansacSample must remain trivially copyable.");
static_assert(std::is_trivially_copyable<DeviceHypothesisResult>::value,
              "DeviceHypothesisResult must remain trivially copyable.");
static_assert(std::is_trivially_copyable<DeviceHomography>::value,
              "DeviceHomography must remain trivially copyable.");
static_assert(std::is_trivially_copyable<DeviceStageTiming>::value,
              "DeviceStageTiming must remain trivially copyable.");

} // namespace stitch_cuda::v1
