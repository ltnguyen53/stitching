// Public, CUDA-header-free interface used by the command-line version dispatcher.
// Keeping this header independent of cuda_runtime.h lets the CPU-only build use
// the same executable and report clearly when CUDA was not enabled at configure time.
#pragma once

#include <cstddef>
#include <string>

#include "stitch/types.hpp"

namespace stitch {

struct CudaRuntimeInfo {
    bool backend_compiled = false;
    bool runtime_available = false;
    int device_count = 0;
    int device_ordinal = -1;
    std::string device_name;
    int compute_capability_major = 0;
    int compute_capability_minor = 0;
    int runtime_version = 0;
    int driver_version = 0;
    std::size_t total_memory_bytes = 0;
    std::size_t free_memory_bytes = 0;
    std::string error_message;
};

struct CudaFoundationStatus {
    CudaRuntimeInfo runtime;
    // This flag means that the CUDA runtime and a CUDA device can be initialized.
    // End-to-end execution is performed by runCudaV1Pipeline() after this check.
    bool foundation_ready = false;
    std::string message;
};

// Query the CUDA runtime/device. The CPU-only implementation reports that the
// CUDA backend was not compiled; the CUDA implementation performs real queries.
CudaRuntimeInfo queryCudaRuntimeInfo();

// CUDA runtime/device initialization used before the full V1 pipeline call.
CudaFoundationStatus initializeCudaV1Foundation();

// Execute the complete six-stage CUDA panorama pipeline. Resize remains on
// the CPU as in the agreed V1 split; Stage 1 receives the resulting working
// RGB images, while Stage 6 receives the original native-resolution images.
// `dump_directory` is optional; when non-empty, supported intermediate arrays,
// metadata and Stage-6 diagnostic images are written for V0/V1 comparison.
// `use_tiled_nms` selects the V2 NMS kernel; `compact_stage2_candidates`
// selects the V3 survivor compaction path and requires tiled NMS.
PipelineResult runCudaV1Pipeline(
    const Image& image_a,
    const Image& image_b,
    int working_dimension = 1920,
    int holdout_offset = 0,
    const RenderOptions& render_options = RenderOptions{},
    const std::string& dump_directory = {},
    bool use_tiled_nms = false,
    bool compact_stage2_candidates = false);

} // namespace stitch
