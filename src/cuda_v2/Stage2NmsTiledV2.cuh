// ============================================================================
// CUDA V2/V3 - STAGE 2: SHARED-MEMORY TILED NMS
// ============================================================================
// V2 stores one fixed-position record per pixel. V3 uses the same tiled NMS
// but atomically compacts surviving candidates for a smaller host transfer.
//
// This fragment is included by cuda_v1/src/Stage2V1.cu inside its anonymous
// namespace and reuses HarrisCandidateRecord, refineHarrisPeakDevice(),
// kBlockWidth and kBlockHeight. Do not include it anywhere else.
//
// V1: every neighbour visited by the 9x9 NMS scan, and every sample used by the
//     subpixel refinement, is a global-memory load. Neighbouring threads load
//     the same response values repeatedly.
// V2/V3: one 16x16 block cooperatively loads a (16+2R)x(16+2R) = 24x24 tile
//        once (R = NMS radius = 4). NMS and refinement read shared memory.
//        A block with no pixel above the threshold skips the tile load.
//
// V2 output matches V1's fixed-position records. V3 emits the same survivor
// values with their pixel indices; host-side selection restores deterministic
// ordering using the existing response/y/x tie-break.
// ============================================================================

constexpr int kNmsRadius = stitch::Config::nms_radius;
constexpr int kNmsTileWidth = kBlockWidth + 2 * kNmsRadius;
constexpr int kNmsTileHeight = kBlockHeight + 2 * kNmsRadius;
constexpr int kNmsTileCells = kNmsTileWidth * kNmsTileHeight;

template <bool CompactOutput>
__global__ void nmsSubpixelTiledKernel(
    const float* __restrict__ response,
    const float* __restrict__ max_response,
    HarrisCandidateRecord* __restrict__ candidates,
    CompactedHarrisCandidate* __restrict__ compact_candidates,
    unsigned int* __restrict__ compact_count,
    int width,
    int height,
    int border,
    float relative_threshold) {
    __shared__ float tile[kNmsTileHeight][kNmsTileWidth];

    const int local_x = threadIdx.x;
    const int local_y = threadIdx.y;
    const int x = blockIdx.x * blockDim.x + local_x;
    const int y = blockIdx.y * blockDim.y + local_y;

    // Threads outside the image must NOT return here: every thread of the block
    // has to reach the barriers below and helps to load the tile.
    const bool inside = x < width && y < height;
    const std::size_t index = static_cast<std::size_t>(y) * width + x;

    // Phase 1: initialize the fixed record for V2 and test the threshold.
    const float image_maximum = *max_response;
    const float threshold = image_maximum * relative_threshold;
    bool active = false;
    if (inside) {
        if constexpr (!CompactOutput) {
            HarrisCandidateRecord& candidate = candidates[index];
            candidate.normalized_response = 0.0f;
            candidate.offset_x = 0.0f;
            candidate.offset_y = 0.0f;
            candidate.valid = 0;
        }

        if (image_maximum > 0.0f && x >= border && y >= border &&
            x < width - border && y < height - border) {
            active = !(response[index] < threshold);
        }
    }

    // Block-wide OR (also a barrier): skip blocks that cannot produce a peak.
    if (!__syncthreads_or(active)) {
        return;
    }

    // Phase 2: cooperative load of the tile and its halo.
    const int origin_x = static_cast<int>(blockIdx.x * blockDim.x) - kNmsRadius;
    const int origin_y = static_cast<int>(blockIdx.y * blockDim.y) - kNmsRadius;
    const int threads_per_block = blockDim.x * blockDim.y;
    for (int cell = local_y * blockDim.x + local_x; cell < kNmsTileCells;
         cell += threads_per_block) {
        const int tile_x = cell % kNmsTileWidth;
        const int tile_y = cell / kNmsTileWidth;
        const int gx = origin_x + tile_x;
        const int gy = origin_y + tile_y;
        // Out-of-image cells are never read by an active pixel (border >= R);
        // they are zeroed only to keep the tile fully initialized.
        tile[tile_y][tile_x] =
            (gx >= 0 && gy >= 0 && gx < width && gy < height)
                ? response[static_cast<std::size_t>(gy) * width + gx]
                : 0.0f;
    }
    __syncthreads();

    if (!active) {
        return;
    }

    // Phase 3: 9x9 NMS with V1's tie-break, reading shared memory only.
    const int center_x = local_x + kNmsRadius;
    const int center_y = local_y + kNmsRadius;
    const float score = tile[center_y][center_x];
    for (int dy = -kNmsRadius; dy <= kNmsRadius; ++dy) {
        for (int dx = -kNmsRadius; dx <= kNmsRadius; ++dx) {
            if (dx == 0 && dy == 0) {
                continue;
            }
            const float other = tile[center_y + dy][center_x + dx];
            if (other > score ||
                (other == score && (dy < 0 || (dy == 0 && dx < 0)))) {
                return;
            }
        }
    }

    // The refinement needs a 3x3 neighbourhood, which lies inside the tile.
    float subpixel_x = 0.0f;
    float subpixel_y = 0.0f;
    refineHarrisPeakDevice(&tile[0][0], kNmsTileWidth, kNmsTileHeight,
                           center_x, center_y, subpixel_x, subpixel_y);

    if constexpr (CompactOutput) {
        const unsigned int output_index = atomicAdd(compact_count, 1u);
        compact_candidates[output_index] = {
            static_cast<unsigned int>(index),
            score / image_maximum,
            subpixel_x,
            subpixel_y};
    } else {
        HarrisCandidateRecord& candidate = candidates[index];
        candidate.normalized_response = score / image_maximum;
        candidate.offset_x = subpixel_x;
        candidate.offset_y = subpixel_y;
        candidate.valid = 1;
    }
}
