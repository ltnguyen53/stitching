// Resampling API: resize images while preserving aspect ratio and map pixel coordinates between scales.


#pragma once

#include "stitch/types.hpp"

namespace stitch {

// Resize while preserving aspect ratio so the larger image dimension equals the requested limit.
Image resizeToWorkingDimension(const Image& source, int working_dimension);

// Maps a working-image pixel coordinate back to the native input-image coordinate.
// Map pixel-center coordinates from resized working space back to native space.
double mapWorkingToNativeCoordinate(double working_coordinate,
                                    int native_size, int working_size);
// Maps a native input-image coordinate into the resampled working-image coordinate.
// Map pixel-center coordinates from native space into resized working space.
double mapNativeToWorkingCoordinate(double native_coordinate,
                                    int native_size, int working_size);

} // End namespace stitch
