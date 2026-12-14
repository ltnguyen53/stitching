// JPEG I/O API. Images crossing this boundary use packed, three-channel RGB storage.


#pragma once
#include "stitch/types.hpp"
#include <string>

namespace stitch {

// Loads a JPEG file and returns packed RGB pixels; throws when decoding fails.
// Decode a JPEG file into the project RGB Image representation; throws on invalid input.
Image loadJpeg(const std::string& path);
// Encodes an RGB image as JPEG at the requested quality; throws on invalid input or I/O failure.
// Encode an RGB Image as JPEG using the requested quality (1–100).
void saveJpeg(const Image& image, const std::string& path, int quality = 95);

} // End namespace stitch
