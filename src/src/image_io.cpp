// JPEG I/O boundary. The rest of the pipeline uses an in-memory RGB Image and does not know
// about libjpeg structs, scanlines, error callbacks, or file compression settings.

#include "stitch/image_io.hpp"

#include <cstdio>
#include <cstdlib>
#include <jpeglib.h>
#include <setjmp.h>
#include <stdexcept>


// MODULE OVERVIEW: JPEG boundary module: converts between the project Image type and libjpeg scanlines. The rest of the pipeline does not depend directly on libjpeg data structures.
namespace stitch {

namespace {
struct JpegErrorManager {
    jpeg_error_mgr pub;
    jmp_buf jump_buffer;
    char message[JMSG_LENGTH_MAX]{};
};

// Adapts libjpeg fatal errors to the local setjmp recovery path so C++ can report a useful exception.
void jpegErrorExit(j_common_ptr cinfo) {
    auto* err = reinterpret_cast<JpegErrorManager*>(cinfo->err);
    (*cinfo->err->format_message)(cinfo, err->message);
    longjmp(err->jump_buffer, 1);
}
} // End anonymous namespace

// Decodes a JPEG into the project RGB buffer and converts libjpeg failures into C++ exceptions.
Image loadJpeg(const std::string& path) {
    FILE* file = std::fopen(path.c_str(), "rb");
    if (!file) throw std::runtime_error("Unable to open input image: " + path);

    jpeg_decompress_struct decoder{};
    JpegErrorManager error{};
    decoder.err = jpeg_std_error(&error.pub);
    error.pub.error_exit = jpegErrorExit;

    volatile bool decoder_created = false;
    unsigned char* volatile raw_pixels = nullptr;
    if (setjmp(error.jump_buffer)) {
        if (raw_pixels) std::free(const_cast<unsigned char*>(raw_pixels));
        if (decoder_created) jpeg_destroy_decompress(&decoder);
        std::fclose(file);
        throw std::runtime_error("JPEG decoding error at " + path + ": " + error.message);
    }

    jpeg_create_decompress(&decoder);
    decoder_created = true;
    jpeg_stdio_src(&decoder, file);
    jpeg_read_header(&decoder, TRUE);
    decoder.out_color_space = JCS_RGB;
    jpeg_start_decompress(&decoder);

    const int width = static_cast<int>(decoder.output_width);
    const int height = static_cast<int>(decoder.output_height);
    const std::size_t byte_count = static_cast<std::size_t>(width) * height * 3;
    raw_pixels = static_cast<unsigned char*>(std::malloc(byte_count));
    if (!raw_pixels) {
        jpeg_destroy_decompress(&decoder);
        std::fclose(file);
        throw std::bad_alloc();
    }

    while (decoder.output_scanline < decoder.output_height) {
        JSAMPROW row = const_cast<unsigned char*>(raw_pixels) +
            static_cast<std::size_t>(decoder.output_scanline) * width * 3;
        jpeg_read_scanlines(&decoder, &row, 1);
    }

    jpeg_finish_decompress(&decoder);
    jpeg_destroy_decompress(&decoder);
    decoder_created = false;
    std::fclose(file);

    Image image;
    image.width = width;
    image.height = height;
    image.pixels.assign(raw_pixels, raw_pixels + byte_count);
    std::free(const_cast<unsigned char*>(raw_pixels));
    return image;
}

// Encodes the in-memory RGB buffer; output quality controls JPEG compression, not stitching quality.
void saveJpeg(const Image& image, const std::string& path, int quality) {
    if (image.empty()) throw std::runtime_error("Cannot save an empty image.");
    if (quality < 1 || quality > 100) throw std::runtime_error("JPEG quality must be in the range [1, 100].");

    FILE* file = std::fopen(path.c_str(), "wb");
    if (!file) throw std::runtime_error("Unable to create output image: " + path);

    jpeg_compress_struct encoder{};
    JpegErrorManager error{};
    encoder.err = jpeg_std_error(&error.pub);
    error.pub.error_exit = jpegErrorExit;
    volatile bool encoder_created = false;

    if (setjmp(error.jump_buffer)) {
        if (encoder_created) jpeg_destroy_compress(&encoder);
        std::fclose(file);
        throw std::runtime_error("JPEG encoding error at " + path + ": " + error.message);
    }

    jpeg_create_compress(&encoder);
    encoder_created = true;
    jpeg_stdio_dest(&encoder, file);
    encoder.image_width = static_cast<JDIMENSION>(image.width);
    encoder.image_height = static_cast<JDIMENSION>(image.height);
    encoder.input_components = 3;
    encoder.in_color_space = JCS_RGB;
    jpeg_set_defaults(&encoder);
    jpeg_set_quality(&encoder, quality, TRUE);
    jpeg_start_compress(&encoder, TRUE);

    while (encoder.next_scanline < encoder.image_height) {
        JSAMPROW row = const_cast<JSAMPLE*>(image.pixels.data() +
            static_cast<std::size_t>(encoder.next_scanline) * image.width * 3);
        jpeg_write_scanlines(&encoder, &row, 1);
    }

    jpeg_finish_compress(&encoder);
    jpeg_destroy_compress(&encoder);
    encoder_created = false;
    std::fclose(file);
}

} // End namespace stitch
