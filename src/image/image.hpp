#pragma once

/**
 * @file
 * @brief decoded images, the png, jpeg, tga, pnm and Radiance hdr decoders and a png encoder, all written from scratch
 */

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace openrast {

/**
 * @brief decoded image, rows from the top, packed ARGB like the framebuffer
 */
struct image_t {
    uint32_t width = 0;
    uint32_t height = 0;
    std::vector<uint32_t> pixels;
};

// a broken or hostile file must not make the decoders allocate gigabytes
constexpr uint32_t IMAGE_MAX_SIDE = 16384;
constexpr uint64_t IMAGE_MAX_PIXELS = uint64_t{1} << 26; // 8192 x 8192

/**
 * @brief png: every color type and bit depth, interlaced or not. 16 bit samples get rounded to 8 bits,
 *        gamma and color profiles are ignored
 */
bool png_decode(const uint8_t *data, size_t size, image_t *out, std::string *error);

/**
 * @brief tga: true color (16, 24, 32 bit), gray and color mapped, raw or run length encoded, either origin
 */
bool tga_decode(const uint8_t *data, size_t size, image_t *out, std::string *error);

/**
 * @brief netpbm gray and color, binary and ascii: P2, P3, P5, P6, any maxval
 */
bool pnm_decode(const uint8_t *data, size_t size, image_t *out, std::string *error);

/**
 * @brief huffman coded baseline, extended and progressive jpeg: gray, ycbcr, rgb, cmyk and ycck, any whole
 *        number chroma subsampling. pixels come out like libjpeg-turbo's defaults (islow idct, fancy upsampling)
 *        give them; not supported: arithmetic coding, lossless, hierarchical, 12 bit
 */
bool jpeg_decode(const uint8_t *data, size_t size, image_t *out, std::string *error);

/**
 * @brief picks the decoder from the first bytes, tga has no signature and is the fallback when name ends in .tga
 * @param name only used to recognize tga, can be null
 */
bool image_decode(const uint8_t *data, size_t size, const char *name, image_t *out, std::string *error);

/**
 * @brief reads the whole file and decodes it
 */
bool image_load(const char *path, image_t *out, std::string *error);

/**
 * @brief a picture whose colors aren't limited to what a screen can show, for environment_from_panorama() and
 *        renderer_t::render_background(): rows from the top, RGBE pixels with red, green, blue and the exponent they
 *        share from the highest byte to the lowest. a channel is byte * 2^(exponent - 136), linear light, all 0 when the
 *        exponent is 0
 */
struct hdr_image_t {
    uint32_t width = 0;
    uint32_t height = 0;
    std::vector<uint32_t> pixels;
};

/**
 * @brief Radiance .hdr (.pic): RGBE, run length encoded the new or the old way or not at all, rows from the top or
 *        from the bottom. EXPOSURE lines are ignored; not supported: XYZE colors, pictures stored in columns
 */
bool hdr_decode(const uint8_t *data, size_t size, hdr_image_t *out, std::string *error);

/**
 * @brief reads the whole file and decodes it with hdr_decode()
 */
bool hdr_load(const char *path, hdr_image_t *out, std::string *error);

enum png_alpha_t : uint8_t {
    PNG_WITHOUT_ALPHA, // RGB. the renderer keeps other things in the A of its pixels, see render_settings_t::glow
    PNG_WITH_ALPHA,    // RGBA, the colors aren't multiplied with it
};

/**
 * @brief encodes ARGB pixels, rows from the top like the framebuffer and image_t, as an 8 bit png. every row gets the png
 *        filter that suits it best, then the rows are deflate compressed
 * @param width, height from 1 to IMAGE_MAX_SIDE
 */
bool png_encode(const uint32_t *pixels, uint32_t width, uint32_t height, std::vector<uint8_t> *out, std::string *error, png_alpha_t alpha = PNG_WITHOUT_ALPHA);

/**
 * @brief png_encode() into a file, for example png_write("frame.png", fb->buffer, fb->width, fb->height, &error)
 */
bool png_write(const char *path, const uint32_t *pixels, uint32_t width, uint32_t height, std::string *error, png_alpha_t alpha = PNG_WITHOUT_ALPHA);

} // namespace openrast
