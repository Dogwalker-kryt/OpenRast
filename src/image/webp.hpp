#pragma once

/**
 * @file
 * @brief the two formats inside of webp files, internal to webp_decode() and webp_encode()
 */

#include "image.hpp"

namespace openrast::webp {

/**
 * @brief a VP8 chunk: brightness for every pixel and colors for every 2 x 2 of them, both as cosines. alpha comes out as 255
 */
bool lossy_decode(const uint8_t *data, size_t size, image_t *out, std::string *error);

/**
 * @brief a VP8L chunk: the pixels as they were
 */
bool lossless_decode(const uint8_t *data, size_t size, image_t *out, std::string *error);

/**
 * @brief an ALPH chunk, the alpha for a lossy picture
 */
bool alpha_decode(const uint8_t *data, size_t size, image_t *image, std::string *error);

/**
 * @brief width and height of a VP8 or VP8L chunk
 * @return false when it doesn't begin like one
 */
bool lossy_size(const uint8_t *data, size_t size, uint32_t *width, uint32_t *height);
bool lossless_size(const uint8_t *data, size_t size, uint32_t *width, uint32_t *height);

/**
 * @brief writes a VP8 chunk
 * @param stride from one row to the next, in pixels
 * @param alpha whether the pixels have any. it isn't written, but where nothing can be seen the colors don't matter
 * @param level how big the steps are, 0 to 127
 * @param most_about_guesses bytes for the first part of the chunk, the format has 19 bits for its size. tests want to see what
 *        happens when there would be more
 */
void lossy_encode(const uint32_t *pixels, size_t stride, uint32_t width, uint32_t height, bool alpha, int level, std::vector<uint8_t> *out,
                  size_t most_about_guesses = (size_t{1} << 19) - 1);

/**
 * @brief writes an ALPH chunk: only the alpha of the pixels
 * @param most how much it may be off, at most 15. 0 and 255 stay what they are, and no other alpha becomes one of them
 */
void alpha_encode(const uint32_t *pixels, size_t stride, uint32_t width, uint32_t height, int most, std::vector<uint8_t> *out);

/**
 * @brief writes a VP8L chunk: the pixels as they are
 * @param alpha whether they have any, otherwise all are visible
 */
void lossless_encode(const uint32_t *pixels, size_t stride, uint32_t width, uint32_t height, bool alpha, std::vector<uint8_t> *out);

} // namespace openrast::webp
