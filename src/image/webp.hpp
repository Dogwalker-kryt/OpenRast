#pragma once

/**
 * @file
 * @brief the two formats inside of webp files, internal to webp_decode()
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

} // namespace openrast::webp
