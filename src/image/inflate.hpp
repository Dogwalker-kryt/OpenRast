#pragma once

/**
 * @file
 * @brief deflate decompression for png
 */

#include <cstddef>
#include <cstdint>
#include <string>

namespace openrast {

/**
 * @brief decompresses a raw deflate stream (rfc 1951)
 * @param out gets the decompressed bytes, out_size is its capacity. a stream that decompresses to more is an error
 * @param written how many bytes were decompressed
 * @param consumed how many input bytes the stream used up, the rest is whatever follows it. can be null
 * @return false on corrupt or truncated data, the reason is in error
 */
bool inflate_raw(const uint8_t *data, size_t size, uint8_t *out, size_t out_size, size_t *written, size_t *consumed,
                 std::string *error);

/**
 * @brief decompresses a zlib stream (rfc 1950): 2 byte header, deflate data, adler32 of the result
 * @note a missing adler32 is accepted, a wrong one is an error
 */
bool zlib_decompress(const uint8_t *data, size_t size, uint8_t *out, size_t out_size, size_t *written, std::string *error);

uint32_t adler32(const uint8_t *data, size_t size);

} // namespace openrast
