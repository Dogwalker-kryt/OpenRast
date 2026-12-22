#pragma once

/**
 * @file
 * @brief deflate compression for writing png files, the counterpart of inflate.hpp
 */

#include <cstddef>
#include <cstdint>
#include <vector>

namespace openrast {

/**
 * @brief compresses data as a zlib stream (rfc 1950 around rfc 1951 deflate): LZ77 matches found through hash
 *        chains with one step of lazy matching, cut into blocks where that saves bits, and each block with its own
 *        Huffman code, the fixed code or stored, whichever is smallest. about as small as zlib's default level
 */
std::vector<uint8_t> zlib_compress(const uint8_t *data, size_t size);

/**
 * @brief the crc32 of png chunks and zip files (polynomial 0xedb88320), continued from crc, which starts at 0
 */
uint32_t crc32(const uint8_t *data, size_t size, uint32_t crc = 0);

} // namespace openrast
