#pragma once

/**
 * @file
 * @brief huffman codes for what gets written, internal to the encoders of png and webp
 */

#include <cstdint>
#include <vector>

namespace openrast {

/**
 * @brief the lengths of a Huffman code for the frequencies, none longer than max_bits; symbols that don't occur get 0
 * @note at least two symbols get a code, the way zlib does it: a single symbol would have an incomplete code, which
 *       not every decoder accepts
 */
void huffman_lengths(const uint32_t *frequencies, int count, int max_bits, uint8_t *lengths);

/**
 * @brief the canonical codes for the lengths (rfc 1951 3.2.2), bit reversed because they are sent from the top bit while
 *        everything else goes out from the bottom bit
 */
void canonical_codes(const uint8_t *lengths, int count, uint16_t *codes);

/**
 * @brief puts bits into bytes, from the lowest to the highest
 */
struct bit_writer_t {
    std::vector<uint8_t> *out;
    uint64_t bits = 0;
    int count = 0;

    void put(const uint32_t value, const int n) {
        bits |= static_cast<uint64_t>(value) << count;
        count += n;
        while (count >= 8) {
            out->push_back(static_cast<uint8_t>(bits));
            bits >>= 8;
            count -= 8;
        }
    }

    void align() {
        if (count > 0) out->push_back(static_cast<uint8_t>(bits));
        bits = 0;
        count = 0;
    }
};

} // namespace openrast
