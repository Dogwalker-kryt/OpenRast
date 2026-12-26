#pragma once

/**
 * @file
 * @brief gathers the lanes that count out of many vectors, until there are 8 of them
 */

#include <immintrin.h>
#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include "../always_inline.h"

namespace openrast::simd {

/**
 * @brief for every mask of 8 lanes the numbers of those that are set, one per byte, then the first of them again and again
 */
constexpr std::array<uint64_t, 256> make_set_lanes() {
    std::array<uint64_t, 256> all{};
    for (uint32_t mask = 1; mask < 256; ++mask) {
        uint32_t first = 0;
        while (!(mask >> first & 1)) ++first;
        uint32_t found = 0;
        for (uint32_t lane = first; lane < 8; ++lane) {
            if (mask >> lane & 1) all[mask] |= uint64_t{lane} << 8 * found++;
        }
        for (; found < 8; ++found) all[mask] |= uint64_t{first} << 8 * found;
    }
    return all;
}
inline constexpr std::array<uint64_t, 256> SET_LANES = make_set_lanes();

/**
 * @brief lanes of COUNT numbers each, in the order they came
 */
template <size_t COUNT>
struct lane_collector_t {
    __m256 lanes[COUNT] = {};
    __m256 rest[COUNT]; // those that came after the 8th
    int count = 0;      // how many there are, the other lanes repeat some that are

    /**
     * @brief adds the lanes of v that are set in mask
     * @param mask can't be 0
     * @note only when count is below 8, see next()
     */
    __always_inline void add(const __m256 *v, const uint32_t mask) {
        // the first one goes to lane count, and after lane 7 they go on with lane 0
        const uint64_t set = SET_LANES[mask];
        const int bits = count * 8;
        const uint64_t turned = bits == 0 ? set : set << bits | set >> (64 - bits);
        const __m256i from = _mm256_cvtepu8_epi32(_mm_cvtsi64_si128(static_cast<int64_t>(turned)));
        const __m256 is_new = _mm256_castsi256_ps(_mm256_cmpgt_epi32(_mm256_setr_epi32(1, 2, 3, 4, 5, 6, 7, 8), _mm256_set1_epi32(count)));
        for (size_t i = 0; i < COUNT; ++i) {
            rest[i] = _mm256_permutevar8x32_ps(v[i], from);
            lanes[i] = _mm256_blendv_ps(lanes[i], rest[i], is_new);
        }
        count += __builtin_popcount(mask);
    }

    /**
     * @brief goes on with the lanes that came after the 8th, once count has reached 8 and the first 8 were used
     */
    __always_inline void next() {
        std::copy(rest, rest + COUNT, lanes);
        count -= 8;
    }
};

} // namespace openrast::simd
