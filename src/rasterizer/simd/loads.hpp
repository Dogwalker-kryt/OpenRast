#pragma once

/**
 * @file
 * @brief loading 8 numbers from 8 different places
 * @note AVX2 has gather instructions for that. but on Intel CPUs with the fix for a hole in them (Downfall) single loads are
 *       faster: 3 instead of 10 ns for 8 numbers on a Cascade Lake Xeon
 */

#include <immintrin.h>
#include <cstddef>
#include <cstdint>
#include <cstring>

namespace openrast::simd {

/**
 * @brief 8 indexes, two in every number
 */
struct index_pairs_t {
    uint64_t pairs[4];
};

__always_inline index_pairs_t index_pairs(const __m256i index) {
    const __m128i low = _mm256_castsi256_si128(index), high = _mm256_extracti128_si256(index, 1);
    return {{static_cast<uint64_t>(_mm_cvtsi128_si64(low)), static_cast<uint64_t>(_mm_extract_epi64(low, 1)),
             static_cast<uint64_t>(_mm_cvtsi128_si64(high)), static_cast<uint64_t>(_mm_extract_epi64(high, 1))}};
}

/**
 * @brief the 32 bits at base + index * Scale for 8 indexes, which can't be negative
 * @tparam Scale in bytes
 */
template <size_t Scale = 4>
__always_inline __m256i load8(const void *base, const __m256i index) {
    const index_pairs_t i = index_pairs(index);
    const auto number = [base](const uint64_t n) {
        int32_t v;
        std::memcpy(&v, static_cast<const char *>(base) + n * Scale, sizeof(v));
        return v;
    };
    const auto four = [&number](const uint64_t a, const uint64_t b) {
        __m128i v = _mm_cvtsi32_si128(number(static_cast<uint32_t>(a)));
        v = _mm_insert_epi32(v, number(a >> 32), 1);
        v = _mm_insert_epi32(v, number(static_cast<uint32_t>(b)), 2);
        return _mm_insert_epi32(v, number(b >> 32), 3);
    };
    return _mm256_inserti128_si256(_mm256_castsi128_si256(four(i.pairs[0], i.pairs[1])), four(i.pairs[2], i.pairs[3]), 1);
}

struct two8_t {
    __m256i first, second;
};

/**
 * @brief the 32 bits at base + index * 4 for 8 indexes, and the 32 bits after them, with half as many loads
 */
__always_inline two8_t load8_twice(const void *base, const __m256i index) {
    const index_pairs_t i = index_pairs(index);
    const auto two = [base](const uint64_t pair) {
        const char *start = static_cast<const char *>(base);
        const __m128i a = _mm_loadl_epi64(reinterpret_cast<const __m128i *>(start + size_t{static_cast<uint32_t>(pair)} * 4));
        return _mm_loadh_pi(_mm_castsi128_ps(a), reinterpret_cast<const __m64 *>(start + (pair >> 32) * 4));
    };
    const __m256 even = _mm256_insertf128_ps(_mm256_castps128_ps256(two(i.pairs[0])), two(i.pairs[2]), 1);
    const __m256 odd = _mm256_insertf128_ps(_mm256_castps128_ps256(two(i.pairs[1])), two(i.pairs[3]), 1);
    return {_mm256_castps_si256(_mm256_shuffle_ps(even, odd, _MM_SHUFFLE(2, 0, 2, 0))), _mm256_castps_si256(_mm256_shuffle_ps(even, odd, _MM_SHUFFLE(3, 1, 3, 1)))};
}

/**
 * @brief whether all 8 lanes of a mask are set
 */
__always_inline bool all_lanes(const __m256i mask) {
    return _mm256_movemask_ps(_mm256_castsi256_ps(mask)) == 0xFF;
}

} // namespace openrast::simd
