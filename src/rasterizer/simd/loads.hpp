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
#include "../always_inline.h"

namespace openrast::simd {

/**
 * @brief 8 indexes as single numbers
 */
struct indexes8_t {
    alignas(32) uint32_t at[8];
};

/**
 * @note they go through memory. one store and 8 loads are less work than taking the numbers out of the register one after the
 *       other, but compilers see that both give the same and take the second way. the asm says that it changes them, so they
 *       have to be loaded
 */
__always_inline void store_indexes(const __m256i index, indexes8_t *out) {
    _mm256_store_si256(reinterpret_cast<__m256i *>(out->at), index);
    __asm__("" : "+m"(out->at));
}

/**
 * @brief the 32 bits at base + index * Scale for 8 indexes, which can't be negative
 * @tparam Scale in bytes
 */
template <size_t Scale = 4>
__always_inline __m256i load8(const void *base, const __m256i index) {
    indexes8_t i;
    store_indexes(index, &i);
    // a load that fills all lanes and a blend take whatever part of the CPU is free, inserting always the same one
    const auto everywhere = [base, &i](const int lane) { return _mm256_castps_si256(_mm256_broadcast_ss(reinterpret_cast<const float *>(static_cast<const char *>(base) + size_t{i.at[lane]} * Scale))); };
    const __m256i v01 = _mm256_blend_epi32(everywhere(0), everywhere(1), 0x02), v23 = _mm256_blend_epi32(everywhere(2), everywhere(3), 0x08);
    const __m256i v45 = _mm256_blend_epi32(everywhere(4), everywhere(5), 0x20), v67 = _mm256_blend_epi32(everywhere(6), everywhere(7), 0x80);
    return _mm256_blend_epi32(_mm256_blend_epi32(v01, v23, 0x0C), _mm256_blend_epi32(v45, v67, 0xC0), 0xF0);
}

struct two8_t {
    __m256i first, second;
};

/**
 * @brief the 32 bits at base + index * 4 for 8 indexes, and the 32 bits after them, with half as many loads
 */
__always_inline two8_t load8_twice(const void *base, const indexes8_t &i) {
    const auto everywhere = [base, &i](const int lane) { return _mm256_castpd_ps(_mm256_broadcast_sd(reinterpret_cast<const double *>(static_cast<const char *>(base) + size_t{i.at[lane]} * 4))); };
    const auto four = [&everywhere](const int a, const int b, const int c, const int d) {
        return _mm256_blend_ps(_mm256_blend_ps(everywhere(a), everywhere(b), 0x0C), _mm256_blend_ps(everywhere(c), everywhere(d), 0xC0), 0xF0);
    };
    const __m256 even = four(0, 1, 4, 5), odd = four(2, 3, 6, 7);
    return {_mm256_castps_si256(_mm256_shuffle_ps(even, odd, _MM_SHUFFLE(2, 0, 2, 0))), _mm256_castps_si256(_mm256_shuffle_ps(even, odd, _MM_SHUFFLE(3, 1, 3, 1)))};
}

__always_inline two8_t load8_twice(const void *base, const __m256i index) {
    indexes8_t i;
    store_indexes(index, &i);
    return load8_twice(base, i);
}

/**
 * @brief whether all 8 lanes of a mask are set
 */
__always_inline bool all_lanes(const __m256i mask) {
    return _mm256_movemask_ps(_mm256_castsi256_ps(mask)) == 0xFF;
}

} // namespace openrast::simd
