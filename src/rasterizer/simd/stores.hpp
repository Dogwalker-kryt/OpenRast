#pragma once

/**
 * @file
 * @brief loading and writing some of 8 numbers that lie next to each other
 * @note AVX2 has loads and stores with a mask for that. but AMD CPUs take 12 cycles for a store with a mask (Zen 3 and Zen 4,
 *       in LLVM's tables), Intel's 1. so wherever all 8 belong to this thread, those that shouldn't change get written with
 *       what they have
 */

#include <immintrin.h>
#include <cstdint>
#include "../always_inline.h"

namespace openrast::simd {

/**
 * @brief the numbers of the lanes in mask, the others can be anything
 * @param whole all 8 can be read, they lie inside the buffer and no other thread writes to them at the same time
 */
__always_inline __m256 load_lanes(const float *from, const __m256i mask, const bool whole) {
    return whole ? _mm256_loadu_ps(from) : _mm256_maskload_ps(from, mask);
}

__always_inline __m256i load_lanes(const uint32_t *from, const __m256i mask, const bool whole) {
    return _mm256_castps_si256(load_lanes(reinterpret_cast<const float *>(from), mask, whole));
}

/**
 * @brief writes the lanes in mask
 * @param whole all 8 can be written, they lie inside the buffer and no other thread uses them at the same time
 */
__always_inline void store_lanes(float *to, const __m256i mask, const __m256 value, const bool whole) {
    if (whole) {
        _mm256_storeu_ps(to, _mm256_blendv_ps(_mm256_loadu_ps(to), value, _mm256_castsi256_ps(mask)));
    } else {
        _mm256_maskstore_ps(to, mask, value);
    }
}

__always_inline void store_lanes(uint32_t *to, const __m256i mask, const __m256i value, const bool whole) {
    store_lanes(reinterpret_cast<float *>(to), mask, _mm256_castsi256_ps(value), whole);
}

} // namespace openrast::simd
