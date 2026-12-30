#pragma once

/**
 * @file
 * @brief loops over rows of any length, 8 numbers at a time
 */

#include <immintrin.h>
#include <algorithm>
#include <cstddef>

namespace openrast {

/**
 * @brief a mask for _mm256_maskload_ps() and the like with the first count of the 8 lanes, all of them from 8 on: for the
 *        end of a row whose length isn't a multiple of 8
 */
inline __m256i first_lanes(const size_t count) {
    return _mm256_cmpgt_epi32(_mm256_set1_epi32(static_cast<int>(std::min<size_t>(count, 8))), _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7));
}

} // namespace openrast
